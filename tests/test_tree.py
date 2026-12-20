"""Holistic layers (a tree of layers): the tree's rules, stage costs, the fast search, regions and outputs."""

import json
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest
import torch

from core_paints import core_paints
from images import landscape
from paint_by_numbers import color, km, plan, tree
from paint_by_numbers.palette import cluster_colors

PAINTS = core_paints()
FAST = tree.TreeConfig(layers=5, n_colors=16, beam=2, improve_passes=1)


@pytest.fixture(scope="module")
def image():
    return torch.from_numpy(np.asarray(landscape(64, 48), dtype=np.float32) / 255).permute(2, 0, 1).contiguous()


@pytest.fixture(scope="module")
def run(image, tmp_path_factory):
    result = plan.plan_tree(image, PAINTS, plan.background_from_color("#808080"), FAST)
    out = tmp_path_factory.mktemp("tree")
    plan.write_outputs(result, out)
    return result, out


def test_every_layer_lies_inside_its_parent_and_siblings_do_not_overlap(run):
    result, _ = run
    regions = (result.solution.t_snapped > 0)[:, 0]
    parents = result.selection.parents
    assert len(parents) == regions.shape[0] == len(result.selection.stack) > 1
    for i, q in enumerate(parents):
        assert -1 <= q < i
        assert regions[i].any()
        if q >= 0:
            assert not (regions[i] & ~regions[q]).any(), f"layer {i + 1} spills outside layer {q + 1}"
    for i in range(len(parents)):
        for j in range(i + 1, len(parents)):
            if parents[i] == parents[j]:
                assert not (regions[i] & regions[j]).any(), f"siblings {i + 1} and {j + 1} overlap"


def test_every_layer_has_one_weight(run):
    result, _ = run
    for layer, w in zip(result.solution.t_snapped, result.selection.weights):
        assert set(layer.unique().tolist()) <= {0.0, w}
        assert w in FAST.weights


def test_plan_beats_the_bare_background(run):
    result, _ = run
    assert result.solution.mean_error < result.selection.baseline_error / 2


def test_preview_is_the_stack_rendered(run):
    result, _ = run
    K = torch.tensor([p.K for p in result.selection.stack], dtype=torch.float32)
    S = torch.tensor([p.S for p in result.selection.stack], dtype=torch.float32)
    out = km.render_stack(result.background.linear.float(), K, S, result.solution.t_snapped)
    assert torch.allclose(out, result.solution.preview, atol=1e-5)
    err = color.delta_e(color.working_to_lab(out, dim=0), result.target_lab, dim=0)
    assert result.solution.mean_error == pytest.approx(err.mean().item(), abs=1e-4)


def test_recipe_records_parents_and_settings(run):
    result, out = run
    recipe = json.loads((out / "recipe.json").read_text())
    assert recipe["settings"]["mode"] == "tree"
    assert recipe["settings"]["tree"]["stage_weight"] == FAST.stage_weight
    assert [e["parent"] for e in recipe["layers"]] == [q + 1 for q in result.selection.parents]
    for e in recipe["layers"]:
        assert e["coats"] in FAST.weights and e["how"]


def test_node_costs_follow_the_stages():
    # canvas, layer 1 on the canvas, layer 2 inside layer 1: 3 stages (0, 1, 2)
    E = torch.tensor([[10.0], [6.0], [2.0]])
    W = torch.tensor([[0.5], [1.0]])
    par = torch.tensor([[0], [1]])
    cost, mean_stage = tree.node_costs(E, W, par, stage_weight=0.5, paint_cost=0.1)
    # canvas: 10 at every stage; layer 1: 10 then 6, 6; layer 2: 10, 6, 2
    assert mean_stage[:, 0].tolist() == pytest.approx([10.0, 22 / 3, 6.0])
    assert cost[:, 0].tolist() == pytest.approx([10 + 5.0, 6 + 0.05 + 11 / 3, 2 + 0.15 + 3.0])


def test_a_sibling_painted_later_waits_in_the_stages():
    # layer 1 and layer 2 both on the canvas: a pixel at layer 2 stays bare canvas until stage 2
    E = torch.tensor([[10.0], [6.0], [2.0]])
    _, mean_stage = tree.node_costs(E, torch.zeros(2, 1), torch.tensor([[0], [0]]), stage_weight=1.0, paint_cost=0.0)
    assert mean_stage[2, 0].item() == pytest.approx((10 + 10 + 2) / 3)


def test_fast_additions_match_scoring_each_tree(image):
    target = color.srgb_to_lab(image, dim=0)
    centers, labels = cluster_colors(target, 12, 0)
    bg = plan.background_from_color("#808080").linear
    ch = tree._Chooser(centers, torch.bincount(labels, minlength=centers.shape[0]), bg, PAINTS[:3], tree.TreeConfig(weights=(0.25, 1.0)))
    start = ((0, 0.25, -1), (1, 1.0, 0), (2, 0.25, -1), (0, 1.0, 1))
    R, E = ch.render(start)
    scores, rms, places = ch.additions(start, R, E)
    assert scores.shape == (len(places), len(ch.options))
    assert {mode for _, mode in places} == {"after", "last", "under"}
    for g, (P, mode) in enumerate(places):
        for o, option in enumerate(ch.options):
            new, _ = tree._place(start, option, P, mode)
            s, r, _ = ch.evaluate(new)
            assert scores[g, o].item() == pytest.approx(s, abs=1e-9)
            assert rms[g, o].item() == pytest.approx(r, abs=1e-9)


def test_place_keeps_parents_before_children():
    start = ((0, 0.25, -1), (1, 1.0, 0), (2, 0.25, -1), (0, 1.0, 1))
    for P, mode in tree._places(start):
        new, old = tree._place(start, (5, 0.5, 0), P, mode)
        assert len(new) == 5 and old.count(None) == 1
        pos = old.index(None)
        assert new[pos] == (5, 0.5, P)
        for i, (_, _, q) in enumerate(new):
            assert q < i
        if mode == "under":  # the new layer took over P's children
            assert [j for j, (_, _, q) in enumerate(new) if q == pos] == [old.index(j) for j, (_, _, q) in enumerate(start) if q == P]


def test_clean_tree_moves_specks_up_keeps_long_strokes_and_stays_valid():
    parents = [-1, 0]  # layer 1 on the canvas, layer 2 inside it
    node = np.zeros((30, 30), int)
    node[2:28, 2:28] = 1
    node[5:20, 5:20] = 2
    node[24, 24] = 2  # a speck of layer 2: back to layer 1
    node[10, 22:28] = 2  # a thin stroke 6 px long: kept with keep_long 5
    node[12, 12] = 1  # a pinhole of bare layer 1 inside layer 2: filled
    node[0, 0] = 1  # a speck of layer 1 on the canvas: back to the canvas
    out = tree.clean_tree(node.copy(), parents, min_area=8, keep_long=5)
    assert out[24, 24] == 1 and out[12, 12] == 2 and out[0, 0] == 0
    assert (out[10, 22:28] == 2).all()
    assert tree.clean_tree(node.copy(), parents, min_area=8, keep_long=0)[10, 22:28].tolist() == [1] * 6


def test_stage_weight_trades_final_colour_for_better_stages(image):
    bg = plan.background_from_color("#808080")
    base = tree.TreeConfig(layers=6, n_colors=16, beam=1, improve_passes=0)
    plans = {lam: plan.plan_tree(image, PAINTS, bg, replace(base, stage_weight=lam)) for lam in (0.0, 2.0)}

    def mean_stage_error(result):
        K = torch.tensor([p.K for p in result.selection.stack], dtype=torch.float32)
        S = torch.tensor([p.S for p in result.selection.stack], dtype=torch.float32)
        t = result.solution.t_snapped
        errs = []
        for s in range(t.shape[0] + 1):
            out = km.render_stack(result.background.linear.float(), K[:s], S[:s], t[:s])
            errs.append(color.delta_e(color.working_to_lab(out, dim=0), result.target_lab, dim=0).mean().item())
        return sum(errs) / len(errs)

    assert mean_stage_error(plans[2.0]) < mean_stage_error(plans[0.0])


def test_cli_holistic(tmp_path):
    from PIL import Image

    src = tmp_path / "in.png"
    landscape(48, 36).save(src)
    out = tmp_path / "out"
    res = subprocess.run(
        [sys.executable, "-m", "paint_by_numbers.cli", str(src), "--out", str(out), "--size", "48", "--layers", "3", "--holistic",
         "--paints", ",".join(p.name for p in PAINTS[:4]), "--breakdown", "none", "-q"],
        capture_output=True, text=True,
    )  # fmt: skip
    assert res.returncode == 0, res.stderr
    assert "inside layer" in res.stdout or "on the canvas" in res.stdout
    recipe = json.loads((out / "recipe.json").read_text())
    assert recipe["settings"]["mode"] == "tree" and all("parent" in e for e in recipe["layers"])
    assert Image.open(out / "preview.png").size == (48, 36)


def test_cli_holistic_needs_layers(tmp_path):
    src = tmp_path / "in.png"
    landscape(16, 12).save(src)
    res = subprocess.run([sys.executable, "-m", "paint_by_numbers.cli", str(src), "--out", str(tmp_path / "o"), "--holistic"],
                         capture_output=True, text=True)  # fmt: skip
    assert res.returncode != 0 and "--holistic needs --layers" in res.stderr
