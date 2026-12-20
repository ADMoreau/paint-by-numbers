"""Holistic layers: a painting planned as a tree of layers that builds up like a pyramid.

The one-weight-per-layer planner (uniform.py) lets every layer cover any set of areas, so the
painting is a patchwork that only comes together in the last layers. Here the layers form a tree:

- every layer has a parent, an earlier layer or the bare canvas, and lies inside it;
- layers with the same parent do not overlap.

So each pixel sits at one node of the tree and gets exactly the layers on the path from the canvas
up to that node: a broad block-in first, then smaller and smaller areas inside it. Pixels left at
the canvas stay bare. A tree of n layers has n + 1 possible final colours, one per node.

The painting is judged at every stage, not only when finished. After layer s (s = 0 .. n) a pixel
shows the colour of the last layer on its path painted so far. Each pixel's cost for a node is

    final ΔE + paint_cost per coat + stage_weight * (its mean ΔE over all n + 1 stages)

so a plan that looks like a rougher version of the picture all the way through beats one that only
comes right at the end. For a given tree, the best node of every colour (or pixel) is found exactly
by trying them all.

    config = TreeConfig(layers=25)
    result = plan_tree(image, paints, background, config)
    write_outputs(result, "out/")

Choosing the layers, on the image's k-means colours, each weighted by its pixel count to the power
``area_power``:

1. Each round, try every paint at every weight in every place in the tree: under any layer (or the
   canvas) as a new leaf, painted right after its parent or last; or slipped in between a layer and
   all of its children. A new layer changes only the colours in its own subtree, so every other
   node's colour is reused. Keep the ``beam`` best trees.
2. Stop at ``layers`` layers, or when no tree improves the score by ``min_gain``.
3. Improve: swap each layer's paint and weight for every other; keep a change if it lowers the score.

Then the regions, at full resolution: every pixel gets a cost per node, the cost maps are smoothed
by the guided filter (smooth in flat areas, stopping at the image's edges), and each pixel takes the
cheapest node. Patches smaller than ``min_region`` go back to the parent (unless they are at least
``keep_long`` long, like a piece of a drawn line); holes of bare parent smaller than that are
filled by the layer. Both keep the tree valid. A layer's region is every pixel whose path includes it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import torch
from scipy import ndimage

from . import color, km
from .paints import Paint, ks_tensors
from .palette import Selection, _background_per_cluster, cluster_colors
from .solve import Solution
from .uniform import _delta_e, guided_filter

__all__ = ["TreeConfig", "TreeSelection", "select_tree_stack", "solve_tree", "clean_tree", "node_costs"]

CANVAS = -1  # parent of a layer painted straight on the canvas


@dataclass(frozen=True)
class TreeConfig:
    layers: int = 25  # how many layers (fewer only if extra layers would not help)
    weights: tuple[float, ...] = (0.125, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)  # coats a layer may be painted at
    max_paints: int | None = None  # most different paints; None: no limit
    n_colors: int = 128  # k-means colours the layers are chosen on
    seed: int = 0
    paint_cost: float = 0.1  # ΔE charged per coat
    stage_weight: float = 0.6  # weight of each pixel's mean ΔE over all stages of the painting
    area_power: float = 1.0  # colours count by their pixel count to this power (0: all equal)
    beam: int = 4  # trees kept each round
    min_gain: float = 0.01  # score a layer must save to be added
    improve_passes: int = 2
    smooth: float = 0.008  # region smoothing radius, as a fraction of the long side; 0 = off
    edge: float = 5.0  # ΔE: colour changes in the image bigger than this are edges regions may follow
    min_region: float = 0.0003  # smallest patch or hole kept, as a fraction of the image area
    keep_long: float = 0.02  # patches at least this long (fraction of the long side) are kept however small


@dataclass
class TreeSelection(Selection):
    weights: list[float] = field(default_factory=list)  # coats per layer, bottom first
    parents: list[int] = field(default_factory=list)  # per layer: the layer it lies inside, or -1 (canvas)
    nodes: torch.Tensor | None = None  # (k,) each colour's node: 0 the canvas, i + 1 layer i
    labels: torch.Tensor | None = None  # (H*W,) each pixel's colour
    score: float = 0.0


# A tree while choosing: a tuple of (paint index, weight, parent layer index or -1), bottom first.
Tree = tuple[tuple[int, float, int], ...]


def node_costs(E: torch.Tensor, W: torch.Tensor, par: torch.Tensor, stage_weight, paint_cost: float):
    """Cost and mean stage ΔE of every node.

    E: (n+1, ...) ΔE of each node's colour (0 the canvas, i + 1 layer i). W: (n, ...) each layer's
    coats. par: (n, ...) long, each layer's parent node (0 the canvas, j + 1 layer j). Shapes after
    the first broadcast against E[0]. ``stage_weight`` is a number or broadcasts against E[0].
    Returns (cost, mean stage ΔE), both (n+1, ...).

    A pixel at node v shows, at stage s, the colour of the deepest node on its path painted by then:
    the canvas until its first layer, each layer's colour until the next one on its path, and v's
    colour from v's layer to the end. Summed along the path from the parent: stages(v) = stages(u)
    + (v - u) * E(u) for the stages before v is painted, plus (n + 1 - v) * E(v) after.
    """
    n = E.shape[0] - 1
    coats = torch.zeros_like(E)
    before = torch.zeros_like(E)  # ΔE summed over the stages before the node's layer is painted
    for i in range(n):
        pi = par[i].expand_as(E[0]).unsqueeze(0)
        coats[i + 1] = coats.gather(0, pi)[0] + W[i]
        before[i + 1] = before.gather(0, pi)[0] + (i + 1 - pi[0]).to(E.dtype) * E.gather(0, pi)[0]
    node = torch.arange(n + 1, dtype=E.dtype).reshape(n + 1, *([1] * (E.ndim - 1)))
    mean_stage = (before + (n + 1 - node) * E) / (n + 1)
    return E + paint_cost * coats + stage_weight * mean_stage, mean_stage


def _places(tree: Tree) -> list[tuple[int, str]]:
    """Where a new layer can go: (parent layer or -1, mode), in a fixed order."""
    n, out = len(tree), []
    for P in range(-1, n):
        out.append((P, "after"))  # a new leaf, painted right after its parent
        if P + 1 < n:
            out.append((P, "last"))  # a new leaf, painted last
        if any(q == P for _, _, q in tree):
            out.append((P, "under"))  # between P and all of P's children
    return out


def _place(tree: Tree, layer: tuple[int, float], P: int, mode: str) -> tuple[Tree, list[int | None]]:
    """The tree with ``layer`` added; and, per layer of the new tree, its index in the old one (None: new)."""
    n = len(tree)
    if mode == "last":
        return (*tree, (layer[0], layer[1], P)), [*range(n), None]
    pos = P + 1
    new = []
    for p, w, q in tree:
        q2 = q if q < pos else q + 1
        if mode == "under" and q == P:
            q2 = pos
        new.append((p, w, q2))
    new.insert(pos, (layer[0], layer[1], P))
    return tuple(new), [*range(pos), None, *range(pos, n)]


class _Chooser:
    """The layer choice on the k-means colours (see the module docstring)."""

    def __init__(self, centers, counts, background, paints, config: TreeConfig):
        self.cfg = config
        self.paints = paints
        self.k = centers.shape[0]
        self.target = centers.T.double()  # (3, k)
        # background: (C,) flat, or (C, k, 1) per colour (from _background_per_cluster)
        self.bg = (background.double().reshape(-1, 1) if background.ndim == 1 else background.double()[..., 0]).expand(-1, self.k)
        self.C = self.bg.shape[0]
        K, S = ks_tensors(paints)
        self.K, self.S = K.double(), S.double()
        cw = counts.double().clamp(min=1).pow(config.area_power)
        self.cw = (cw / cw.sum()).reshape(self.k, 1)
        weights = sorted({float(w) for w in config.weights})
        self.options = [(p, w) for p in range(len(paints)) for w in weights]  # paint major, weight minor
        self.Ko = torch.stack([self.K[p] for p, _ in self.options]).T.unsqueeze(1)  # (C, 1, m)
        self.So = torch.stack([self.S[p] for p, _ in self.options]).T.unsqueeze(1)
        self.Wo = torch.tensor([w for _, w in self.options], dtype=torch.float64)

    def score(self, E, W, par):
        """(score, weighted RMS final ΔE, best node per colour) of trees given as node ΔE E (n+1, k, c)."""
        cost, ms = node_costs(E, W, par, self.cfg.stage_weight, self.cfg.paint_cost)
        d = cost.argmin(0, keepdim=True)
        rms = (self.cw * E.gather(0, d)[0].pow(2)).sum(0).sqrt()
        return rms + self.cfg.stage_weight * (self.cw * ms.gather(0, d)[0]).sum(0), rms, d[0]

    def render(self, tree: Tree):
        """Colour (C, k) and ΔE (k,) of every node: each node painted over its parent's colour."""
        R = [self.bg]
        for p, w, q in tree:
            R.append(km.layer(R[q + 1], self.K[p].reshape(-1, 1), self.S[p].reshape(-1, 1), torch.tensor(w, dtype=torch.float64)))
        R = torch.stack(R)
        return R, torch.stack([_delta_e(r, self.target) for r in R])

    def evaluate(self, tree: Tree):
        R, E = self.render(tree)
        n = len(tree)
        W = torch.tensor([w for _, w, _ in tree], dtype=torch.float64).reshape(n, 1, 1)
        par = torch.tensor([q + 1 for _, _, q in tree], dtype=torch.long).reshape(n, 1, 1)
        s, rms, d = self.score(E.unsqueeze(-1), W, par)
        return s.item(), rms.item(), d[:, 0]

    def allowed(self, tree: Tree) -> torch.Tensor:
        """(m,) bool: which options may be added (max_paints)."""
        used = {p for p, _, _ in tree}
        if self.cfg.max_paints is None or len(used) < self.cfg.max_paints:
            return torch.ones(len(self.options), dtype=torch.bool)
        return torch.tensor([p in used for p, _ in self.options])

    def additions(self, tree: Tree, R, E, chunk: int = 40):
        """Score and RMS of every option in every place: (places, m) each, and the list of places.

        Only the new layer and the subtree it adopts are painted; every other node keeps its colour.
        """
        places = _places(tree)
        n, m, k = len(tree), len(self.options), self.k
        scores, rmss = [], []
        for c0 in range(0, len(places), chunk):
            part = places[c0 : c0 + chunk]
            Es, Ws, Ps = [], [], []
            for P, mode in part:
                new, old = _place(tree, (0, 0.0), P, mode)
                En = torch.empty(n + 2, k, m, dtype=torch.float64)
                En[0] = E[0].unsqueeze(-1)
                changed = {}
                for j, (pj, wj, qj) in enumerate(new):
                    if old[j] is None:
                        Rj = km.layer(R[P + 1].unsqueeze(-1), self.Ko, self.So, self.Wo)
                    elif qj in changed:
                        Rj = km.layer(changed[qj], self.K[pj].reshape(-1, 1, 1), self.S[pj].reshape(-1, 1, 1), torch.tensor(wj, dtype=torch.float64))
                    else:
                        En[j + 1] = E[old[j] + 1].unsqueeze(-1)
                        continue
                    changed[j] = Rj
                    En[j + 1] = _delta_e(Rj, self.target.unsqueeze(-1))
                Wn = torch.tensor([w for _, w, _ in new], dtype=torch.float64).reshape(n + 1, 1, 1).repeat(1, 1, m)
                Wn[old.index(None)] = self.Wo.reshape(1, m)
                Es.append(En)
                Ws.append(Wn)
                Ps.append(torch.tensor([q + 1 for _, _, q in new], dtype=torch.long).reshape(n + 1, 1, 1).expand(n + 1, 1, m))
            s, rms, _ = self.score(torch.cat(Es, -1), torch.cat(Ws, -1), torch.cat(Ps, -1))
            scores.append(s.reshape(len(part), m))
            rmss.append(rms.reshape(len(part), m))
        s = torch.cat(scores)
        s[:, ~self.allowed(tree)] = torch.inf
        return s, torch.cat(rmss), places


def select_tree_stack(
    target_lab: torch.Tensor,
    background: torch.Tensor,
    paints: Sequence[Paint],
    config: TreeConfig = TreeConfig(),
    progress: Callable[[str], None] | None = None,
) -> TreeSelection:
    """Choose up to ``config.layers`` layers as a tree, bottom first, and each colour's node."""
    if not paints:
        raise ValueError("no paints to choose from")
    if config.layers < 1:
        raise ValueError("layers must be at least 1")
    if not config.weights or min(config.weights) <= 0:
        raise ValueError("weights must be positive")
    if config.beam < 1:
        raise ValueError("beam must be at least 1")
    if config.max_paints is not None and config.max_paints < 1:
        raise ValueError("max_paints must be at least 1")
    say = progress or (lambda msg: None)
    background = torch.as_tensor(background, dtype=torch.float64)
    centers, labels = cluster_colors(target_lab, config.n_colors, config.seed)
    k = centers.shape[0]
    counts = torch.bincount(labels, minlength=k)
    bg_k = _background_per_cluster(background, labels, k)
    ch = _Chooser(centers, counts, bg_k, paints, config)
    tree, sel = choose_tree(ch, say)
    score, rms, nodes = ch.evaluate(tree)
    out = TreeSelection(
        stack=[paints[p] for p, _, _ in tree], forced_first=None, baseline_error=sel["baseline"], cluster_lab=centers,
        rounds=sel["rounds"], weights=[w for _, w, _ in tree], parents=[q for _, _, q in tree], nodes=nodes,
        labels=labels, score=score,
    )  # fmt: skip
    return out


def choose_tree(ch: _Chooser, say: Callable[[str], None]) -> tuple[Tree, dict]:
    """The beam search and improvement passes on an already set-up chooser. Returns the tree and a log."""
    cfg, paints = ch.cfg, ch.paints
    base_score, baseline, _ = ch.evaluate(())
    say(f"background alone: RMS error {baseline:.2f}, score {base_score:.2f}")
    # each beam entry: (score, rms, tree, rounds)
    beams = [(base_score, baseline, (), [])]
    while len(beams[0][2]) < cfg.layers:
        pool = []
        for b_score, _, tree, rounds in beams:
            R, E = ch.render(tree)
            s, rms, places = ch.additions(tree, R, E)
            flat = s.flatten()
            order = torch.argsort(flat, stable=True)[: 3 * cfg.beam]
            for f in order.tolist():
                if not torch.isfinite(flat[f]):
                    break
                g, o = divmod(f, len(ch.options))
                P, mode = places[g]
                new, old = _place(tree, ch.options[o], P, mode)
                p, w = ch.options[o]
                pos = old.index(None)
                rd = {"paint": paints[p].name, "coats": w, "position": pos, "parent": P, "rms_error": rms.flatten()[f].item(), "score": flat[f].item()}
                pool.append((flat[f].item(), rms.flatten()[f].item(), new, [*rounds, rd]))
        pool.sort(key=lambda e: e[0])  # stable: ties keep beam order, then candidate order
        seen, nxt = set(), []
        for entry in pool:
            if entry[2] in seen:
                continue
            seen.add(entry[2])
            nxt.append(entry)
            if len(nxt) == cfg.beam:
                break
        gain = beams[0][0] - nxt[0][0] if nxt else 0.0
        if not nxt or gain < cfg.min_gain:
            say(f"stop at {len(beams[0][2])} layers: another layer would save only {gain:.3f}")
            break
        beams = nxt
        best = beams[0]
        last = best[3][-1]
        say(f"layer {len(best[2])}: {last['paint']} at {last['coats']:g} coats inside "
            f"{'the canvas' if last['parent'] < 0 else 'layer ' + str(last['parent'] + 1)}, RMS error {best[1]:.2f}, score {best[0]:.3f}")  # fmt: skip

    score, rms, tree, rounds = beams[0]
    for _ in range(cfg.improve_passes):
        improved = False
        for i in range(len(tree)):
            allowed = ch.allowed(tree[:i] + tree[i + 1 :])
            for o, (p, w) in enumerate(ch.options):
                if (p, w) == tree[i][:2] or not allowed[o]:
                    continue
                cand = (*tree[:i], (p, w, tree[i][2]), *tree[i + 1 :])
                s, r, _ = ch.evaluate(cand)
                if s < score - 1e-6:
                    old = tree[i]
                    tree, score, rms, improved = cand, s, r, True
                    say(f"improve: layer {i + 1} {paints[old[0]].name} {old[1]:g} -> {paints[p].name} {w:g} coats, score {s:.3f}")
        if not improved:
            break
    return tree, {"baseline": baseline, "rounds": rounds}


def clean_tree(node: np.ndarray, parents: Sequence[int], min_area: int, keep_long: int) -> np.ndarray:
    """Removes small patches and fills small holes in every layer's region, keeping the tree valid.

    node: (H, W) int, each pixel's node (0 the canvas, i + 1 layer i), changed in place and returned.
    For each layer, deepest first: a patch of its region (8-connected) smaller than ``min_area``
    goes back to the parent, unless its bounding box is at least ``keep_long`` long; a hole
    (4-connected) smaller than ``min_area`` made only of bare parent is taken into the layer.
    Twice over.
    """
    n = len(parents)
    if n == 0 or min_area <= 1:
        return node
    path = _paths(parents)
    subtree = [np.flatnonzero(path[:, i]) for i in range(n)]  # nodes whose path includes layer i
    eight = np.ones((3, 3), bool)
    for _ in range(2):
        for i in reversed(range(n)):
            up = parents[i] + 1
            region = np.isin(node, subtree[i])
            lab, m = ndimage.label(region, structure=eight)
            if m:
                small = np.bincount(lab.ravel(), minlength=m + 1) < min_area
                small[0] = False
                if keep_long > 0 and small.any():
                    for j, sl in enumerate(ndimage.find_objects(lab), 1):
                        if small[j] and max(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start) >= keep_long:
                            small[j] = False
                node[small[lab]] = up
                region = np.isin(node, subtree[i])
            lab, m = ndimage.label(~region)
            if m:
                sizes = np.bincount(lab.ravel(), minlength=m + 1)
                bare = ndimage.minimum((node == up).astype(np.uint8), lab, np.arange(m + 1)).astype(bool)
                fill = (sizes < min_area) & bare
                fill[0] = False
                node[fill[lab]] = i + 1
    return node


def _paths(parents: Sequence[int]) -> np.ndarray:
    """(n+1, n) bool: whether layer i is on the path from the canvas to node v."""
    n = len(parents)
    path = np.zeros((n + 1, n), bool)
    for i, q in enumerate(parents):
        if q >= 0:
            path[i + 1] = path[q + 1]
        path[i + 1, i] = True
    return path


def solve_tree(
    target_lab: torch.Tensor,
    background: torch.Tensor,
    selection: TreeSelection,
    config: TreeConfig = TreeConfig(),
    progress: Callable[[str], None] | None = None,
) -> Solution:
    """Each layer's region at full resolution (see the module docstring).

    Layers left with no region are removed from ``selection`` (and the parents renumbered).
    """
    say = progress or (lambda msg: None)
    h, w = target_lab.shape[1:]
    n = len(selection.stack)
    parents = list(selection.parents)
    K, S = (x.float() for x in ks_tensors(selection.stack))
    target = target_lab.float()
    bg = background.float()
    C = K.shape[1] if n else bg.shape[0]
    # each node's ΔE map; a node's colour is dropped once its last child is painted
    last_child = {}
    for i, q in enumerate(parents):
        last_child[q + 1] = i + 1
    R = {0: (bg.reshape(C, 1, 1) if bg.ndim == 1 else bg).expand(C, h, w)}
    E = torch.empty(n + 1, h, w)
    E[0] = _delta_e(R[0], target)
    for i, q in enumerate(parents):
        R[i + 1] = km.layer(R[q + 1], K[i].reshape(C, 1, 1), S[i].reshape(C, 1, 1), torch.tensor(selection.weights[i]))
        E[i + 1] = _delta_e(R[i + 1], target)
        for v in (q + 1, i + 1):
            if last_child.get(v, 0) <= i + 1:
                R.pop(v, None)
    W = torch.tensor(selection.weights, dtype=torch.float32).reshape(n, 1, 1)
    par = torch.tensor([q + 1 for q in parents], dtype=torch.long).reshape(n, 1, 1)
    cost, _ = node_costs(E, W, par, config.stage_weight, config.paint_cost)
    nearest = selection.nodes[selection.labels].reshape(h, w).numpy() if selection.nodes is not None else None
    radius = round(config.smooth * max(h, w))
    smooth = guided_filter(target.permute(1, 2, 0).double().numpy(), radius, config.edge**2) if radius > 0 else None
    maps = np.empty((n + 1, h, w), np.float32)
    for v in range(n + 1):
        maps[v] = smooth(cost[v].double().numpy()) if smooth else cost[v].numpy()
    del cost
    node = maps.argmin(axis=0)
    del maps
    min_area = round(config.min_region * h * w)
    keep_long = round(config.keep_long * max(h, w))
    clean_tree(node, parents, min_area, keep_long)

    path = _paths(parents)
    X = torch.from_numpy(path[node].transpose(2, 0, 1).copy()).unsqueeze(1)  # (n, 1, h, w)
    keep = [i for i in range(n) if X[i].any()]
    if len(keep) < n:
        say(f"dropping {n - len(keep)} layer(s) left with no region after smoothing")
        renumber = {old: new for new, old in enumerate(keep)}
        parents = [renumber[parents[i]] if parents[i] >= 0 else CANVAS for i in keep]
        selection.stack = [selection.stack[i] for i in keep]
        selection.weights = [selection.weights[i] for i in keep]
        selection.parents = parents
        X, K, S = X[keep], K[keep], S[keep]
        n = len(keep)
    t = torch.tensor(selection.weights, dtype=torch.float32).reshape(n, 1, 1, 1) * X.float()
    preview = km.render_stack(bg, K, S, t)
    err = color.delta_e(color.working_to_lab(preview, dim=0), target, dim=0)
    err0 = E.numpy()[nearest, np.arange(h)[:, None], np.arange(w)[None, :]].mean() if nearest is not None else err.mean().item()
    say(f"regions: mean ΔE {err0:.2f} from the colours' nodes, {err.mean():.2f} after smoothing")
    return Solution(
        t=t, t_snapped=t, preview=preview, error=err, mean_error=err.mean().item(), max_error=err.max().item(),
        mean_error_continuous=err.mean().item(), max_error_continuous=err.max().item(), mean_error_nearest=float(err0),
    )  # fmt: skip
