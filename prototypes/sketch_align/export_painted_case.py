"""Write a painted-snap test case for the app's on-device tests (PaintedAlignTest).

    python export_painted_case.py OUT_DIR NAME --frame F --picture P [--background "#000000"]

F is a grey camera frame as the app saves it (snap dumps), P the plan's after-layer picture for the
last layer painted. Writes NAME_frame.png, NAME_picture.png and NAME.json: the background, and this
prototype's placements (image px -> frame px), found with no help and from a nudged start, for the
Kotlin port to be compared with.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from salign import painted  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("name")
    ap.add_argument("--frame", required=True)
    ap.add_argument("--picture", required=True)
    ap.add_argument("--background", default="#000000")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    frame = cv2.imread(args.frame, cv2.IMREAD_GRAYSCALE)
    picture = cv2.imread(args.picture)
    hx = args.background.lstrip("#")
    bgr = (int(hx[4:6], 16), int(hx[2:4], 16), int(hx[0:2], 16))
    model = painted.PaintedModel(picture, bgr)
    free = painted.align(model, frame)
    # a start nudged off the answer, as a hand placement would be
    c = free.H @ np.array([model.width / 2, model.height / 2, 1.0])
    c = c[:2] / c[2]
    nudge = np.vstack([cv2.getRotationMatrix2D((float(c[0]), float(c[1])), 6.0, 1.1), [0, 0, 1]])
    nudge[0, 2] += 50
    nudge[1, 2] -= 30
    start = nudge @ free.H
    snapped = painted.align(model, frame, start)
    cv2.imwrite(str(out / f"{args.name}_frame.png"), frame)
    shutil.copy(args.picture, out / f"{args.name}_picture.png")
    info = {
        "background": "#" + hx,
        "bbox": list(model.bbox),
        "painted_share": model.painted_share,
        "free": {"H": free.H.ravel().tolist(), "ncc": free.ncc, "coarse": free.coarse},
        "start": start.ravel().tolist(),
        "snapped": {"H": snapped.H.ravel().tolist(), "ncc": snapped.ncc},
    }
    (out / f"{args.name}.json").write_text(json.dumps(info, indent=1))
    print(f"free: ncc {free.ncc:.3f} (search {free.coarse:.3f}), {free.seconds}; from start: ncc {snapped.ncc:.3f}, {snapped.seconds}")


if __name__ == "__main__":
    main()
