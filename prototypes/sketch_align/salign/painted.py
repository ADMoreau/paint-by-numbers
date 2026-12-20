"""Finding the image on a canvas that is already partly painted ("painted snap").

Once paint goes on, the pencil or chalk lines the sketch aligner looks for are mostly covered. What
the camera sees instead is the painting so far, which should look like the plan's "after layer"
picture for the last layer done. So this matches light and dark *areas*, not lines:

1. **Model.** The after-layer picture in grey, and a mask of where paint should be by now (thin
   lines dropped, gaps closed, plus a margin of bare canvas round it). Everything outside the mask,
   such as the empty canvas, the table, tape and paint pots, is ignored.
2. **Search.** The masked picture slides over a 256-pixel copy of the frame at every size and every
   turn (normalised correlation, so exposure doesn't matter), plus a finer search near a rough
   placement if there is one. The canvas can sit at any angle to the phone.
3. **Refine.** Robust Gauss-Newton (Levenberg-Marquardt) on the frame's brightness against
   ``a * picture + b``: position, size and turn first, then shear, then full perspective, coarse to
   fine. Huber weights let unpainted patches, glare and a stray hand count less.

All placements map *image* pixels (of the after-layer picture) to *frame* pixels, as 3x3 arrays.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

WORK_LONG = 256  # the search runs on the frame scaled to this long side


def _odd(v: float) -> int:
    k = max(3, int(round(v)))
    return k if k % 2 else k + 1


def _ellipse(k: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


class PaintedModel:
    """The after-layer picture as the painted snap sees it. ``background``: the canvas colour (BGR)."""

    def __init__(self, picture: np.ndarray, background, diff: float = 30.0):
        h, w = picture.shape[:2]
        L = max(w, h)
        self.width, self.height = w, h
        self.lum = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY).astype(np.float32)
        painted = (np.abs(picture.astype(np.int32) - np.asarray(background, np.int32)).sum(2) > diff).astype(np.uint8)
        painted = cv2.morphologyEx(painted, cv2.MORPH_OPEN, _ellipse(_odd(0.012 * L)))  # thin lines aren't painted areas
        self.painted_share = float(painted.mean())
        k = _odd(0.06 * L)
        mask = cv2.morphologyEx(painted, cv2.MORPH_CLOSE, _ellipse(k))
        self.mask = cv2.dilate(mask, _ellipse(_odd(k // 2)))  # plus a margin of bare canvas
        ys, xs = np.nonzero(self.mask)
        if len(xs) == 0:
            self.bbox = (0, 0, w, h)
        else:
            self.bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)  # x0, y0, x1, y1

    @property
    def usable(self) -> bool:
        return self.painted_share >= 0.01


@dataclass
class Candidate:
    score: float
    H: np.ndarray  # image px -> frame px


def _work(frame: np.ndarray):
    f = WORK_LONG / max(frame.shape[:2])
    small = cv2.resize(frame, None, fx=f, fy=f, interpolation=cv2.INTER_AREA).astype(np.float32)
    return f, cv2.GaussianBlur(small, (0, 0), 1.0)


def search(model: PaintedModel, frame: np.ndarray, angles, scales) -> list[Candidate]:
    """Best spot for each size and turn. ``scales``: the painted area's long side in work px;
    ``angles``: degrees, as cv2.getRotationMatrix2D takes them."""
    f, fr = _work(frame)
    H_, W_ = fr.shape
    x0, y0, x1, y1 = model.bbox
    lum = model.lum[y0:y1, x0:x1]
    mask = model.mask[y0:y1, x0:x1].astype(np.float32)
    out = []
    for sc in scales:
        ff = sc / max(lum.shape)
        L = cv2.resize(lum, None, fx=ff, fy=ff, interpolation=cv2.INTER_AREA)
        if min(L.shape) < 8:
            continue
        L = cv2.GaussianBlur(L, (0, 0), 1.0)
        M = cv2.resize(mask, (L.shape[1], L.shape[0]), interpolation=cv2.INTER_LINEAR)
        h, w = L.shape
        for a in angles:
            R = cv2.getRotationMatrix2D((w / 2, h / 2), float(a), 1.0)
            c, s = abs(R[0, 0]), abs(R[0, 1])
            nw, nh = int(h * s + w * c) + 1, int(h * c + w * s) + 1
            if nw >= W_ or nh >= H_:
                continue
            R[0, 2] += nw / 2 - w / 2
            R[1, 2] += nh / 2 - h / 2
            T = cv2.warpAffine(L, R, (nw, nh))
            Mk = (cv2.warpAffine(M, R, (nw, nh)) > 0.5).astype(np.float32)
            m = cv2.matchTemplate(fr, T, cv2.TM_CCOEFF_NORMED, mask=Mk)
            m[~np.isfinite(m)] = -1
            _, mx, _, loc = cv2.minMaxLoc(m)
            # image px -> crop -> scaled -> turned -> placed (work px) -> frame px
            A = np.vstack([R, [0, 0, 1]]) @ np.diag([ff, ff, 1.0]) @ np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]])
            A[0, 2] += loc[0]
            A[1, 2] += loc[1]
            out.append(Candidate(float(mx), np.diag([1 / f, 1 / f, 1.0]) @ A))
    out.sort(key=lambda c: -c.score)
    return out


def _apply(H: np.ndarray, x: float, y: float):
    q = H @ np.array([x, y, 1.0])
    return q[:2] / q[2]


def _bilinear(img, x, y):
    h, w = img.shape
    x = np.clip(x, 0, w - 1.001)
    y = np.clip(y, 0, h - 1.001)
    x0 = x.astype(np.int64)
    y0 = y.astype(np.int64)
    fx = x - x0
    fy = y - y0
    return (img[y0, x0] * (1 - fx) + img[y0, x0 + 1] * fx) * (1 - fy) + (img[y0 + 1, x0] * (1 - fx) + img[y0 + 1, x0 + 1] * fx) * fy


KIND_N = {"similarity": 4, "affine": 6, "homography": 8}
# coarse to fine: (frame px between samples, blur in samples, what may change)
LEVELS = ((8, 3.0, "similarity"), (8, 3.0, "affine"), (4, 2.0, "affine"), (4, 2.0, "homography"), (2, 1.2, "homography"))


def _update(kind: str, d) -> np.ndarray:
    D = np.eye(3)
    if kind == "similarity":
        a, b, tx, ty = d
        D[0, 0] += a
        D[1, 1] += a
        D[0, 1] -= b
        D[1, 0] += b
        D[0, 2] += tx
        D[1, 2] += ty
    else:
        D[0, 0] += d[0]
        D[0, 1] += d[1]
        D[0, 2] += d[2]
        D[1, 0] += d[3]
        D[1, 1] += d[4]
        D[1, 2] += d[5]
        if kind == "homography":
            D[2, 0] += d[6]
            D[2, 1] += d[7]
    return D


def refine(model: PaintedModel, frame: np.ndarray, H: np.ndarray, levels=LEVELS, iters: int = 20, max_points: int = 12000):
    """Fit placement ``H`` (image px -> frame px) so frame(H x) ~ a * picture(x) + b over the mask.
    The update is composed on the image side in normalised coordinates, H <- H N^-1 (I + D) N.
    Returns the placement and the final normalised correlation."""
    frame = frame.astype(np.float32)
    ih, iw = model.lum.shape
    sN = max(iw, ih) / 2
    N = np.array([[1 / sN, 0, -iw / 2 / sN], [0, 1 / sN, -ih / 2 / sN], [0, 0, 1.0]])
    Ni = np.linalg.inv(N)
    H = H / H[2, 2]
    Fh, Fw = frame.shape
    ncc = -1.0
    for spacing, blur, kind in levels:
        n = KIND_N[kind]
        s = np.sqrt(abs(np.linalg.det(H[:2, :2])))  # frame px per image px
        f = min(1.0, max(s / spacing, 32 / max(iw, ih)))  # samples per image px
        T = cv2.GaussianBlur(cv2.resize(model.lum, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), (0, 0), blur)
        M = cv2.resize(model.mask, (T.shape[1], T.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        ys, xs = np.nonzero(M)
        X = (xs + 0.5) / f - 0.5  # image px
        Y = (ys + 0.5) / f - 0.5
        # only samples that land in view now (with a margin): close up, most of the picture is outside
        w0 = H[2, 0] * X + H[2, 1] * Y + H[2, 2]
        u0 = (H[0, 0] * X + H[0, 1] * Y + H[0, 2]) / w0
        v0 = (H[1, 0] * X + H[1, 1] * Y + H[1, 2]) / w0
        mx, my = 0.15 * Fw, 0.15 * Fh
        near = (w0 > 0) & (u0 > -mx) & (v0 > -my) & (u0 < Fw + mx) & (v0 < Fh + my)
        if near.sum() < 50:
            return H, -1.0
        if kind == "homography" and near.mean() < 0.5:
            kind, n = "affine", 6  # with under half the picture in view, perspective is poorly pinned down: keep it as it is
        xs, ys, X, Y = xs[near], ys[near], X[near], Y[near]
        step = max(1, len(xs) // max_points)
        xs, ys, X, Y = xs[::step], ys[::step], X[::step], Y[::step]
        tv = T[ys, xs].astype(np.float64)
        Xc, Yc = X - iw / 2, Y - ih / 2
        xn, yn = Xc / sN, Yc / sN
        fb = cv2.GaussianBlur(frame, (0, 0), max(0.5, blur * s / f))
        gx = cv2.Sobel(fb, cv2.CV_32F, 1, 0, ksize=3) / 8
        gy = cv2.Sobel(fb, cv2.CV_32F, 0, 1, ksize=3) / 8

        def evaluate(H):
            w = H[2, 0] * X + H[2, 1] * Y + H[2, 2]
            u = (H[0, 0] * X + H[0, 1] * Y + H[0, 2]) / w
            v = (H[1, 0] * X + H[1, 1] * Y + H[1, 2]) / w
            inside = (w > 0) & (u >= 1) & (v >= 1) & (u < Fw - 2) & (v < Fh - 2)
            F = _bilinear(fb, u, v)
            if inside.sum() < 50:
                return None
            A = np.column_stack([tv[inside], np.ones(inside.sum())])
            a, b = np.linalg.lstsq(A, F[inside], rcond=None)[0]
            return u, v, w, inside, F, F - (a * tv + b)

        def cost(res, inside, k):
            r = np.abs(res[inside])
            hub = np.where(r <= k, 0.5 * r * r, k * (r - 0.5 * k)).sum()
            return (hub + (~inside).sum() * 0.5 * k * k) / len(res)  # out of view: a flat penalty

        e = evaluate(H)
        if e is None:
            return H, -1.0
        u, v, w, inside, F, res = e
        k = 1.5 * (1.4826 * np.median(np.abs(res[inside])) + 1e-6)
        c0 = cost(res, inside, k)
        lam = 1e-3
        for _ in range(iters):
            Gx = _bilinear(gx, u, v)
            Gy = _bilinear(gy, u, v)
            # brightness change per image-px move of the sample point (chain rule through H)
            gX = Gx * (H[0, 0] - u * H[2, 0]) / w + Gy * (H[1, 0] - v * H[2, 0]) / w
            gY = Gx * (H[0, 1] - u * H[2, 1]) / w + Gy * (H[1, 1] - v * H[2, 1]) / w
            if kind == "similarity":
                cols = [gX * Xc + gY * Yc, -gX * Yc + gY * Xc, gX * sN, gY * sN]
            else:
                cols = [gX * Xc, gX * Yc, gX * sN, gY * Xc, gY * Yc, gY * sN]
                if kind == "homography":
                    p = gX * Xc + gY * Yc
                    cols += [-p * xn, -p * yn]
            J = np.column_stack(cols + [-tv, -np.ones_like(tv)])
            wt = np.where(np.abs(res) <= k, 1.0, k / np.maximum(np.abs(res), 1e-9)) * inside
            JW = J * wt[:, None]
            A = JW.T @ J
            g = JW.T @ (-res)
            improved = False
            for _ in range(6):
                d = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), g)
                Hn = H @ Ni @ _update(kind, d[:n]) @ N
                Hn /= Hn[2, 2]
                en = evaluate(Hn)
                if en is not None:
                    c1 = cost(en[5], en[3], k)
                    if c1 < c0:
                        H, c0 = Hn, c1
                        u, v, w, inside, F, res = en
                        lam = max(lam / 3, 1e-6)
                        improved = True
                        break
                lam *= 4
            if not improved or np.abs(d[:n]).max() < 1e-5:
                break
        ncc = float(np.corrcoef(F[inside], tv[inside])[0, 1])
    return H, ncc


@dataclass
class Result:
    H: np.ndarray  # image px -> frame px
    ncc: float  # final normalised correlation over the mask: about 0.8 when right, under 0.7 when lost
    coarse: float  # the search score it started from
    seconds: dict = field(default_factory=dict)


def _pose(H: np.ndarray, model: PaintedModel, f: float):
    """Turn (degrees, as getRotationMatrix2D) and painted-area long side (work px) of placement H."""
    Hw = np.diag([f, f, 1.0]) @ H
    x0, y0, x1, y1 = model.bbox
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    p = _apply(Hw, cx, cy)
    q = _apply(Hw, cx + 1, cy)
    r = _apply(Hw, cx, cy + 1)
    (ax, ay), (bx, by) = q - p, r - p
    scale = np.sqrt(abs(ax * by - ay * bx))
    angle = np.degrees(np.arctan2(-(q - p)[1], (q - p)[0]))
    return angle, scale * max(x1 - x0, y1 - y0)


ACCEPT = 0.75  # a start that refines to this correlation is taken without searching
FOUND = 0.5  # below this the picture wasn't found


def align(model: PaintedModel, frame: np.ndarray, start: np.ndarray | None = None, n_refine: int = 3) -> Result | None:
    """Find the painted picture in a grey camera frame. ``start``: a rough placement (image px ->
    frame px). It is refined first, and if that fits well enough nothing more is done; otherwise
    the whole frame is searched (and around the start), and the best few spots are refined."""
    import time

    secs = {}
    t = time.perf_counter()
    first = None
    if start is not None:
        H, ncc = refine(model, frame, start / start[2, 2])
        first = Result(H, ncc, -1.0)
        secs["start"] = time.perf_counter() - t
        if ncc >= ACCEPT:
            first.seconds = secs
            return first
    t = time.perf_counter()
    f = WORK_LONG / max(frame.shape[:2])
    scales = np.exp(np.arange(np.log(0.25 * WORK_LONG), np.log(1.0 * WORK_LONG), np.log(1.07)))
    cands = search(model, frame, np.arange(0, 360, 6), scales)
    if start is not None:
        a0, s0 = _pose(start, model, f)
        near = search(model, frame, a0 + np.arange(-12, 12.1, 3), s0 * np.exp(np.arange(-0.25, 0.251, np.log(1.06))))
        cands = sorted(cands + near, key=lambda c: -c.score)
    secs["search"] = time.perf_counter() - t
    t = time.perf_counter()
    # the best few clearly different spots
    x0, y0, x1, y1 = model.bbox
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    picks: list[Candidate] = []
    for c in cands:
        p = _apply(c.H, cx, cy)
        size = np.sqrt(abs(np.linalg.det(c.H[:2, :2]))) * max(x1 - x0, y1 - y0)
        if all(np.hypot(*(p - _apply(q.H, cx, cy))) > 0.08 * size for q in picks):
            picks.append(c)
        if len(picks) == n_refine:
            break
    best = first
    for c in picks:
        H, ncc = refine(model, frame, c.H)
        if best is None or ncc > best.ncc:
            best = Result(H, ncc, c.score)
    secs["refine"] = time.perf_counter() - t
    if best is not None:
        best.seconds = secs
    return best
