"""Hybrid ball detector, part 1: a ball inside a box (a CNN box, or a square around a predicted position).
Detection primitives only; the per-frame fusion is in pool.fusion.

Why. The colour detector (pool.detection) finds a ball only if its pixels are labelled with the ball's colour.
On the match (session 2026-11-27_redyellow_tripod, daylight) the black ball's core is dark grey (median L* 38-51,
a* 2-7, b* -5..+9 inside the circles fitted in 19 CNN boxes without a colour detection): it ties with the
dark-blue ball shadows that the cloth colour model contains, half of its pixels are labelled cloth,
and it is never found. The ball CNN (pool.cnn) does box it, and 8 other real balls the colour detector missed.
A CNN box says "a ball is about here" (a few px coarse); `ball_from_box` turns it into a measured ball without
using the colour labels: the OUTLINE of the ball is found from edges, and the colour is read only afterwards,
inside the fitted circle, to name the class and to refuse what is not a ball (a hand, the cue).

Method (course: week 3 edges, week 1 RANSAC + least squares; week 2 colour spaces)
  1. Crop = the box grown by `grow_radii` expected radii on every side (the ball is then fully inside).
  2. Edges without colour labels: the crop in CIE L*a*b* (Euclidean distance ~ perceived colour), Gaussian
     smoothing, Sobel derivatives of the three channels, and Canny (non-maximum suppression + hysteresis) on
     the channel of largest gradient at each pixel (cv2.Canny's multi-channel form). A red or yellow ball
     differs from the blue cloth mostly in a* / b*, the cue ball and the black ball mostly in L*: the three
     channels together see every ball's outline.
  3. RANSAC circle (fit_circle_ransac, from scratch) through the edge pixels, radius within
     [r_lo, r_hi] x the expected radius f R / Z. Edges of a neighbouring ball, of the cue, of the shadow and
     of the highlight are outliers. Up to `max_circles` circles are extracted one after the other (the inliers
     of each are removed); among those with enough arc support, the box's ball is the one of least
         cost = distance to the box centre / r + 2 |r / r_expected - 1| + (1 - arc support)
     (a touching pair gives two good circles: the box is centred on its own ball; a spurious circle through
     parts of both outlines is off in size and arc).
  4. Class from the colour INSIDE the circle (inner `core_frac` of the radius): black = dark and nearly
     neutral, cue = bright and nearly neutral, red / yellow = enough strongly red (a* high) or strongly yellow
     (b* high) pixels. Skin and the cue's wood lie between red and yellow with a low chroma and are refused.
     (Planned: the nearest reference shade of detection's colour model with a distance limit. The data
     contradicted it: the model's red shades include pale pinks that skin matches better than the match's
     red balls do; see disc_colour.)
  5. Checks: arc support, radius against the class's own expected radius (the cue ball is smaller), centre in
     the region of possible ball centres (detection.centre_region).
Every threshold is in BoxParams, with the measurement it comes from.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np

from pool import detection as det
from pool.types import Detection

N_ARC_BINS = 24                # arc support = fraction of 24 angular bins (15 deg each) ...
MIN_BIN_POINTS = 2             # ... holding at least 2 inliers (a bin is 4-5 px of a ball's outline, i.e. ~4-5
                               # Canny pixels; a lone noise point near the circle does not support it)
MIN_CIRCLE_INLIERS = 8         # a circle needs at least this many inlier points ...
MIN_CIRCLE_DENSITY = 0.10      # ... and at least 0.1 inlier per pixel of its circumference (2 pi r)
MIN_CIRCLE_ARC = 0.25          # ... spread over at least a quarter of the circumference (6 of 24 bins)


# ------------------------------------------------------------------------------------------------
# RANSAC circle (from scratch)
# ------------------------------------------------------------------------------------------------

def circle_through(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Circumscribed circles of K point triples (each (K, 2)). Returns (centres (K, 2), radii (K,)); NaN for
    (nearly) collinear triples.

    The centre c is equidistant from the three points: |c - p1|^2 = |c - p2|^2 = |c - p3|^2. Subtracting the
    first equation from the two others cancels |c|^2 and leaves a 2 x 2 LINEAR system (the perpendicular
    bisectors of p1p2 and p1p3):
        2 (p2 - p1) . c = |p2|^2 - |p1|^2
        2 (p3 - p1) . c = |p3|^2 - |p1|^2
    solved by Cramer's rule; its determinant is twice the signed area of the triangle (0 when collinear)."""
    a = 2 * (p2 - p1)
    b = 2 * (p3 - p1)
    ra = (p2 ** 2).sum(1) - (p1 ** 2).sum(1)
    rb = (p3 ** 2).sum(1) - (p1 ** 2).sum(1)
    D = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        cx = (ra * b[:, 1] - rb * a[:, 1]) / D
        cy = (a[:, 0] * rb - b[:, 0] * ra) / D
    bad = np.abs(D) < 1e-9
    cx[bad] = np.nan
    cy[bad] = np.nan
    c = np.column_stack([cx, cy])
    return c, np.linalg.norm(p1 - c, axis=1)


def circle_kasa(points: np.ndarray) -> tuple[np.ndarray, float]:
    """Algebraic (Kasa) circle fit: minimise sum_i (x_i^2 + y_i^2 + D x_i + E y_i + F)^2, LINEAR least squares
    in (D, E, F); centre (-D/2, -E/2), radius sqrt(cx^2 + cy^2 - F). Exact on exact data, but it minimises an
    algebraic, not a geometric, error, and shrinks the radius on a short noisy arc: only a starting point."""
    x, y = points[:, 0], points[:, 1]
    A = np.column_stack([x, y, np.ones_like(x)])
    D, E, F = np.linalg.lstsq(A, -(x ** 2 + y ** 2), rcond=None)[0]
    c = np.array([-D / 2, -E / 2])
    return c, float(np.sqrt(max(c @ c - F, 0.0)))


def circle_gauss_newton(points: np.ndarray, c: np.ndarray, r: float, r_min: float, r_max: float,
                        n_steps: int = 10) -> tuple[np.ndarray, float]:
    """Geometric circle fit: minimise sum_i e_i^2 with e_i = |p_i - c| - r (the distance of each point to the
    circle), by Gauss-Newton from (c, r). With d_i = |p_i - c| and n_i = (p_i - c) / d_i, the Jacobian row is
    de_i / d(cx, cy, r) = (-n_ix, -n_iy, -1); each step solves J delta = -e in the least-squares sense.
    The radius is clipped into [r_min, r_max] after every step."""
    c = np.asarray(c, float).copy()
    for _ in range(n_steps):
        d = np.maximum(np.linalg.norm(points - c, axis=1), 1e-9)
        n = (points - c) / d[:, None]
        e = d - r
        J = np.column_stack([-n, -np.ones(len(points))])
        delta = np.linalg.lstsq(J, -e, rcond=None)[0]
        c = c + delta[:2]
        r = float(np.clip(r + delta[2], r_min, r_max))
        if np.abs(delta).max() < 1e-4:
            break
    return c, r


def arc_support(points: np.ndarray, c: np.ndarray, n_bins: int = N_ARC_BINS, min_points: int = MIN_BIN_POINTS) -> float:
    """Fraction of the circumference around c (in n_bins equal angular sectors) that holds at least `min_points`
    of the points (the inliers of a circle)."""
    if not len(points):
        return 0.0
    ang = np.arctan2(points[:, 1] - c[1], points[:, 0] - c[0])
    bins = np.floor((ang + np.pi) / (2 * np.pi) * n_bins).astype(int) % n_bins
    return float(np.sum(np.bincount(bins, minlength=n_bins) >= min_points)) / n_bins


def fit_circle_ransac(points, r_min, r_max, tol=1.5, n_iter=200, rng=None) -> dict | None:
    """RANSAC circle through 2-D points (N, 2). Returns None if no acceptable circle, else
    dict(u, v, r, inliers=bool mask (N,), arc=fraction of the circumference supported by inliers (24 angular
    bins holding >= 2 inliers each, arc_support), n_inliers, rms = RMS geometric distance of the inliers to the circle (px)).

    RANSAC (Fischler & Bolles 1981; course week 1, as geometry.fit_line_ransac for lines):
      * minimal sample: 3 points define one circle (circle_through), rejected if its radius is outside
        [r_min, r_max] (the expected ball size: this also rejects nearly collinear triples, whose circle is huge);
      * consensus: the points within `tol` px of the circle, | |p - c| - r | < tol;
      * keep the circle with the most inliers (ties: the larger arc support). The n_iter samples are drawn and
        scored at once (an (n_iter, N) distance matrix). Number of rounds: N = log(1 - p) / log(1 - w^3) for an
        inlier ratio w; w = 0.4 and p = 0.999 give 105, so 200 leaves a margin for unlucky draws on short arcs;
      * refinement on the inliers: Kasa algebraic fit (linear) as a start, then Gauss-Newton on the geometric
        distance (circle_gauss_newton, radius kept in [r_min, r_max]); the inliers are recomputed and the
        refinement repeated once. If the Kasa start is far off (a short arc), the RANSAC circle is the start.
    Acceptable = at least MIN_CIRCLE_INLIERS inliers, MIN_CIRCLE_DENSITY inliers per pixel of circumference, and
    an arc support of at least MIN_CIRCLE_ARC: random points (texture, noise) do not make a circle.
    Deterministic for a given `rng` (default: np.random.default_rng(0))."""
    pts = np.asarray(points, float).reshape(-1, 2)
    n = len(pts)
    if n < 3:
        return None
    rng = np.random.default_rng(0) if rng is None else rng
    # n_iter random triples of distinct indices
    idx = np.argsort(rng.random((n_iter, n)), axis=1)[:, :3] if n <= 64 else _triples(rng, n, n_iter)
    c, r = circle_through(pts[idx[:, 0]], pts[idx[:, 1]], pts[idx[:, 2]])
    ok = np.isfinite(r) & (r >= r_min) & (r <= r_max)
    if not ok.any():
        return None
    c, r = c[ok], r[ok]
    resid = np.abs(np.linalg.norm(pts[None, :, :] - c[:, None, :], axis=2) - r[:, None])      # (K, N)
    inl = resid < tol
    counts = inl.sum(1)
    top = np.flatnonzero(counts == counts.max())
    if len(top) > 1:                                                         # ties: larger arc support
        top = top[np.argmax([arc_support(pts[inl[k]], c[k]) for k in top])]
    else:
        top = top[0]
    best_c, best_r, best_inl = c[top], float(r[top]), inl[top]
    if best_inl.sum() < 3:
        return None

    # least-squares refinement on the inliers (twice: the inliers are recomputed after the first refit)
    cc, rr = best_c, best_r
    for _ in range(2):
        sel = pts[best_inl]
        if len(sel) < 3:
            break
        k_c, k_r = circle_kasa(sel)
        start_c, start_r = (k_c, float(np.clip(k_r, r_min, r_max))) if (
            np.linalg.norm(k_c - cc) < 0.5 * rr and r_min * 0.8 <= k_r <= r_max * 1.25) else (cc, rr)
        cc, rr = circle_gauss_newton(sel, start_c, start_r, r_min, r_max)
        best_inl = np.abs(np.linalg.norm(pts - cc, axis=1) - rr) < tol
    n_inl = int(best_inl.sum())
    arc = arc_support(pts[best_inl], cc)
    if n_inl < max(MIN_CIRCLE_INLIERS, MIN_CIRCLE_DENSITY * 2 * np.pi * rr) or arc < MIN_CIRCLE_ARC:
        return None
    e = np.linalg.norm(pts[best_inl] - cc, axis=1) - rr
    return dict(u=float(cc[0]), v=float(cc[1]), r=float(rr), inliers=best_inl, arc=float(arc), n_inliers=n_inl,
                rms=float(np.sqrt(np.mean(e ** 2))))


def _triples(rng, n: int, k: int) -> np.ndarray:
    """k triples of distinct indices in [0, n) (redraws the rare triples with a repeated index)."""
    t = rng.integers(0, n, size=(k, 3))
    bad = (t[:, 0] == t[:, 1]) | (t[:, 0] == t[:, 2]) | (t[:, 1] == t[:, 2])
    while bad.any():
        t[bad] = rng.integers(0, n, size=(int(bad.sum()), 3))
        bad = (t[:, 0] == t[:, 1]) | (t[:, 0] == t[:, 2]) | (t[:, 1] == t[:, 2])
    return t


# ------------------------------------------------------------------------------------------------
# A ball inside a box
# ------------------------------------------------------------------------------------------------

@dataclass
class BoxParams:
    """Thresholds of ball_from_box. Pixels are raw 4K pixels; r = expected ball radius (f R / Z, 18-25 px on the
    2026-11-27_redyellow_tripod session). Lab = CIE L*a*b* (L* in [0, 100]) as given by cv2.cvtColor on a float
    image in [0, 1].
    The measurements behind each value are in its comment."""
    # crop and edges
    grow_radii: float = 1.0        # crop = box + 1 r on every side: CNN boxes are 2.1-2.9 r wide
                                   # and off-centre by < 0.3 r, so the whole ball and a ring of cloth are inside
    blur_sigma: float = 1.0        # Gaussian smoothing before Sobel (px); the ball outline is ~2-3 px wide at 4K
    canny_lo: float = 2.0          # Canny hysteresis thresholds on the Lab gradient (Lab units per px). Set by eye on
                                   # enlarged crops (ball outlines closed, cloth texture silent)
    canny_hi: float = 4.0
    # circle
    r_lo: float = 0.85             # RANSAC radius range, x the expected radius (cue: R_cue, others R_obj)
    r_hi: float = 1.15
    tol_px: float = 1.5            # inlier distance to the circle (px)
    n_iter: int = 200
    max_circles: int = 3           # circles extracted one after the other (touching pair + the cue / a shadow)
    min_arc: float = 0.55          # arc support of the box's ball (fraction of 24 bins). Real balls: 0.62-1.00 (61 balls);
                                   # circles fitted on hands / sleeves / the cue: mostly 0.42-0.50
    # colour, inside the circle. Measured on the 2026-11-27 match (daylight): 61 balls (boxes the colour detector
    # missed + balls boxed by the CNN on frames 21000-69000) and 1613 ball-sized discs on hands, the cue and sleeves
    # (frames 16700, 20600, 66000, 72000). Per-pixel fractions over the core disc:
    core_frac: float = 0.75        # pixels within 0.75 r of the centre (the rim mixes with the cloth)
    red_a_min: float = 25.0        # "red pixel": a* >= 25 and chroma >= 30 (red balls: median a* 13-60, b* 20-53)
    red_chroma_min: float = 30.0
    red_frac_min: float = 0.25     # red balls: 0.30-1.00 of the disc (0.30 = a ball whose top half is a yellow-white
                                   # highlight near the window); skin, wood, sleeves: <= 0.11, except discs that
                                   # overlap a real red ball (0.25)
    red_chroma_med_min: float = 35.0  # ... and the chroma of the disc's median >= 35 (red balls 43.6-65.9; a red ball
                                      # half covered by a white sleeve, frame 45000: 11-23; skin <= 38)
    yellow_b_min: float = 50.0     # "yellow pixel": b* >= 50 and a* <= 5 (yellow balls: median b* 85-92, a* -23..-16)
    yellow_a_max: float = 5.0      # (yellow balls: a* -23..-16; the orange-yellow highlight on red balls near the window:
                                   # a* ~ 9-13, so it must not count as yellow)
    yellow_frac_min: float = 0.5   # yellow balls: 0.82-1.00; skin / cue wood: <= 0.26
    yellow_chroma_med_min: float = 60.0  # ... and median chroma >= 60 (yellow balls 87.8-94.4; skin, wood <= 35)
    cue_L_min: float = 90.0        # cue: median L* >= 90 (cue balls: 99.3-99.9, over-exposed) ...
    cue_chroma_max: float = 12.0   # ... chroma of the median <= 12 (cue balls 1.8-7.0) ...
    cue_bright_min: float = 0.5    # ... and >= half of the disc "bright" (L* >= 90, chroma <= 12; cue balls 0.67-1.00).
                                   # NOTE: over-exposed pale hands pass these too (median L* 99, up to 0.91 bright):
                                   # a hand is refused by the circle test (outline), not by its colour
    black_L_min: float = 30.0      # black: 30 <= median L* <= 55 (black ball: 37.8-50.9; a dark sleeve with the
    black_L_max: float = 55.0      # cue's ferrule, frame 66000: 22) ...
    black_chroma_max: float = 12.0  # ... chroma of the median <= 12 (black ball 2.2-9.5; dark sleeves 8.7-13.9) ...
    black_b_min: float = -10.0     # ... median b* >= -10 (black ball -5.1..+9.1; a ball shadow is bluer, see pockets) ...
    black_dark_min: float = 0.5    # ... and >= half of the disc darker than L* 55 (black ball 0.64-0.85)
    black_bright_max: float = 0.10  # ... and <= 10 % of it bright (glints: 0.00-0.03; the cue's white ferrule over a
                                    # dark sleeve, frame 66000: more)
    seed: int = 0                  # RANSAC random generator seed (deterministic output)


_REGION_CACHE: dict = {}


def _centre_poly(cam, pose, R_obj):
    key = (id(cam), id(pose), float(R_obj))
    hit = _REGION_CACHE.get(key)
    if hit is None or hit[0] is not cam or hit[1] is not pose:    # the entry keeps cam and pose alive (ids not reused)
        _REGION_CACHE.clear()
        hit = _REGION_CACHE[key] = (cam, pose, det.centre_region(cam, pose, R_obj))
    return hit[2]


def lab_float(img_bgr: np.ndarray) -> np.ndarray:
    """True-scale CIE L*a*b* (L* in [0, 100]) of a BGR uint8 image, float32."""
    return cv2.cvtColor(img_bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)


def lab_edges(lab: np.ndarray, p: BoxParams) -> np.ndarray:
    """Canny edges of a Lab image without colour labels: Gaussian smoothing, Sobel derivatives of L*, a*, b*,
    then cv2.Canny on the (dx, dy) pair, which at each pixel uses the channel of largest gradient (L2 norm).
    Thresholds in Lab units per pixel: the 3x3 Sobel of a ramp of slope s is 8 s, and the derivatives are
    passed to Canny as int16 x 10 / 8, i.e. 10 x the slope."""
    sm = cv2.GaussianBlur(lab, (0, 0), p.blur_sigma)
    dx = cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3) * (10 / 8)
    dy = cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3) * (10 / 8)
    dx = np.clip(np.round(dx), -32767, 32767).astype(np.int16)
    dy = np.clip(np.round(dy), -32767, 32767).astype(np.int16)
    return cv2.Canny(dx, dy, 10 * p.canny_lo, 10 * p.canny_hi, L2gradient=True) > 0


def disc_colour(lab: np.ndarray, u: float, v: float, r: float, model: det.ColourModel, p: BoxParams) -> dict:
    """Colour statistics of the pixels within core_frac r of (u, v) (crop coordinates): median L*, a*, b*, the
    chroma of the median, and the fractions of red / yellow / bright / dark pixels (thresholds in BoxParams).
    For the record, also the weighted-Lab distance of the median of the most saturated pixels to the nearest
    red and yellow shade of the colour model (detection.classify_ball's colour), not used in the decision: the
    model's red shades include pale pinks that skin matches better than the match's red balls do (skin 2.9-15,
    red balls 0.5-11), so no distance limit separates them on this session."""
    yy, xx = np.indices(lab.shape[:2])
    m = (xx - u) ** 2 + (yy - v) ** 2 < (p.core_frac * r) ** 2
    px = lab[m].astype(float)
    if len(px) < 10:
        return dict(n=len(px))
    L, a, b = px.T
    ch = np.hypot(a, b)
    med = np.median(px, axis=0)
    sat = px[ch >= np.percentile(ch, 60)] if np.percentile(ch, 70) > 30 else px
    d = det.classify_lab(np.median(sat, axis=0).reshape(1, 1, 3), model)[1].ravel()     # (5,) distance per class
    return dict(n=len(px), L=float(med[0]), a=float(med[1]), b=float(med[2]), chroma=float(np.hypot(*med[1:])),
                f_red=float(np.mean((a >= p.red_a_min) & (ch >= p.red_chroma_min))),
                f_yellow=float(np.mean((b >= p.yellow_b_min) & (a <= p.yellow_a_max))),
                f_bright=float(np.mean((L >= p.cue_L_min) & (ch <= p.cue_chroma_max))),
                f_dark=float(np.mean(L <= p.black_L_max)),
                d_red=float(d[1]), d_yellow=float(d[2]))


def colour_class(c: dict, p: BoxParams) -> str | None:
    """Ball class from disc_colour's statistics, or None if it is not a ball colour (see BoxParams)."""
    if c.get("n", 0) < 10:
        return None
    if (p.black_L_min <= c["L"] <= p.black_L_max and c["chroma"] <= p.black_chroma_max and c["b"] >= p.black_b_min
            and c["f_dark"] >= p.black_dark_min and c["f_bright"] <= p.black_bright_max):
        return "black"
    if c["L"] >= p.cue_L_min and c["chroma"] <= p.cue_chroma_max and c["f_bright"] >= p.cue_bright_min:
        return "cue"
    if c["f_yellow"] >= p.yellow_frac_min and c["f_yellow"] > c["f_red"] and c["chroma"] >= p.yellow_chroma_med_min:
        return "yellow"
    if c["f_red"] >= p.red_frac_min and c["f_red"] > c["f_yellow"] and c["chroma"] >= p.red_chroma_med_min:
        return "red"
    return None


def extract_circles(pts: np.ndarray, r_min: float, r_max: float, tol: float, n_iter: int, max_circles: int,
                    rng) -> list[dict]:
    """Up to max_circles RANSAC circles (fit_circle_ransac), one after the other: the inliers of each circle are
    removed before the next search (sequential RANSAC, for several balls in one window)."""
    circles = []
    for _ in range(max_circles):
        fit = fit_circle_ransac(pts, r_min, r_max, tol, n_iter, rng)
        if fit is None:
            break
        circles.append(fit)
        pts = pts[~fit["inliers"]]
        if len(pts) < MIN_CIRCLE_INLIERS:
            break
    return circles


def choose_circle(circles: list[dict], centre, r_expected, w_dist: float = 1.0, w_arc: float = 1.0) -> dict:
    """The circle of a ball expected at `centre` with a radius near one of `r_expected` (px): least
        cost = w_dist distance to centre / r + 2 min_k |r / r_expected_k - 1| + w_arc (1 - arc support)
    (in radii; a touching pair gives two good circles, the window is centred on its own ball, and a spurious
    circle through parts of both outlines is off in size and arc). w_dist < 1, w_arc > 1 when the expected
    centre is coarse (pockets.black_on_table). Stores dist_centre and cost in each circle."""
    re = np.atleast_1d(np.asarray(r_expected, float))
    for c in circles:
        c["dist_centre"] = float(np.hypot(c["u"] - centre[0], c["v"] - centre[1]))
        c["cost"] = (w_dist * c["dist_centre"] / re[0] + 2 * float(np.min(np.abs(c["r"] / re - 1)))
                     + w_arc * (1 - c["arc"]))
    return min(circles, key=lambda c: c["cost"])


def ball_from_box(img_bgr, box, cam, pose, model, R_obj, R_cue, frame=0, t=float("nan"),
                  params: "BoxParams | None" = None) -> "tuple[Detection | None, dict]":
    """A ball inside box = (x0, y0, x1, y1) (raw pixels: a CNN box, or a square around a predicted position), or None.
    Detection: cls in {'cue', 'red', 'yellow', 'black'}, (u, v) = circle centre in raw pixels, r_px, score = arc support in [0, 1].
    The dict holds the diagnostics: reason ('ok' or why it was refused), the circles tried, the colour
    statistics of the chosen one, seconds."""
    t0 = time.perf_counter()
    p = params or BoxParams()
    x0, y0, x1, y1 = (float(c) for c in box[:4])
    bc = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    diag = dict(box=(x0, y0, x1, y1), reason="", circles=[])

    def done(reason, d=None):
        diag["reason"] = reason
        diag["seconds"] = time.perf_counter() - t0
        return d, diag

    r_obj = float(det.expected_radius([bc], cam, pose, R_obj)[0])
    r_cue = r_obj * R_cue / R_obj                     # f R / Z at (nearly) the same depth
    diag["r_expected"] = r_obj
    pad = p.grow_radii * r_obj
    h, w = img_bgr.shape[:2]
    cx0, cy0 = max(0, int(np.floor(x0 - pad))), max(0, int(np.floor(y0 - pad)))
    cx1, cy1 = min(w, int(np.ceil(x1 + pad)) + 1), min(h, int(np.ceil(y1 + pad)) + 1)
    if cx1 - cx0 < 2 * r_obj or cy1 - cy0 < 2 * r_obj:
        return done("box outside the frame")
    lab = lab_float(img_bgr[cy0:cy1, cx0:cx1])
    edges = lab_edges(lab, p)
    ys, xs = np.nonzero(edges)
    pts = np.column_stack([xs, ys]).astype(float)
    diag["n_edges"] = len(pts)
    circles = extract_circles(pts, p.r_lo * r_cue, p.r_hi * r_obj, p.tol_px, p.n_iter, p.max_circles,
                              np.random.default_rng(p.seed))
    for c in circles:
        c["u_raw"], c["v_raw"] = c["u"] + cx0, c["v"] + cy0
    diag["circles"] = [{k: v for k, v in c.items() if k != "inliers"} for c in circles]
    if not circles:
        return done("no circle")
    good = [c for c in circles if c["arc"] >= p.min_arc]
    if not good:
        best = max(circles, key=lambda c: c["arc"])
        diag.update(arc=best["arc"], u=best["u_raw"], v=best["v_raw"], r=best["r"])
        return done("arc support too low")
    c = choose_circle(good, bc - [cx0, cy0], (r_obj, r_cue))
    u, v, r = c["u_raw"], c["v_raw"], c["r"]
    diag.update(u=u, v=v, r=r, arc=c["arc"], n_inliers=c["n_inliers"], rms=c["rms"])
    col = disc_colour(lab, c["u"], c["v"], r, model, p)
    diag["colour"] = col
    cls = colour_class(col, p)
    diag["cls"] = cls
    if cls is None:
        return done("not a ball colour")
    er = float(det.expected_radius([[u, v]], cam, pose, R_cue if cls == "cue" else R_obj)[0])
    diag["r_ratio"] = r / er
    if not p.r_lo <= r / er <= p.r_hi:
        return done("radius off")
    if not det.in_region((u, v), _centre_poly(cam, pose, R_obj)):
        return done("centre outside the table")
    return done("ok", Detection(frame=frame, t=t, cls=cls, u=float(u), v=float(v), r_px=float(r),
                                score=float(c["arc"])))
