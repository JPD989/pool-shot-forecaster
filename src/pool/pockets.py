"""Balls at the pockets: the black ball against a dark pocket, by background subtraction.
Used by `detection.detect` as its optional step 6 (pass `empty` and `G`).

The problem. The colour detector separates balls from the blue cloth by colour. A black ball touching a pocket
merges with the pocket's dark opening: one dark blob, too large and of the wrong shape for the circle test.
`detection.reflective_black_candidates` looks for the lamps' two highlights on the ball instead, which works
on 1 frame in 22 of a still layout of session 2026-11-10_redyellow_tripod. The detector also reports "black" balls
in empty pockets.

What we know that colour does not: what the pocket looks like EMPTY. Every session films the empty table (for
the pose). With the frame-to-frame registration G of `stabilise.Registrar` (ORB + RANSAC homography on the
rails), that reference image is warped into the current frame, and

    change(u, v) = || Lab(current) - Lab(reference warped) ||       (CIE76 colour difference)

is ~0 wherever nothing changed: the dark pocket stays dark, and only the ball's highlight and the parts of the
ball over the cloth, the rail or the jaw light up.

The ball is then a disc of known radius (the expected radius from the pose, f R / Z): the matched filter
`changed (*) disc / disc area` gives, at every pixel, the fraction of a ball-sized disc centred there that changed.
Its maximum near each pocket is the candidate. Accepted if
  * its centre is a possible ball centre: inside the playing area (between the cushion-nose lines), within
    `search_radius` of the pocket;
  * enough of the disc changed (`min_changed`): a ball was put there;
  * enough of the disc is very dark (`min_dark`, L* < 35): it is the black ball, not a hand or a light change.

The same change test vetoes the colour detector's "black" detections in an empty pocket (`veto_empty_pockets`).
Requirements: the session's empty-table frame, and a camera that is still enough for G (the tripod).

The whole-table detector (`black_on_table`)
-------------------------------------------
On the match (session 2026-11-27_redyellow_tripod, daylight) the black ball is dark GREY (L* 37-51, nearly
neutral) and the colour detector never finds it anywhere: half of its pixels are nearer to the cloth's dark-blue
shadow shades than to the black samples. The same background subtraction finds it on the whole table, in seven
steps:
  1. Region: the possible ball centres (detection.search_region / centre_region), computed once per session.
  2. Change map at quarter resolution: the empty table is warped into the frame with ONE cv2.warpPerspective of
     the raw reference by G (warp_matrix), instead of EmptyTable.warped's per-pixel undistort -> G^-1 -> distort:
     the lens distortion (k1 = 0.014) changes the mapping only by the difference of distortion between points
     10-17 px apart, measured 0.02-0.04 px mean, <= 0.25 px max over the search box; and ~20x faster.
     change = || Lab(frame) - Lab(empty warped) ||, Lab from cv2 on float images (true L*a*b* scale).
  3. Black-like pixels = changed (> 12) AND dark (L* <= 60) AND not blue (b* >= -10) AND nearly neutral
     (chroma <= 15). A ball shadow is dark but keeps the cloth's blue (b* median -15.5); red / yellow balls are
     coloured, the cue ball bright, an empty pocket unchanged. Dark clothing and hair pass (they are as black as
     the ball): steps 4-5 refuse them.
  4. Matched filter: with M the black-like mask, at every pixel
         disc(p) = (M * D_r)(p) / |D_r|,   ring(p) = (M * A_r)(p) / |A_r|,
     the fractions of the disc D_r of the expected radius r (f R / Z, 4.5-6 px at quarter resolution, quantised
     into 6 levels, each level filtered only on its own image rows) and of the ring A_r (r < rho <= 1.5 r) that
     are black-like. A ball gives a full disc and an empty ring, even when another ball touches it (a red or
     yellow ball is not black-like); a sleeve fills both. Candidates: local maxima of disc - 2 ring with
     disc >= 0.30 and ring <= 0.35, best first (up to 10: sleeves and hand shadows can outscore the ball).
  5. Centre at full resolution: RANSAC circle (hybrid.fit_circle_ransac, from scratch) through the Canny edges
     of the Lab window (no colour labels) that lie within 0.35 r of the border of the hole-filled black-like
     region: the visible arc of a ball half hidden behind a nearer ball still lies on its own circle, while
     the region's centroid would be biased; edges of the neighbour, of the glints and of the shadow are
     outliers. Sequential RANSAC gives up to 3 circles; the one of least 0.5 dist/r + 2 |r/r_e - 1| +
     2 (1 - arc) is kept (the peak of step 4 is coarse: a shadow squeezed between the ball and a neighbour
     pulls it by up to ~0.5 r). Every candidate (up to 10) is refined; one without an outline circle is refused
     (allow_peak = False; the matched-filter peak alone was never needed by the real ball and was the source of
     false or 10-25 mm-off detections).
  6. Tests on the circle (BlackParams, measured on two sessions): its core (0.75 r) has median L* in [25, 58],
     chroma <= 16, a specular highlight (p95 - median of L* in [14, 55]), and is not the cloth darkened
     (sb = median of b* - b*_ref L* / L*_ref >= 0: a shadow keeps the cloth's blue in proportion to its
     darkness, the neutral ball does not); and at most 4 % of the shell 1.1-1.4 r is skin or wood (the shadow
     under a player's bridge hand is round, dark, neutral and has the fingers' glints, but is ringed by skin).
  7. Score 0.6 + 0.2 min(1, inliers / 2 pi r) + 0.2 disc in [0.6, 1]; the best-scored accepted candidate is
     returned (max_detections > 1: several, >= 2 r apart, for a fusion that picks by temporal consistency).
Measured: every 300th frame of 17400-88200 of the match: 233 of 237 found, all on the black ball (4 misses: the
ball hidden or at the break); every frame of six stretches of that match and of session
2026-11-10_redyellow_tripod clip `_3` (1890 frames): 0 false top detections; ~57 ms per frame on one thread.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from skimage import color

from pool import geometry as g
from pool.stabilise import pixel_to_table_moved
from pool.types import Detection

DARK_L = 35.0            # L* below which a pixel counts as "very dark" (black ball, pocket opening)


def pocket_centres(L: float, W: float) -> dict:
    """The 6 pockets, table coordinates (m): the corners where the cushion-nose lines meet, and the middles of
    the long cushions."""
    return {"C0": (0.0, 0.0), "C1": (L, 0.0), "C2": (L, W), "C3": (0.0, W), "S0": (L / 2, 0.0), "S1": (L / 2, W)}


@dataclass
class EmptyTable:
    """The session's empty-table frame (raw, upright) and the pose fitted on it."""
    image: np.ndarray
    cam: g.CameraModel
    pose: g.TablePose

    def warped(self, G: np.ndarray | None, box) -> np.ndarray:
        """The empty table as the current camera sees it, over box = (x0, y0, x1, y1) of the current frame:
        current raw pixel -> undistort -> G^-1 -> distort -> sample the reference (bilinear)."""
        x0, y0, x1, y1 = box
        uu, vv = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
        p = np.column_stack([uu.ravel(), vv.ravel()]).astype(float)
        if G is not None:
            p = g.distort_px(g.apply_homography(np.linalg.inv(G), g.undistort_px(p, self.cam)), self.cam)
        mx = p[:, 0].reshape(uu.shape).astype(np.float32)
        my = p[:, 1].reshape(uu.shape).astype(np.float32)
        return cv2.remap(self.image, mx, my, cv2.INTER_LINEAR)


def change_map(img: np.ndarray, empty: EmptyTable, G, box) -> tuple[np.ndarray, np.ndarray]:
    """(change, L*) over box: Lab distance between the frame and the warped empty table, and the frame's
    lightness."""
    x0, y0, x1, y1 = box
    cur = color.rgb2lab(img[y0:y1, x0:x1, ::-1])
    ref = color.rgb2lab(empty.warped(G, box)[..., ::-1])
    return np.linalg.norm(cur - ref, axis=2), cur[..., 0]


def disc_fraction(mask: np.ndarray, r: float) -> np.ndarray:
    """At every pixel, the fraction of the disc of radius r centred there that is in `mask` (a matched filter
    with a flat disc kernel; zero padding outside the window)."""
    k = max(int(round(r)), 1)
    disc = np.zeros((2 * k + 1, 2 * k + 1), np.float32)
    cv2.circle(disc, (k, k), k, 1.0, -1)
    return cv2.filter2D(mask.astype(np.float32), -1, disc / disc.sum(), borderType=cv2.BORDER_CONSTANT)


def _window(empty: EmptyTable, G, centre_xy, search_radius: float, R: float, shape) -> tuple:
    """Pixel box around the possible ball centres near a pocket, and the expected ball radius there (px)."""
    ang = np.linspace(0, 2 * np.pi, 24)
    ring = np.asarray(centre_xy) + search_radius * np.column_stack([np.cos(ang), np.sin(ang)])
    H = g.homography_at_height(empty.cam, empty.pose, R)
    M = H if G is None else G @ H
    uv = g.distort_px(g.apply_homography(M, np.vstack([ring, centre_xy])), empty.cam)
    r = float(g.ball_radius_px(uv[-1:], empty.cam, empty.pose, R)[0])
    x0, y0 = np.floor(uv.min(axis=0) - 2 * r).astype(int)
    x1, y1 = np.ceil(uv.max(axis=0) + 2 * r).astype(int)
    return (max(x0, 0), max(y0, 0), min(x1, shape[1]), min(y1, shape[0])), r


def black_at_pockets(img: np.ndarray, empty: EmptyTable, G, R: float, frame: int = 0, t: float = float("nan"),
                     search_radius: float = 0.12, change_thr: float = 12.0, min_changed: float = 0.5,
                     min_dark: float = 0.4) -> tuple[list[Detection], list[dict]]:
    """The black ball at each pocket, if there is one. Returns (detections, one diagnostic row per pocket).
    Detection.score = fraction of the disc that changed."""
    L, W = empty.pose.length, empty.pose.width
    dets, rows = [], []
    for name, centre in pocket_centres(L, W).items():
        box, r = _window(empty, G, centre, search_radius, R, img.shape)
        if box[2] - box[0] < 2 * r or box[3] - box[1] < 2 * r:              # pocket outside the frame
            rows.append(dict(pocket=name, u=np.nan, v=np.nan, r_px=r, changed=np.nan, dark=np.nan, accepted=False))
            continue
        change, light = change_map(img, empty, G, box)
        changed = disc_fraction(change > change_thr, r)
        dark = disc_fraction(light < DARK_L, r)
        # possible centres: inside the playing area, near the pocket
        vv, uu = np.indices(changed.shape)
        uv = np.column_stack([uu.ravel() + box[0], vv.ravel() + box[1]]).astype(float)
        xy = pixel_to_table_moved(uv, empty.cam, empty.pose, R, G)
        ok = ((xy[:, 0] >= 0) & (xy[:, 0] <= L) & (xy[:, 1] >= 0) & (xy[:, 1] <= W)
              & (np.hypot(*(xy - centre).T) <= search_radius)).reshape(changed.shape)
        score = np.where(ok, changed, -1.0)
        v, u = np.unravel_index(np.argmax(score), score.shape)
        row = dict(pocket=name, u=float(u + box[0]), v=float(v + box[1]), r_px=r, changed=float(changed[v, u]),
                   dark=float(dark[v, u]))
        row["accepted"] = row["changed"] >= min_changed and row["dark"] >= min_dark
        rows.append(row)
        if row["accepted"]:
            dets.append(Detection(frame=frame, t=t, cls="black", u=row["u"], v=row["v"], r_px=r, score=row["changed"]))
    return dets, rows


def veto_empty_pockets(dets: list[Detection], img: np.ndarray, empty: EmptyTable, G, R: float,
                       change_thr: float = 12.0, min_changed: float = 0.3) -> list[Detection]:
    """Drop the colour detector's "black" detections where nothing changed with respect to the empty table
    (fewer than `min_changed` of the ball's disc): a dark empty pocket, not a ball."""
    kept = []
    for d in dets:
        if d.cls != "black":
            kept.append(d)
            continue
        r = d.r_px
        box = (int(d.u - 2 * r), int(d.v - 2 * r), int(d.u + 2 * r) + 1, int(d.v + 2 * r) + 1)
        box = (max(box[0], 0), max(box[1], 0), min(box[2], img.shape[1]), min(box[3], img.shape[0]))
        change, _ = change_map(img, empty, G, box)
        frac = disc_fraction(change > change_thr, r)[int(d.v) - box[1], int(d.u) - box[0]]
        if frac >= min_changed:
            kept.append(d)
    return kept


def merge_black(colour_dets: list[Detection], pocket_dets: list[Detection], min_gap_px: float = 1.0) -> list[Detection]:
    """Add the pocket detections of the black ball that the colour detector did not already find (no "black"
    within min_gap_px ball radii)."""
    out = list(colour_dets)
    for p in pocket_dets:
        if not any(d.cls == "black" and np.hypot(d.u - p.u, d.v - p.v) < min_gap_px * 2 * p.r_px for d in colour_dets):
            out.append(p)
    return out


# ------------------------------------------------------------------------------------------------
# The black ball anywhere on the table (see "The whole-table detector" above)
# ------------------------------------------------------------------------------------------------

def warp_matrix(G: np.ndarray | None, box, scale: float = 1.0) -> np.ndarray:
    """3 x 3 matrix M for cv2.warpPerspective(..., flags=WARP_INVERSE_MAP) that resamples a RAW reference image
    (at `scale` of the full resolution) into the crop box = (x0, y0, x1, y1) of the current raw frame, at the
    same scale: output pixel q -> reference pixel M q.

    Model: raw_ref ~ G^-1 raw_cur, i.e. G applied to raw instead of undistorted pixels. This drops the lens
    distortion, which only matters through the DIFFERENCE of distortion between two points a few px apart
    (the camera moves by 10-17 px on the match, session 2026-11-27_redyellow_tripod). Measured over the search box
    on 6 frames of that
    match: 0.02-0.04 px mean, 0.09-0.25 px max difference from the exact mapping. Pixel centres: full-res pixel p
    and scaled pixel h are related by p = (h + 1/2) / s - 1/2,
    i.e. p = A h with A = [[1/s, 0, c], [0, 1/s, c], [0, 0, 1]], c = (1/s - 1) / 2; the crop's output pixel q
    is the scaled pixel h = q + s (x0, y0). So M = A^-1 G^-1 A T, T = translation by s (x0, y0)."""
    s = float(scale)
    c = (1 / s - 1) / 2
    A = np.array([[1 / s, 0, c], [0, 1 / s, c], [0, 0, 1.0]])
    T = np.array([[1, 0, box[0] * s], [0, 1, box[1] * s], [0, 0, 1.0]])
    Gi = np.eye(3) if G is None else np.linalg.inv(G)
    return np.linalg.inv(A) @ Gi @ A @ T


def lab32(img_bgr: np.ndarray) -> np.ndarray:
    """True-scale CIE L*a*b* (L* in [0, 100]) of a BGR uint8 image, float32 (cv2: ~10x faster than skimage)."""
    return cv2.cvtColor(img_bgr.astype(np.float32) * np.float32(1 / 255), cv2.COLOR_BGR2Lab)


_SCALED_REF: dict = {}
_SESSION: dict = {}


def _scaled_reference(empty: EmptyTable, scale: float) -> np.ndarray:
    """The empty-table image at `scale` (cv2.INTER_AREA), computed once per EmptyTable image."""
    key = (id(empty.image), scale)
    hit = _SCALED_REF.get(key)
    if hit is None or hit[0] is not empty.image:       # the entry keeps the image alive: its id cannot be reused
        if len(_SCALED_REF) > 4:
            _SCALED_REF.clear()
        hit = _SCALED_REF[key] = (empty.image, empty.image if scale == 1 else
                                  cv2.resize(empty.image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA))
    return hit[1]


def warped_fast(empty: EmptyTable, G, box, scale: float = 1.0) -> np.ndarray:
    """The empty table as the current camera sees it over box, at `scale` (see warp_matrix): one
    cv2.warpPerspective (bilinear) of the raw reference. EmptyTable.warped does the exact per-pixel
    undistort -> G^-1 -> distort mapping and is much slower."""
    x0, y0, x1, y1 = box
    w, h = int(round((x1 - x0) * scale)), int(round((y1 - y0) * scale))
    return cv2.warpPerspective(_scaled_reference(empty, scale), warp_matrix(G, box, scale), (w, h),
                               flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


@dataclass
class BlackParams:
    """Thresholds of black_on_table. Lab = CIE L*a*b* (cv2, L* in [0, 100]); "ref" = the empty table warped into
    the frame at the same pixel. Calibrated on the match (session 2026-11-27_redyellow_tripod); the distributions
    are in the
    comments."""
    scale: float = 0.25            # candidate search at quarter resolution (ball radius 4.5-6 px there): 33 ms per
                                   # frame instead of 107 at 0.5, same detections on 14 test frames
    change_thr: float = 12.0       # changed: Lab distance to the empty table > 12 (as the pocket code)
    # A pixel is "black-like" if changed AND L* <= L_max AND b* >= b_min AND chroma <= chroma_max. Measured on
    # 27k black-ball disc pixels (6 frames, 21 positions), 60k pixels of ball shadows (changed pixels 1.1-2 r from
    # 61 balls), 17k cloth pixels and 109k pixels of dark clothing / hair over the cloth (66000, 72000):
    #   black ball: L* median 45 (5-95 %: 30-78, the glints are bright), b* median +0.7 (5 %: -11), chroma 7
    #   shadows:    L* median 61 (5 %: 45),  b* median -15.5 (95 %: -0.2), chroma 18
    #   cloth:      L* median 78, b* -15.6, unchanged (change < 6 by construction)
    #   clothing:   L* median 31, b* +1.0, chroma 11: as black as the ball (the ring test separates them)
    # With (60, -10, 15): 73 % of the black-ball pixels, 9.6 % of the shadow pixels, 0 % of the cloth, 59 % of the
    # clothing. A relative test (b* - b*_ref, the cloth's blue gone) was tried: black-ball median +11.5 but 5 %
    # at -0.4 (the lower half of the ball reflects the cloth), not better than the absolute b*.
    L_max: float = 60.0            # dark
    b_min: float = -10.0           # not blue
    chroma_max: float = 15.0       # nearly neutral
    radius_levels: int = 6         # expected radius quantised into this many levels over the table
    # Matched filter (values at scale 0.25). Black ball, 230 frames of a dense sample
    # (alone, touching a red / yellow / the cue ball, next to a sleeve): disc 0.35-0.89, ring 0.00-0.19, and an
    # outline circle on every one (arc 0.54-1.00, 70-154 inliers). Empty table / ball potted: disc <= 0.15.
    # Sleeves, hair, an arm over the rack: disc 0.4-0.95 with ring 0.13-0.34 and no outline circle (method
    # 'peak'). Hence two acceptance levels:
    disc_min: float = 0.30         # accept: black-like fraction of the disc of the expected radius >= 0.30 ...
    ring_max: float = 0.35         # ... ring r..1.5 r <= 0.35 when the outline circle is found (method 'ransac') ...
    ring_peak_max: float = 0.10    # ... and <= 0.10 without it (method 'peak', e.g. motion blur). NOT validated on a real
                                   # ball: no black ball needed it (0 of 380 frames), and the peaks accepted with 0.15
                                   # were all false (hair 0.15, an arm over the rack 0.13), so 0.10 is below them ...
    ring_changed_max: float = 0.8  # ... and its CHANGED fraction <= 0.8 (black ball alone 0.21-0.58; touching another
                                   # ball 0.86-0.93 but then the outline is found; hair / sleeves over the cloth 1.0)
    r_lo: float = 0.90             # RANSAC radius range at full resolution, x the expected radius. 0.85-1.15 let in
    r_hi: float = 1.10             # circles mis-centred by 3-11 px: on the ball half hidden in the pocket jaws (clip
                                   # 3, r/r_e 0.85-0.88) and on the ball plus its shadow (65950-66100, 1.13-1.15);
                                   # centred ones: 0.99-1.09 on 99 % of the dense sample (max 1.12), 0.97-1.07 at rest
    tol_px: float = 1.5            # RANSAC inlier distance (px)
    band_radii: float = 0.35       # outline points: edges within 0.35 r of the black-like region's border
    max_shift_radii: float = 0.75  # the outline circle's centre within 0.75 r of the matched-filter peak
    min_inliers: int = 20          # fewer outline inliers (motion blur) -> centre from the matched-filter peak
    min_arc: float = 0.35          # same, for the arc support of the outline circle
    # The core (0.75 r) of the outline circle. Measured on both sessions (every frame of 65950-66100 and
    # 23950-24100 of the match and of 420-1020, 6790-7330 of 2026-11-10_redyellow_tripod clip `_3`, all candidates):
    #                     median L*   chroma   glint (L* p95 - median)   sb (see below)
    #   black ball, match   37-51     <= 14.4        15-41                  3.3-16
    #   black ball, clip 3  28-34     <= 14.8        15-47 (5 %: 24)        1.0-14 (5 %: 5.4)
    #   sleeves (match)     25-33       7-17          2-14                  8-20
    #   hand / ball shadows 41-57       2-15          7-42                  -6-20 (median 0.5)
    #   rack corner (12000) 24
    # sb = median of b* - b*_ref L* / L*_ref: what is left of b* once the cloth's own (blue, negative) b*, scaled
    # by the darkening, is removed. A shadow is the cloth darkened (sb ~ 0); the black ball is neutral (sb ~ +10).
    core_L_min: float = 25.0       # 25 <= median L* <= 58 ...
    core_L_max: float = 58.0
    core_chroma_max: float = 16.0  # ... chroma of the median <= 16 (12 refused the ball touching a red one: 13-14) ...
    core_glint_min: float = 14.0   # ... a specular highlight: 14 <= p95 - median of L* <= 55 (margin ~1 over the sleeves
    core_glint_max: float = 55.0   # below: fragile; above, a bright object inside the circle: the rack's apex around
                                   # a yellow ball, 12000: 62; a sleeve with the cue's white ferrule: 60-63) ...
    core_sb_min: float = 0.0       # ... not the cloth darkened: sb >= 0 (4 refused 3-7 % of the real ball, and the hand
                                   # shadows that need refusing go with the next test) ...
    shell_warm_max: float = 0.04   # ... and at most 4 % of skin / wood pixels just outside the circle (1.1-1.4 r: changed,
                                   # L* >= 65, 0 <= a* <= 15, 12 <= b* <= 35). Black ball: <= 0.03 (0.057 on 1 of
                                   # 230 dense frames, the rack); the shadow under the bridge hand at 65950-66100:
                                   # 0.057-0.20 (5-95 %). The ball's own shadow is blue and its neighbours are
                                   # saturated (red a* > 25, yellow b* > 50, cue L* 99 neutral): none of them is warm
    allow_peak: bool = False       # accept a candidate WITHOUT an outline circle (matched-filter peak only)? Off: no
                                   # real black ball needed it, and every peak-only acceptance seen was false or
                                   # 10-25 mm off; a missed frame is better
    max_detections: int = 1        # > 1: return up to this many accepted candidates (>= 2 r apart), best score first
    ball_sb_min: float = 4.0       # per-pixel sb of a "ball pixel" (_black_outline, _on_ball)
    w_dist: float = 0.25           # circle choice: weight of the distance to the matched-filter peak ...
    w_on: float = 1.0              # ... and of the share of the inner disc that is not ball pixels (see _black_outline)
    prescreen: bool = True         # drop candidates before fitting their outline (_prescreen, at the search scale):
    pre_L_range: tuple = (20.0, 65.0)  # every circle accepted without it (1909, all stretches + dense sample) had
    pre_sb_min: float = -4.0       # pre_L 28.5-57.7, pre_sb >= -3.0, pre_warm <= 0.041; these limits keep all of
    pre_warm_max: float = 0.15     # them and drop 46 % of the refused candidates (the costly part: their outlines)
    max_candidates: int = 10       # matched-filter peaks tried, best first (sleeves and hair can outscore the ball:
                                   # with 5, the ball at 65950-66100 was often not among them)


def _ring_at(mask: np.ndarray, j: int, i: int, r: float, outer: float = 1.5) -> float:
    """ring_fraction of `mask` at the single pixel (j, i) (row, column)."""
    k = int(np.ceil(outer * r))
    y0, x0 = max(0, j - k), max(0, i - k)
    sub = mask[y0:j + k + 1, x0:i + k + 1]
    yy, xx = np.indices(sub.shape)
    rho2 = (yy + y0 - j) ** 2 + (xx + x0 - i) ** 2
    sel = (rho2 > round(r) ** 2) & (rho2 <= round(outer * r) ** 2)
    return float(sub[sel].mean()) if sel.any() else 0.0


def black_like(cur: np.ndarray, ref: np.ndarray, p: BlackParams) -> np.ndarray:
    """Black-ball pixels: changed w.r.t. the empty table AND dark AND not blue AND nearly neutral.
    cur, ref: Lab images of the frame and of the warped empty table (same shape)."""
    d = cur - ref
    change = np.sqrt((d * d).sum(axis=2))
    a, b = cur[..., 1], cur[..., 2]
    return ((change > p.change_thr) & (cur[..., 0] <= p.L_max) & (b >= p.b_min)
            & (a * a + b * b <= p.chroma_max ** 2))


def ring_fraction(mask: np.ndarray, r: float, outer: float = 1.5) -> np.ndarray:
    """At every pixel, the fraction of the ring r < rho <= outer r centred there that is in `mask` (flat ring
    kernel, as disc_fraction)."""
    k = max(int(np.ceil(outer * r)), 1)
    ring = np.zeros((2 * k + 1, 2 * k + 1), np.float32)
    cv2.circle(ring, (k, k), int(round(outer * r)), 1.0, -1)
    cv2.circle(ring, (k, k), int(round(r)), 0.0, -1)
    return cv2.filter2D(mask.astype(np.float32), -1, ring / ring.sum(), borderType=cv2.BORDER_CONSTANT)


def _session_maps(cam, pose, R_obj: float, shape, p: BlackParams) -> dict:
    """Per-session constants, computed once: the search region (detection.search_region), and at the search
    scale the mask of possible ball centres and the expected-radius level of every pixel."""
    from pool import detection as det
    key = (id(cam), id(pose), float(R_obj), tuple(shape[:2]), p.scale, p.radius_levels)
    hit = _SESSION.get(key)
    if hit is not None and hit["cam"] is cam and hit["pose"] is pose:
        return hit
    region = det.search_region(cam, pose, R_obj, shape)
    x0, y0, x1, y1 = region.box
    s = p.scale
    w, h = int(round((x1 - x0) * s)), int(round((y1 - y0) * s))
    inside = cv2.resize(region.inside.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    # expected radius f R / Z on a coarse grid, interpolated (it varies smoothly over the table)
    gx, gy = np.meshgrid(np.linspace(x0, x1, 25), np.linspace(y0, y1, 13))
    rg = det.expected_radius(np.column_stack([gx.ravel(), gy.ravel()]), cam, pose, R_obj).reshape(gx.shape)
    rmap = cv2.resize(rg.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) * s
    levels = np.linspace(float(rmap[inside].min()), float(rmap[inside].max()), p.radius_levels)
    level = np.abs(rmap[..., None] - levels).argmin(axis=2)
    # the radius varies mostly with the image row (the depth): each level is filtered only on its rows, with a
    # margin of the ring's reach (1.5 r) so that the values on those rows are exact
    rows = []
    for k, r in enumerate(levels):
        ys = np.nonzero(((level == k) & inside).any(axis=1))[0]
        reach = int(np.ceil(1.5 * r)) + 1
        rows.append((max(0, ys.min() - reach), min(h, ys.max() + 1 + reach)) if len(ys) else (0, 0))
    if len(_SESSION) > 4:
        _SESSION.clear()
    _SESSION[key] = dict(inside=inside, levels=levels, level=level, rows=rows, poly=region.poly, box=region.box,
                         cam=cam, pose=pose)          # holding cam and pose keeps their ids from being reused
    return _SESSION[key]


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill the holes of a binary mask (the glints on the black ball): flood the background from the border."""
    m = np.pad(mask.astype(np.uint8), 1)
    ff = m.copy()
    cv2.floodFill(ff, np.zeros((m.shape[0] + 2, m.shape[1] + 2), np.uint8), (0, 0), 1)
    return ((m > 0) | (ff == 0))[1:-1, 1:-1]


def _black_outline(img_bgr, empty: EmptyTable, G, u: float, v: float, r_e: float, p: BlackParams) -> dict:
    """Step 5 of black_on_table: the ball's outline circle near the candidate (u, v) (raw px, expected radius
    r_e), at full resolution, and the colour statistics of its core. Returns dict(u, v, r, method 'ransac' |
    'peak', n_inliers, arc, core_*)."""
    from pool.hybrid import BoxParams, choose_circle, extract_circles, lab_edges
    half = int(np.ceil(2 * r_e))
    H, W = img_bgr.shape[:2]
    bx = (max(0, int(u) - half), max(0, int(v) - half), min(W, int(u) + half + 1), min(H, int(v) + half + 1))
    cur_w = lab32(img_bgr[bx[1]:bx[3], bx[0]:bx[2]])
    ref_w = lab32(warped_fast(empty, G, bx, 1.0))
    m0 = black_like(cur_w, ref_w, p)
    m = cv2.morphologyEx(m0.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, comp_id = cv2.connectedComponents(m)
    cu, cv_ = u - bx[0], v - bx[1]
    yy, xx = np.indices(m.shape)
    near = (xx - cu) ** 2 + (yy - cv_) ** 2 <= (0.6 * r_e) ** 2           # the component(s) at the candidate
    ids = np.unique(comp_id[near & (m > 0)])
    filled = _fill_holes(np.isin(comp_id, ids[ids > 0])).astype(np.uint8)
    # outline points: Canny edges of the Lab window (hybrid.lab_edges, no colour labels) within band_radii r of
    # the border of the filled black-like region. The upper rim of the ball reflects the room (L* 60-78) and is
    # missing from the mask, but its edge against the cloth is sharp; glint edges deep inside the ball and the
    # far edges of a neighbouring ball or of the shadow are left out, or are RANSAC outliers.
    dist_in = cv2.distanceTransform(filled, cv2.DIST_L2, 3)
    dist_out = cv2.distanceTransform(1 - filled, cv2.DIST_L2, 3)
    band = np.maximum(dist_in, dist_out) <= p.band_radii * r_e
    ys, xs = np.nonzero(lab_edges(cur_w, BoxParams()) & band)
    circles = extract_circles(np.column_stack([xs, ys]).astype(float), p.r_lo * r_e, p.r_hi * r_e, p.tol_px,
                              200, 3, np.random.default_rng(0))
    good = [c for c in circles if c["n_inliers"] >= p.min_inliers and c["arc"] >= p.min_arc]
    # the matched-filter peak is coarse: a shadow squeezed between the ball and a touching neighbour is dark and
    # not blue enough, and pulls the peak by up to ~0.5 r (frames 30300-34500): distance weighs half, arc twice
    # "ball" pixels: changed and not the cloth darkened (per-pixel sb, see core_sb below, >= 4): the ball's body,
    # its glints and reflections, but not its shadow on the cloth nor the room's shadow
    dw0 = cur_w - ref_w
    sb_px = cur_w[..., 2] - ref_w[..., 2] * cur_w[..., 0] / np.maximum(ref_w[..., 0], 1.0)
    ballish = ((dw0 * dw0).sum(axis=2) > p.change_thr ** 2) & (sb_px >= p.ball_sb_min)
    for c in good:                                    # does the circle sit on the ball? (see _on_ball)
        c.update(_on_ball(cur_w[..., 0], ballish, c["u"], c["v"], c["r"]))
    # choose the circle: the matched-filter peak is coarse (a shadow squeezed between the ball and a neighbour, or
    # the ball's own shadow when it is dark and neutral, pulls it by up to ~0.75 r: frames 30300-34500, 66043), so
    # the distance to the peak weighs little; the arc support weighs twice; and a circle that sits half on the
    # ball and half on its shadow is penalised by the share of its inner disc that is not ball pixels:
    #     cost = w_dist d/r + 2 |r/r_e - 1| + 2 (1 - arc) + w_on (1 - inner_black)
    fit = None
    if good:
        choose_circle(good, (cu, cv_), r_e, w_dist=p.w_dist, w_arc=2.0)          # sets dist_centre and cost
        for c in good:
            c["cost"] += p.w_on * (1 - c["inner_black"])
        fit = min(good, key=lambda c: c["cost"])
    if fit is not None and fit["dist_centre"] <= p.max_shift_radii * r_e:
        out = dict(u=fit["u"] + bx[0], v=fit["v"] + bx[1], r=fit["r"], method="ransac",
                   n_inliers=fit["n_inliers"], arc=fit["arc"], inner_black=fit["inner_black"],
                   centroid_off=fit["centroid_off"], polarity=fit["polarity"], n_good=len(good))
    else:
        best = max(circles, key=lambda c: c["arc"]) if circles else None
        out = dict(u=u, v=v, r=r_e, method="peak", n_inliers=0 if best is None else best["n_inliers"],
                   arc=np.nan if best is None else best["arc"], inner_black=np.nan, centroid_off=np.nan,
                   polarity=np.nan, n_good=len(good))
    # colour of the core (within 0.75 r): median L*, a*, b*, the chroma of the median, the glint contrast
    # (95th percentile of L* minus the median) and the median change of each channel w.r.t. the empty table
    rho2 = (xx - (out["u"] - bx[0])) ** 2 + (yy - (out["v"] - bx[1])) ** 2
    core = rho2 <= (0.75 * out["r"]) ** 2
    # black-like fraction just outside the circle (1.1 r .. 1.4 r), at full resolution
    shell = (rho2 >= (1.1 * out["r"]) ** 2) & (rho2 <= (1.4 * out["r"]) ** 2)
    out["shell"] = float(m0[shell].mean()) if shell.any() else np.nan
    dw = cur_w - ref_w
    L_, a_, b_ = cur_w[..., 0], cur_w[..., 1], cur_w[..., 2]
    warm = (((dw * dw).sum(axis=2) > p.change_thr ** 2) & (L_ >= 65) & (a_ >= 0) & (a_ <= 15)
            & (b_ >= 12) & (b_ <= 35))
    out["shell_warm"] = float(warm[shell].mean()) if shell.any() else np.nan
    if core.any():
        px, rf = cur_w[core], ref_w[core]
        med = np.median(px, axis=0)
        dmed = np.median(px - rf, axis=0)
        out.update(core_L=float(med[0]), core_a=float(med[1]), core_b=float(med[2]),
                   core_chroma=float(np.hypot(med[1], med[2])),
                   core_glint=float(np.percentile(px[:, 0], 95) - med[0]),
                   core_dL=float(dmed[0]), core_da=float(dmed[1]), core_db=float(dmed[2]),
                   core_sb=float(np.median(px[:, 2] - rf[:, 2] * px[:, 0] / np.maximum(rf[:, 0], 1.0))))
    else:
        out.update({k: np.nan for k in ("core_L", "core_a", "core_b", "core_chroma", "core_glint", "core_dL",
                                        "core_da", "core_db", "core_sb")})
    return out


def _on_ball(L: np.ndarray, filled: np.ndarray, u: float, v: float, r: float) -> dict:
    """Does a circle (u, v, r) (window pixels) sit on the ball? Three measurements, `filled` = the ball-pixel mask:
      inner_black  = fraction of the inner disc (0.85 r) that is ball pixels;
      centroid_off = distance between the circle centre and the centroid of the ball pixels inside the circle, / r;
      polarity     = fraction of 48 directions where the outline is a dark-inside / light-outside step
                     (L* at 0.8 r lower than L* at 1.25 r by >= 8)."""
    yy, xx = np.indices(filled.shape)
    rho2 = (xx - u) ** 2 + (yy - v) ** 2
    inner = rho2 <= (0.85 * r) ** 2
    fb = filled.astype(bool) & (rho2 <= r * r)
    out = dict(inner_black=float(filled[inner].mean()) if inner.any() else 0.0)
    out["centroid_off"] = (float(np.hypot(xx[fb].mean() - u, yy[fb].mean() - v) / r) if fb.sum() > 10 else 1.0)
    ang = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    h, w = L.shape

    def sample(k):
        x = np.clip(np.round(u + k * r * np.cos(ang)).astype(int), 0, w - 1)
        y = np.clip(np.round(v + k * r * np.sin(ang)).astype(int), 0, h - 1)
        return L[y, x]
    out["polarity"] = float(np.mean(sample(1.25) - sample(0.8) >= 8))
    return out


def _prescreen(cur: np.ndarray, ref: np.ndarray, j: int, i: int, r: float) -> dict:
    """Cheap tests of a candidate at the search scale (cur, ref: Lab of the frame and of the warped empty table;
    (j, i) the candidate pixel, r the expected radius there): median L* and sb (see BlackParams) of the disc of
    0.75 r, and the warm (skin / wood) fraction of the shell 1.1-1.6 r. Loose versions of the full-resolution
    tests, so that hopeless candidates (sleeves, hair, hand shadows) are dropped before their outline is fitted."""
    k = int(np.ceil(1.6 * r)) + 1
    y0, x0 = max(0, j - k), max(0, i - k)
    c, f = cur[y0:j + k + 1, x0:i + k + 1], ref[y0:j + k + 1, x0:i + k + 1]
    yy, xx = np.indices(c.shape[:2])
    rho2 = (yy + y0 - j) ** 2 + (xx + x0 - i) ** 2
    core = rho2 <= (0.75 * r) ** 2
    shell = (rho2 >= (1.1 * r) ** 2) & (rho2 <= (1.6 * r) ** 2)
    if not core.any():
        return dict(pre_L=np.nan, pre_sb=np.nan, pre_warm=np.nan)
    L, a, b = c[..., 0], c[..., 1], c[..., 2]
    sb = b - f[..., 2] * L / np.maximum(f[..., 0], 1.0)
    d = c - f
    warm = ((d * d).sum(axis=2) > 144) & (L >= 65) & (a >= 0) & (a <= 15) & (b >= 12) & (b <= 35)
    return dict(pre_L=float(np.median(L[core])), pre_sb=float(np.median(sb[core])),
                pre_warm=float(warm[shell].mean()) if shell.any() else 0.0)


def _accept(o: dict, c: dict, p: BlackParams, poly) -> str:
    """Why the candidate (outline o, matched-filter values c) is refused, or '' if accepted."""
    from pool import detection as det
    if o["method"] == "peak":
        if not p.allow_peak:
            return "no outline circle"
        if c["ring"] > p.ring_peak_max or c["ring_changed"] > p.ring_changed_max:
            return "no outline and ring too full"
    if not (p.core_L_min <= o["core_L"] <= p.core_L_max and o["core_chroma"] <= p.core_chroma_max):
        return "core not black"
    if not p.core_glint_min <= o["core_glint"] <= p.core_glint_max:
        return "no glint"
    if not o["core_sb"] >= p.core_sb_min:
        return "shadow (cloth colour)"
    if not o["shell_warm"] <= p.shell_warm_max:
        return "hand or cue around"
    if not det.in_region((o["u"], o["v"]), poly):
        return "centre outside the table"
    return ""


def black_on_table(img_bgr, empty: EmptyTable, G, R_obj: float, frame: int = 0, t: float = float("nan"),
                   params: "BlackParams | None" = None) -> "tuple[list[Detection], dict]":
    """0 or 1 Detection (cls='black', centre in raw pixels, r_px, score in [0, 1]) and a dict of diagnostics.
    With params.max_detections = k > 1: up to k accepted candidates at distinct places (centres >= 2 r apart),
    best score first (for a fusion that picks by temporal consistency).
    Diagnostics: those of the top detection (or of the last refused candidate): disc, ring, n_inliers, arc,
    method 'ransac' | 'peak', core_*, accepted, reason, n_candidates, seconds and its parts t_search / t_filter /
    t_refine; and 'candidates', one dict per candidate tried. See the module docstring, "The whole-table
    detector". empty: the session's empty table; G: stabilise.Registrar's homography of this frame (None = the
    camera did not move)."""
    import time
    from pool import detection as det
    t0 = time.perf_counter()
    p = params or BlackParams()
    cam, pose = empty.cam, empty.pose
    S = _session_maps(cam, pose, R_obj, img_bgr.shape, p)
    x0, y0, x1, y1 = S["box"]
    s = p.scale
    diag = dict(accepted=False, method="", disc=np.nan, ring=np.nan, n_inliers=0, arc=np.nan, reason="",
                n_candidates=0, candidates=[])
    # 1-3. change map and black-like mask at the search scale
    cur = lab32(cv2.resize(img_bgr[y0:y1, x0:x1], S["inside"].shape[::-1], interpolation=cv2.INTER_AREA))
    ref = lab32(warped_fast(empty, G, S["box"], s))
    mask = black_like(cur, ref, p)
    d = cur - ref
    changed = (d * d).sum(axis=2) > p.change_thr ** 2
    t1 = time.perf_counter()
    # 4. matched filter: disc and ring fractions at each radius level, each pixel at its own level
    disc = np.zeros(mask.shape, np.float32)
    ring = np.ones(mask.shape, np.float32)
    if mask.any():
        for k, r in enumerate(S["levels"]):
            a, b = S["rows"][k]                       # the rows holding this level, +- the kernel's reach
            if a >= b:
                continue
            sel = S["level"][a:b] == k
            m = mask[a:b]
            disc[a:b][sel] = disc_fraction(m, r)[sel]
            ring[a:b][sel] = ring_fraction(m, r)[sel]
    score = np.where(S["inside"], disc - 2 * ring, -1.0).astype(np.float32)
    # candidates: local maxima of disc - 2 ring (3 x 3), at least one radius apart, best first. A sleeve or a hand's
    # shadow can outscore the ball, so up to max_candidates are tried and the best ACCEPTED one wins.
    peak = (score >= cv2.dilate(score, np.ones((3, 3), np.uint8))) & (disc >= p.disc_min) & (ring <= p.ring_max)
    js, is_ = np.nonzero(peak)
    order = np.argsort(-score[js, is_], kind="stable")
    cands = []
    for j, i in zip(js[order], is_[order]):
        rr = S["levels"][S["level"][j, i]]
        if all((j - a) ** 2 + (i - b) ** 2 > rr * rr for a, b in cands):
            cands.append((j, i))
        if len(cands) >= p.max_candidates:
            break
    t2 = time.perf_counter()
    diag.update(t_search=t1 - t0, t_filter=t2 - t1, t_refine=0.0, n_candidates=len(cands))
    if not cands:                                                       # report the best (refused) position
        j, i = np.unravel_index(np.argmax(score), score.shape)
        diag.update(disc=float(disc[j, i]), ring=float(ring[j, i]), u_peak=x0 + (i + 0.5) / s - 0.5,
                    v_peak=y0 + (j + 0.5) / s - 0.5,
                    reason="disc too low" if disc[j, i] < p.disc_min else "ring too full",
                    seconds=time.perf_counter() - t0)
        return [], diag
    # 5. centre at full resolution (_black_outline) and the tests (_accept), for every candidate
    accepted = []
    for j, i in cands:
        u, v = x0 + (i + 0.5) / s - 0.5, y0 + (j + 0.5) / s - 0.5
        r_e = float(det.expected_radius([[u, v]], cam, pose, R_obj)[0])
        if any(np.hypot(u - a["u"], v - a["v"]) < r_e for a in accepted):
            continue                                                    # a second peak on a ball already found
        c = dict(disc=float(disc[j, i]), ring=float(ring[j, i]), u_peak=u, v_peak=v, r_expected=r_e,
                 ring_changed=_ring_at(changed, j, i, S["levels"][S["level"][j, i]]))
        c.update(_prescreen(cur, ref, j, i, S["levels"][S["level"][j, i]]))
        if p.prescreen and not (p.pre_L_range[0] <= c["pre_L"] <= p.pre_L_range[1] and c["pre_sb"] >= p.pre_sb_min
                                and c["pre_warm"] <= p.pre_warm_max):
            c.update(accepted=False, score=np.nan, reason="pre-screen", method="", u=u, v=v, r=r_e)
            diag["candidates"].append(c)
            continue
        o = _black_outline(img_bgr, empty, G, u, v, r_e, p)
        c.update(o)
        c["reason"] = _accept(o, c, p, S["poly"]) or "ok"
        if c["reason"] == "ok":
            # 6. score: with an outline circle 0.6 + 0.2 min(1, inlier density) + 0.2 disc, in [0.6, 1], where the
            # inlier density is n_inliers / (2 pi r) (Canny pixels per pixel of circumference) and disc the matched
            # filter's black-like fraction: this ranked the real ball first on every frame of the six test stretches
            # (the arc support alone did not, at 65950-66100); from the peak only (allow_peak) 0.5 + 0.2 (1 - ring /
            # ring_peak_max), in [0.5, 0.7]
            if o["method"] == "ransac":
                sc = 0.6 + 0.2 * min(1.0, o["n_inliers"] / (2 * np.pi * o["r"])) + 0.2 * min(1.0, c["disc"])
            else:
                sc = 0.5 + 0.2 * (1 - c["ring"] / p.ring_peak_max)
            c.update(accepted=True, score=float(np.clip(sc, 0.5, 1.0)))
            accepted.append(c)
        else:
            c.update(accepted=False, score=np.nan)
        diag["candidates"].append(c)
    keep = []
    for c in sorted(accepted, key=lambda c: -c["score"]):              # distinct places, best score first
        if all(np.hypot(c["u"] - k["u"], c["v"] - k["v"]) >= 2 * c["r"] for k in keep):
            keep.append(c)
        if len(keep) >= p.max_detections:
            break
    top = keep[0] if keep else diag["candidates"][-1]
    diag.update(top, t_refine=time.perf_counter() - t2,
                seconds=time.perf_counter() - t0)
    if not keep:
        diag.pop("u", None)
        diag.pop("v", None)
        diag.pop("r", None)
        diag["accepted"] = False
        return [], diag
    return [Detection(frame=frame, t=t, cls="black", u=float(c["u"]), v=float(c["v"]), r_px=float(c["r"]),
                      score=c["score"]) for c in keep], diag
