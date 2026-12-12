"""Ball detection and identification (red/yellow set): the colour-based ball detector.

  * Geometry comes from pool.geometry (CameraModel + TablePose): the expected radius and the search region
    are computed with the table pose.
  * The output is a list of types.Detection (classes cue / red / yellow / black, raw-frame pixels, score =
    arc support), plus a debug dict of intermediate images for figures.
  * The colour samples live in data/samples/<Class>/ (patches cut from frames of our tape-measured layouts).
The optional step 6 below finds the black ball at a pocket by background subtraction (pool.pockets). Without
the `empty` argument, detect() runs steps 1 to 5 only.

Method (course: colour spaces, week 1; edges, week 2; plus k-means clustering and the Hough transform):
  1. Colour model: for every sample image, k-means (k <= 4) of its Lab pixels gives a few reference shades of
     its class ("train_colours"). Lab is used because Euclidean distances there follow perceived colour;
     L is down-weighted (WEIGHTS) so shading and highlights matter less than hue.
  2. Per pixel, the class of the nearest reference shade (KD-trees). The cloth class is refreshed on every
     image with k-means on its own blue pixels (lighting changes between sessions).
  3. Per class, connected components; around each, circle candidates by Hough voting on the component's
     boundary + Canny edges, for radii 0.8-1.22 x the expected radius. This separates touching balls,
     which share a component but not a circle.
  4. Fallback for a black ball next to a dark pocket, which has no outline against the pocket: it is found
     from its two specular glints (the lamps' highlights) instead.
  5. Candidates sorted by vote x sqrt(fill), greedy non-overlap, size test against the expected radius,
     then a robust least-squares circle fit on the class boundary for the final centre. The fit is done only
     with at least 12 boundary points near the circle, and never for a ball found from its glints (step 4),
     which keeps its Hough centre.
  6. (optional, if the session's empty table is given) Pockets, by background subtraction against the empty
     table (pool.pockets): the colour detector's "black" balls where nothing changed (an empty pocket) are
     dropped, and a black ball merged with a dark pocket, which steps 1-5 cannot separate, is added.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from matplotlib.path import Path as MplPath
from PIL import Image, ImageOps
from scipy import ndimage as ndi
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from skimage import color, feature, measure, transform
from sklearn.cluster import KMeans

from pool import geometry as g
from pool import pockets
from pool.types import Detection

CLASSES = ["Blue", "Red", "Yellow", "Black", "White"]          # index = class id; 0 = cloth
CLASS_NAMES = {1: "red", 2: "yellow", 3: "black", 4: "cue"}   # interface names (types.EASY_CLASSES)
WEIGHTS = np.array([0.7, 1, 1])                                # Lab weights: lightness counts less
SEARCH_PAD_PX = 65             # crop = centre region + this margin
CENTRE_TOLERANCE = 0.01        # m: centre region = [R - tol, L - R + tol] x [R - tol, W - R + tol] at z = R


@dataclass
class ColourModel:
    centres: np.ndarray        # (M, 3) Lab reference shades
    ids: np.ndarray            # (M,) class id of each shade
    manifest: list             # one entry per sample image


# ------------------------------------------------------------------------------------------------
# Geometry helpers
# ------------------------------------------------------------------------------------------------

def ball_radius(ci: int, R_obj: float, R_cue: float) -> float:
    return R_cue if ci == 4 else R_obj


def expected_radius(uv, cam: g.CameraModel, pose: g.TablePose, r_ball: float) -> np.ndarray:
    """Expected image radius (px) of a ball whose centre images at uv: f r / Z, with Z the depth of the ball
    centre along the optical axis. Off-axis a sphere images as an ellipse; f r / Z is its small half-axis
    (geometry.ball_radius_px uses f r / distance, a little smaller off-axis)."""
    xy = g.pixel_to_table(np.atleast_2d(uv), cam, pose, r_ball)
    X = np.column_stack([xy, np.full(len(xy), r_ball)])
    Z = (pose.R @ X.T).T[:, 2] + np.ravel(pose.t)[2]
    return np.sqrt(cam.K[0, 0] * cam.K[1, 1]) * r_ball / Z


def centre_region(cam, pose, R_obj, tol=CENTRE_TOLERANCE, n=50) -> np.ndarray:
    """Raw-pixel polygon where an object-ball centre can be: [R - tol, L - R + tol] x [R - tol, W - R + tol]
    at z = R."""
    L, W, m = pose.length, pose.width, R_obj - tol
    s = np.linspace(0, 1, n)[:, None]
    poly = np.vstack([np.hstack([m + s * (L - 2 * m), np.full_like(s, m)]),
                      np.hstack([np.full_like(s, L - m), m + s * (W - 2 * m)]),
                      np.hstack([L - m - s * (L - 2 * m), np.full_like(s, W - m)]),
                      np.hstack([np.full_like(s, m), W - m - s * (W - 2 * m)])])
    return g.table_to_pixel(poly, cam, pose, R_obj)


def in_region(uv, poly, tolerance=6):
    """Inside the polygon, or within `tolerance` px of its border."""
    if MplPath(poly).contains_point(uv):
        return True
    a = poly
    b = np.roll(poly, -1, axis=0)
    delta = b - a
    t = np.clip(((np.asarray(uv) - a) * delta).sum(1) / np.maximum((delta * delta).sum(1), 1e-12), 0, 1)
    return np.min(np.linalg.norm(np.asarray(uv) - a - t[:, None] * delta, axis=1)) <= tolerance


# ------------------------------------------------------------------------------------------------
# Colour model
# ------------------------------------------------------------------------------------------------

def train_colours(root: str | Path) -> ColourModel:
    """Per-sample-image reference shades: k-means (k <= 4) of each image's Lab pixels, the median of each
    cluster becomes a shade of that image's class. Transparent pixels (or a <name>.mask.png) are ignored."""
    centres, ids, manifest = [], [], []
    rng = np.random.default_rng(42)
    for ci, name in enumerate(CLASSES):
        paths = sorted(p for p in (Path(root) / name).glob("*")
                       if p.suffix.lower() in [".png", ".jpg", ".jpeg", ".tif"] and ".mask." not in p.name)
        if not paths:
            raise FileNotFoundError(f"No samples for {name} in {root}")
        for p in paths:
            a = np.array(ImageOps.exif_transpose(Image.open(p)).convert("RGBA"))
            lab = color.rgb2lab(a[:, :, :3])
            valid = a[:, :, 3] > 0
            mp = p.with_name(p.stem + ".mask.png")
            if mp.exists():
                valid &= np.array(Image.open(mp).convert("L")) > 127
            pixels = lab[valid]
            if not len(pixels):
                raise ValueError(f"No usable sample pixels: {p}")
            pixels = pixels[rng.choice(len(pixels), min(3000, len(pixels)), replace=False)]
            k = min(4, len(np.unique(pixels, axis=0)))
            groups = KMeans(n_clusters=k, n_init=3, random_state=42).fit_predict(pixels * WEIGHTS)
            for j in range(k):
                centres.append(np.median(pixels[groups == j], axis=0))
                ids.append(ci)
            manifest.append({"class": name, "file": str(p), "pixels": len(pixels), "shades": k})
    return ColourModel(np.array(centres), np.array(ids), manifest)


def classify_lab(lab: np.ndarray, model: ColourModel):
    """Nearest-shade class of every pixel, and the (H, W, 5) distance to the nearest shade of each class."""
    trees = [cKDTree(model.centres[model.ids == i] * WEIGHTS) for i in range(len(CLASSES))]
    flat = lab.reshape(-1, 3) * WEIGHTS
    d = np.column_stack([tree.query(flat)[0] for tree in trees])
    return np.argmin(d, axis=1).reshape(lab.shape[:2]), d.reshape(*lab.shape[:2], len(CLASSES))


# ------------------------------------------------------------------------------------------------
# Candidates
# ------------------------------------------------------------------------------------------------

def circle_candidates(mask, rgb, radius, origin, ci):
    """Local Hough voting keeps separate circular arcs within connected groups (touching balls)."""
    mask = ndi.binary_fill_holes(ndi.binary_closing(mask, iterations=1))
    if mask.sum() < .12 * np.pi * radius**2:
        return []
    boundary = mask & ~ndi.binary_erosion(mask)
    edges = feature.canny(color.rgb2gray(rgb), sigma=1.1, low_threshold=.025, high_threshold=.065)
    edges &= ndi.distance_transform_edt(~mask) < radius * .65
    boundary |= edges
    radii = np.arange(max(5, int(radius * .8)), int(radius * 1.22) + 1, 1)
    hough = transform.hough_circle(boundary, radii)
    acc, cx, cy, rs = transform.hough_circle_peaks(
        hough, radii, min_xdistance=max(3, int(radius * .75)), min_ydistance=max(3, int(radius * .75)),
        threshold=.25, total_num_peaks=12, normalize=False)
    yy, xx = np.indices(mask.shape)
    rows = []
    for a, x, y, r in zip(acc, cx, cy, rs):
        disk = (xx - x) ** 2 + (yy - y) ** 2 <= r * r
        fill = (mask & disk).sum() / max(disk.sum(), 1)
        if fill < .18:
            continue
        rows.append(dict(x=float(x + origin[0]), y=float(y + origin[1]), r=float(r), ci=ci, hough=float(a),
                         fill=float(fill)))
    return rows


def classify_ball(im, u, v, r, model):
    """Class of a candidate circle from the median Lab colour of its inner 80 % (most saturated pixels if
    the ball is clearly coloured, so the white highlight does not pull it towards the cue ball)."""
    h, w = im.shape[:2]
    ax, ay = max(0, int(u - r)), max(0, int(v - r))
    bx, by = min(w, int(u + r + 2)), min(h, int(v + r + 2))
    lab = color.rgb2lab(im[ay:by, ax:bx])
    yy, xx = np.indices(lab.shape[:2])
    pixels = lab[(xx + ax - u) ** 2 + (yy + ay - v) ** 2 < (.8 * r) ** 2]
    if not len(pixels):
        return 0
    chroma = np.linalg.norm(pixels[:, 1:], axis=1)
    if np.percentile(chroma, 70) > 30:
        pixels = pixels[chroma >= np.percentile(chroma, 60)]
    median = np.median(pixels, axis=0).reshape(1, 1, 3)
    return int(classify_lab(median, model)[0].item())


def reflective_black_candidates(im, lab, cam, pose, R_obj, poly, origin):
    """Second search for a black ball joined to a dark pocket: require two compact glints (the lamps' highlights)
    on a dark disc, then a Hough circle through both."""
    L = lab[:, :, 0]
    hp = L - ndi.gaussian_filter(L, 4)
    peaks = feature.peak_local_max(hp, min_distance=4, threshold_abs=18)
    proposals = []
    for y, x in peaks:
        uv = np.array([x + origin[0], y + origin[1]])
        if not in_region(uv, poly, 10):
            continue
        r = float(expected_radius([uv], cam, pose, R_obj)[0])
        pad = int(2.3 * r)
        ay, ax = max(0, y - pad), max(0, x - pad)
        by, bx = min(im.shape[0], y + pad + 1), min(im.shape[1], x + pad + 1)
        if np.median(L[max(0, y - int(r)):y + int(r) + 1, max(0, x - int(r)):x + int(r) + 1]) > 35:
            continue
        near = peaks[np.linalg.norm(peaks - [y, x], axis=1) < r * .85]
        if len(near) < 2:
            continue
        gray = color.rgb2gray(im[ay:by, ax:bx])
        edges = feature.canny(gray, sigma=1.1, low_threshold=.01, high_threshold=.025)
        radii = np.arange(max(5, int(r * .8)), int(r * 1.25) + 1)
        hs = transform.hough_circle(edges, radii)
        yy, xx = np.indices(gray.shape)
        for j, rr in enumerate(radii):
            admissible = (xx - (near[0, 1] - ax)) ** 2 + (yy - (near[0, 0] - ay)) ** 2 < (.85 * rr) ** 2
            admissible &= (xx - (near[1, 1] - ax)) ** 2 + (yy - (near[1, 0] - ay)) ** 2 < (.85 * rr) ** 2
            hs[j] *= admissible
        scores, cx, cy, rs = transform.hough_circle_peaks(hs, radii, threshold=.20, min_xdistance=max(3, int(r)),
                                                          min_ydistance=max(3, int(r)), total_num_peaks=2)
        for score, px, py, rr in zip(scores, cx, cy, rs):
            disk = (xx - px) ** 2 + (yy - py) ** 2 < rr * rr
            dark = np.mean(L[ay:by, ax:bx][disk] < 35)
            u, v = px + ax + origin[0], py + ay + origin[1]
            if dark < .65 or not in_region((u, v), poly, 10):
                continue
            proposals.append(dict(x=float(u), y=float(v), r=float(rr), ci=3, hough=float(score), fill=float(dark),
                                  method="dark_glints"))
    return proposals


# ------------------------------------------------------------------------------------------------
# Speed-ups (exact: same distances as the plain search). The algorithm and every threshold are unchanged:
# these only avoid recomputing session constants and restrict the per-pixel work to where balls can be.
# ------------------------------------------------------------------------------------------------

TILE_PAD_PX = 4                # Lab smoothing context around a window (see _smoothed_lab)


@dataclass
class SearchRegion:
    """What the search needs that depends only on the camera, the pose and the frame size, i.e. is the same for
    every frame of a session: the centre-region polygon, the crop box around it, and two masks of the crop
    (inside the polygon; within 45 px of it = where pixels are classified). Computing `inside` with a
    point-in-polygon test on the 1.6 million crop pixels took 0.75 s of the 5.2 s per 4K frame."""
    poly: np.ndarray           # (N, 2) raw-pixel polygon of the possible object-ball centres (centre_region)
    box: tuple                 # (x0, y0, x1, y1): search crop of the frame
    inside: np.ndarray         # (y1 - y0, x1 - x0) bool: crop pixel inside poly
    roi: np.ndarray            # same shape: crop pixel within 45 px of poly


def search_region(cam: g.CameraModel, pose: g.TablePose, R_obj: float, shape) -> SearchRegion:
    """The SearchRegion of frames of size `shape` (h, w[, 3]); same computations as detect() does per frame."""
    poly = centre_region(cam, pose, R_obj)
    x0 = max(0, int(poly[:, 0].min()) - SEARCH_PAD_PX)
    y0 = max(0, int(poly[:, 1].min()) - SEARCH_PAD_PX)
    x1 = min(shape[1], int(poly[:, 0].max()) + SEARCH_PAD_PX + 1)
    y1 = min(shape[0], int(poly[:, 1].max()) + SEARCH_PAD_PX + 1)
    yy, xx = np.indices((y1 - y0, x1 - x0))
    inside = MplPath(poly).contains_points(np.column_stack([(xx + x0).ravel(), (yy + y0).ravel()])).reshape(yy.shape)
    roi = ndi.distance_transform_edt(~inside) < 45
    return SearchRegion(poly, (x0, y0, x1, y1), inside, roi)


def _smoothed_lab(im: np.ndarray) -> np.ndarray:
    """Step 1 of detect(): Lab, then a light Gaussian smoothing except on strong edges (gradient > 18).
    Both filters are local (Sobel: 1 px; Gaussian sigma 0.65 truncated at 4 sigma: 3 px), so on a window cut
    with TILE_PAD_PX = 4 px of context they give exactly the values of the whole crop inside the window."""
    lab = color.rgb2lab(im).astype(np.float32)
    grad = np.sqrt(sum(ndi.sobel(lab[:, :, i], axis=ax) ** 2 for i in range(3) for ax in (0, 1)))
    smooth = ndi.gaussian_filter(lab, sigma=(.65, .65, 0))
    return np.where((grad > 18)[:, :, None], lab, smooth)


@dataclass
class ShadeLUT:
    """Exact speed-up of classify_lab. Same distances, ~2x faster.

    classify_lab asks, for every pixel x (weighted Lab) and every class, the distance to the nearest reference
    shade of that class (a KD-tree query per class). The set of points whose nearest shade is c is c's Voronoi
    cell, a CONVEX polyhedron. So if the 8 corners of a small cube of colour space all have the same nearest
    shade c, the whole cube (the convex hull of its corners) lies in c's cell, and every pixel in that cube has
    c as its nearest shade: its distance is then just |x - c|, computed with the same formula as the KD-tree.
    We tabulate, per class, the agreed shade of every cube of a grid of side `step` (-1 where the corners
    disagree, i.e. a cell boundary crosses the cube); pixels in such cubes, or outside the grid, go to the
    KD-trees as before. With step = 2 Lab units 89-95 % of the cubes are agreed (1 s to build, once per process,
    6 MB). Measured on a session 2026-11-10_redyellow_tripod crop (1.0 M pixels): bit-identical distances, 0.8 s
    instead of 1.6 s. The
    gain is limited by the cloth: ~80 % of its pixels fall in undecided cubes of the Blue class (144 shades
    packed close together), and those still go to the KD-tree."""
    lo: np.ndarray             # (3,) weighted-Lab corner of the grid
    step: float
    shade: np.ndarray          # (n_classes, nx, ny, nz) int16: agreed shade index within the class, or -1
    centres: list              # per class, its (M_i, 3) weighted shades
    trees: list                # per class, the KD-tree (for the grid cells whose shade is -1)


def shade_lut(model: ColourModel, step: float = 2.0) -> ShadeLUT:
    """The ShadeLUT of a colour model (see ShadeLUT). Grid: L in [0, 100], a and b in [-128, 128] (weighted)."""
    lo = np.array([0.0, -128.0, -128.0]) * WEIGHTS
    hi = np.array([100.0, 128.0, 128.0]) * WEIGHTS
    n = np.ceil((hi - lo) / step).astype(int)                       # cubes per axis
    axes = [lo[k] + step * np.arange(n[k] + 1) for k in range(3)]
    corners = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    centres = [model.centres[model.ids == i] * WEIGHTS for i in range(len(CLASSES))]
    trees = [cKDTree(c) for c in centres]
    table = np.empty((len(CLASSES), *n), np.int16)
    for i, tree in enumerate(trees):
        nearest = tree.query(corners)[1].reshape(*(n + 1))
        agreed = nearest[:-1, :-1, :-1].copy()
        same = np.ones(tuple(n), bool)
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    same &= nearest[dx:dx + n[0], dy:dy + n[1], dz:dz + n[2]] == agreed
        table[i] = np.where(same, agreed, -1)
    return ShadeLUT(lo, step, table, centres, trees)


def class_distances(lab: np.ndarray, model: ColourModel, lut: ShadeLUT | None = None) -> np.ndarray:
    """(n, 5) distance of each Lab pixel (n, 3) to the nearest shade of each class: classify_lab's `d`, through
    the ShadeLUT when given (same values; KD-trees for the pixels the table cannot decide)."""
    flat = lab.reshape(-1, 3) * WEIGHTS
    if lut is None:
        return classify_lab(lab.reshape(-1, 1, 3), model)[1].reshape(-1, len(CLASSES))
    idx = np.floor((flat - lut.lo) / lut.step).astype(np.int64)
    ok = np.all((idx >= 0) & (idx < np.array(lut.shade.shape[1:])), axis=1)
    idx[~ok] = 0
    d = np.empty((len(flat), len(CLASSES)))
    for i, centres in enumerate(lut.centres):
        s = lut.shade[i][idx[:, 0], idx[:, 1], idx[:, 2]]
        s[~ok] = -1
        known = s >= 0
        diff = flat[known] - centres[s[known]]
        d[known, i] = np.sqrt(diff[:, 0] ** 2 + diff[:, 1] ** 2 + diff[:, 2] ** 2)
        if (~known).any():
            d[~known, i] = lut.trees[i].query(flat[~known])[0]
    return d


def _fit_cloth(lab, inside):
    """The cloth shades of one image (step 2 of detect()): k-means (k = 8) of ~4000 of its blue pixels inside
    the centre region, in weighted Lab. None if fewer than 100 blue pixels."""
    blue = inside & (lab[:, :, 2] < -8) & (lab[:, :, 1] < 6) & (lab[:, :, 0] > 15)
    if blue.sum() <= 100:
        return None
    bp = lab[blue][::max(1, int(blue.sum() / 4000))]
    return KMeans(n_clusters=8, n_init=2, random_state=42).fit(bp * WEIGHTS).cluster_centers_


def cloth_shades(img_bgr: np.ndarray, region: SearchRegion):
    """The cloth shades a full search of this frame would use (debug['cloth'] of detect(region=...)), without
    classifying any pixel: Lab of the crop (~0.3 s in 4K) + k-means. For window searches (pipeline.FastDetector
    with a CNN, where full searches are rare): a cloth model as fresh as with full searches."""
    x0, y0, x1, y1 = region.box
    lab = _smoothed_lab(np.ascontiguousarray(img_bgr[y0:y1, x0:x1, ::-1]))
    return _fit_cloth(lab, region.inside)


def _pixel_classes(lab, inside, roi, model: ColourModel, cloth=None, lut: ShadeLUT | None = None):
    """Step 2 of detect() restricted to the `roi` pixels (the only ones that can be `valid`): class of every
    roi pixel, and valid = clearly closest to one class (best distance < 40, runner-up at least 1 further).
    The cloth shades are refreshed by k-means on this image's blue pixels, as in detect(), unless `cloth`
    (an (8, 3) array of weighted Lab shades from an earlier full search) is given.
    Pixels outside roi get class 0 and valid False. Returns (labels, valid, cloth shades or None).
    Same values as detect()'s full-crop computation on every roi pixel (the KD-tree queries are per pixel)."""
    sub = lab[roi]                                                    # (n, 3)
    if lut is None:
        _, d = classify_lab(sub.reshape(-1, 1, 3), model)
        d = d.reshape(-1, len(CLASSES))
    else:
        d = class_distances(sub, model, lut)                          # same values (ShadeLUT)
    if cloth is None:
        cloth = _fit_cloth(lab, inside)
    if cloth is not None:
        d[:, 0] = np.minimum(d[:, 0], cKDTree(cloth).query(sub * WEIGHTS)[0])
    best = np.min(d, axis=1)
    margin = np.partition(d, 1, axis=1)[:, 1] - best
    labels = np.zeros(roi.shape, np.int64)
    valid = np.zeros(roi.shape, bool)
    labels[roi] = d.argmin(axis=1)
    valid[roi] = (best < 40) & (margin > 1)
    return labels, valid, cloth


def merge_boxes(boxes: list) -> list:
    """Union of overlapping boxes (x0, y0, x1, y1), repeated until no two overlap: disjoint tiles, so that every
    pixel is classified once and a ball seen by two windows gives one connected component."""
    boxes = [list(b) for b in boxes]
    merged = True
    while merged:
        merged = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
                    boxes[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    del boxes[j]
                    merged = True
                    break
            if merged:
                break
    return [tuple(b) for b in boxes]


def _component_candidates(labels, valid, lab, im, origin, cam, pose, R_obj, R_cue):
    """Step 3 of detect() on one image region whose top-left pixel is `origin` in the raw frame: per class, the
    pixel masks and the Hough circle candidates of their connected components. Returns (masks, candidates)."""
    ox, oy = origin
    masks, candidates = [], []
    for ci in range(1, 5):
        mask = (labels == ci) & valid
        if ci == 4:
            mask &= (lab[:, :, 0] > 62) & (lab[:, :, 2] > -3)
        if ci == 3:
            mask &= lab[:, :, 0] < 38
        masks.append(mask)
        for region in measure.regionprops(measure.label(mask)):
            if region.area < 30:
                continue
            ay, ax, by, bx = region.bbox
            u, v = ox + region.centroid[1], oy + region.centroid[0]
            r = float(expected_radius([[u, v]], cam, pose, ball_radius(ci, R_obj, R_cue))[0])
            if not 4 < r < 100 or max(by - ay, bx - ax) > r * 9:
                continue
            pad = int(r * 1.8)
            ax, ay = max(0, ax - pad), max(0, ay - pad)
            bx, by = min(mask.shape[1], bx + pad), min(mask.shape[0], by + pad)
            candidates += circle_candidates(mask[ay:by, ax:bx], im[ay:by, ax:bx], r, (ax + ox, ay + oy), ci)
    return masks, candidates


# ------------------------------------------------------------------------------------------------
# Detector
# ------------------------------------------------------------------------------------------------

def detect(img_bgr: np.ndarray, cam: g.CameraModel, pose: g.TablePose, model: ColourModel, R_obj: float,
           R_cue: float, frame: int = 0, t: float = float("nan"), empty: "pockets.EmptyTable | None" = None,
           G: np.ndarray | None = None, region: SearchRegion | None = None, windows: list | None = None,
           cloth: np.ndarray | None = None, lut: ShadeLUT | None = None):
    """All balls in one raw (upright) frame. Returns (list[Detection], rows, debug):
    rows = one dict per ball with extra columns (arc_support, visible_fraction, expected_r_px,
    needs_review, review_reason, method); debug = intermediate images for figures.
    empty, G (optional): the session's empty table (pockets.EmptyTable) and the registration of this frame to
    it (stabilise.Registrar; None = the camera did not move). With them, step 6 runs (balls at the pockets).

    Optional speed-ups (without them the computation is exactly the original one):
      region  : the session's SearchRegion (search_region(), computed once). Pixels are then classified only
                inside region.roi, the only ones that can be valid: same detections (checked on the reference
                frames), and debug['labels'] is 0 outside the roi.
      windows : list of boxes (x0, y0, x1, y1) in raw pixels. Steps 1-4 run only inside them (around the balls'
                predicted positions: pipeline.FastDetector), with `cloth` = the cloth shades of an earlier full
                search (debug['cloth']) instead of a k-means refit on this frame. A ball well inside a window is
                found as in a full search (the filters are local, see _smoothed_lab); balls outside every
                window are not looked for. Requires `region` and `cloth`.
      lut     : shade_lut(model), built once: the per-pixel class distances through the exact lookup of
                ShadeLUT (same values, ~2x faster classification). With `region` only.
    debug['cloth'] = the cloth shades used (to pass to later window searches)."""
    if region is None and windows is None:
        rgb = np.ascontiguousarray(img_bgr[:, :, ::-1])
        poly = centre_region(cam, pose, R_obj)
        x0 = max(0, int(poly[:, 0].min()) - SEARCH_PAD_PX)
        y0 = max(0, int(poly[:, 1].min()) - SEARCH_PAD_PX)
        x1 = min(rgb.shape[1], int(poly[:, 0].max()) + SEARCH_PAD_PX + 1)
        y1 = min(rgb.shape[0], int(poly[:, 1].max()) + SEARCH_PAD_PX + 1)
        im = rgb[y0:y1, x0:x1]

        # 1-2. Lab, edge-preserving smoothing, per-pixel class (cloth model refreshed on this image)
        lab = color.rgb2lab(im).astype(np.float32)
        grad = np.sqrt(sum(ndi.sobel(lab[:, :, i], axis=ax) ** 2 for i in range(3) for ax in (0, 1)))
        smooth = ndi.gaussian_filter(lab, sigma=(.65, .65, 0))
        lab = np.where((grad > 18)[:, :, None], lab, smooth)
        labels, d = classify_lab(lab, model)
        yy, xx = np.indices(labels.shape)
        inside = MplPath(poly).contains_points(np.column_stack([(xx + x0).ravel(), (yy + y0).ravel()])).reshape(labels.shape)
        roi = ndi.distance_transform_edt(~inside) < 45
        blue = inside & (lab[:, :, 2] < -8) & (lab[:, :, 1] < 6) & (lab[:, :, 0] > 15)
        cloth = None
        if blue.sum() > 100:
            bp = lab[blue][::max(1, int(blue.sum() / 4000))]
            km = KMeans(n_clusters=8, n_init=2, random_state=42).fit(bp * WEIGHTS)
            cloth = km.cluster_centers_
            bd = cKDTree(km.cluster_centers_).query(lab.reshape(-1, 3) * WEIGHTS)[0].reshape(labels.shape)
            d[:, :, 0] = np.minimum(d[:, :, 0], bd)
            labels = d.argmin(axis=2)
        best = np.min(d, axis=2)
        margin = np.partition(d, 1, axis=2)[:, :, 1] - best
        valid = roi & (best < 40) & (margin > 1)

        # 3. per class: components -> Hough circle candidates
        masks, candidates = _component_candidates(labels, valid, lab, im, (x0, y0), cam, pose, R_obj, R_cue)
        # 4. black ball against a pocket
        candidates += reflective_black_candidates(im, lab, cam, pose, R_obj, poly, (x0, y0))
    elif windows is None:
        # the same steps 1-4, with the session constants precomputed and the classification restricted to the roi
        poly, (x0, y0, x1, y1) = region.poly, region.box
        im = np.ascontiguousarray(img_bgr[y0:y1, x0:x1, ::-1])           # RGB of the crop only
        lab = _smoothed_lab(im)
        labels, valid, cloth = _pixel_classes(lab, region.inside, region.roi, model, lut=lut)
        masks, candidates = _component_candidates(labels, valid, lab, im, (x0, y0), cam, pose, R_obj, R_cue)
        candidates += reflective_black_candidates(im, lab, cam, pose, R_obj, poly, (x0, y0))
    else:
        # steps 1-4 on each window (tile) of the crop; the masks are pasted into crop-size arrays for step 5
        if region is None or cloth is None:
            raise ValueError("detect(windows=...) needs region= and cloth= (from an earlier full search)")
        poly, (x0, y0, x1, y1) = region.poly, region.box
        im = np.ascontiguousarray(img_bgr[y0:y1, x0:x1, ::-1])
        h, w = im.shape[:2]
        labels = np.zeros((h, w), np.int64)
        valid = np.zeros((h, w), bool)
        masks = [np.zeros((h, w), bool) for _ in range(4)]
        candidates = []
        boxes = [(max(0, int(a) - x0), max(0, int(b) - y0), min(w, int(c) - x0), min(h, int(e) - y0))
                 for a, b, c, e in windows]
        for tx0, ty0, tx1, ty1 in merge_boxes([bx for bx in boxes if bx[2] > bx[0] and bx[3] > bx[1]]):
            tile = (slice(ty0, ty1), slice(tx0, tx1))
            if not region.roi[tile].any():
                continue
            px0, py0 = max(0, tx0 - TILE_PAD_PX), max(0, ty0 - TILE_PAD_PX)
            px1, py1 = min(w, tx1 + TILE_PAD_PX), min(h, ty1 + TILE_PAD_PX)
            lab_t = _smoothed_lab(im[py0:py1, px0:px1])[ty0 - py0:ty1 - py0, tx0 - px0:tx1 - px0]
            labels[tile], valid[tile], _ = _pixel_classes(lab_t, region.inside[tile], region.roi[tile], model, cloth,
                                                                      lut=lut)
            masks_t, cand_t = _component_candidates(labels[tile], valid[tile], lab_t, im[tile], (x0 + tx0, y0 + ty0),
                                                    cam, pose, R_obj, R_cue)
            for m, m_t in zip(masks, masks_t):
                m[tile] = m_t
            candidates += cand_t
            candidates += reflective_black_candidates(im[tile], lab_t, cam, pose, R_obj, poly, (x0 + tx0, y0 + ty0))

    # 5. greedy acceptance
    accepted = []
    for c in sorted(candidates, key=lambda c: c["hough"] * np.sqrt(c["fill"]), reverse=True):
        u, v, r, ci = c["x"], c["y"], c["r"], c["ci"]
        if not in_region((u, v), poly):
            continue
        # keep the colour of visible red/yellow caps behind another ball; re-classify the others
        ci = (3 if c.get("method") == "dark_glints" else ci if ci in (1, 2)
              else classify_ball(im, u - x0, v - y0, r, model))
        if ci == 0:
            continue
        c["ci"] = ci
        er = float(expected_radius([[u, v]], cam, pose, ball_radius(ci, R_obj, R_cue))[0])
        if not (.78 if ci == 3 else .90) < r / er < 1.3:          # highlight fix: no undersized coloured balls
            continue
        if any(np.hypot(u - a["x"], v - a["y"]) < .95 * (r + a["r"]) for a in accepted):
            if any(np.hypot(u - a["x"], v - a["y"]) < (.90 if ci != a["ci"] else 1.25) * max(r, a["r"])
                   for a in accepted):
                continue
        if c["hough"] < (.20 if c.get("method") == "dark_glints" else .50 if ci == 3 else .32):
            continue
        accepted.append(c)

    # final centre: robust circle fit on the class boundary
    rows, dets = [], []
    for c in accepted:
        u, v, r, ci = c["x"], c["y"], c["r"], c["ci"]
        er = float(expected_radius([[u, v]], cam, pose, ball_radius(ci, R_obj, R_cue))[0])
        pad = int(r * 1.5)
        ax, ay = max(0, int(u - x0) - pad), max(0, int(v - y0) - pad)
        bx, by = min(im.shape[1], int(u - x0) + pad + 1), min(im.shape[0], int(v - y0) + pad + 1)
        m = masks[ci - 1][ay:by, ax:bx]
        filled = ndi.binary_fill_holes(ndi.binary_closing(m))
        bys, bxs = np.where(filled & ~ndi.binary_erosion(filled))
        points = np.column_stack([bxs + ax + x0, bys + ay + y0])
        delta = np.linalg.norm(points - [u, v], axis=1) - r
        pts = points[np.abs(delta) < max(2, r * .12)]
        if len(pts) >= 12 and c.get("method") != "dark_glints":
            fit = least_squares(lambda p: np.linalg.norm(pts - p[:2], axis=1) - p[2], [u, v, r],
                                bounds=([u - r * .2, v - r * .2, r * .85], [u + r * .2, v + r * .2, r * 1.15]),
                                loss="soft_l1", f_scale=1.)
            u, v, r = fit.x
        flags = []
        if c.get("method") == "dark_glints":
            flags.append("dark_pocket_review")
        if c["hough"] < .55:
            flags.append("partial_outline")
        if c["fill"] < .65:
            flags.append("occluded_or_partial")
        dets.append(Detection(frame=frame, t=t, cls=CLASS_NAMES[ci], u=float(u), v=float(v), r_px=float(r),
                              score=float(c["hough"])))
        rows.append(dict(frame=frame, t=t, cls=CLASS_NAMES[ci], u=u, v=v, r_px=r, score=c["hough"],
                         arc_support=c["hough"], visible_fraction=c["fill"], expected_r_px=er,
                         needs_review=bool(flags), review_reason=";".join(flags), method="colour"))
    debug = dict(box=(x0, y0, x1, y1), polygon=poly, labels=labels, valid=valid, candidates=candidates,
                 accepted=accepted, cloth=cloth)

    # 6. pockets, against the empty table (optional)
    if empty is not None:
        kept = pockets.veto_empty_pockets(dets, img_bgr, empty, G, R_obj)
        rows = [r for d, r in zip(dets, rows) if any(d is k for k in kept)]
        pocket_dets, pocket_rows = pockets.black_at_pockets(img_bgr, empty, G, R_obj, frame=frame, t=t)
        merged = pockets.merge_black(kept, pocket_dets)
        for d in merged[len(kept):]:                                     # the black balls added at a pocket
            pr = next(r for r in pocket_rows if r["accepted"] and r["u"] == d.u and r["v"] == d.v)
            rows.append(dict(frame=frame, t=t, cls="black", u=d.u, v=d.v, r_px=d.r_px, score=d.score,
                             arc_support=np.nan, visible_fraction=np.nan, expected_r_px=d.r_px,
                             needs_review=False, review_reason="", method=f"empty_table_{pr['pocket']}"))
        debug["vetoed"] = [d for d in dets if not any(d is k for k in kept)]
        debug["pockets"] = pocket_rows
        dets = merged
    return dets, rows, debug
