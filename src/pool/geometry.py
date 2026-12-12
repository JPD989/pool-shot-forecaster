"""Geometry: mapping between image pixels and table coordinates in metres.

Model
-----
* Camera: pinhole with lens distortion. K (3x3) and dist come from a checkerboard calibration
  (cv2.calibrateCamera).
* Table pose: rotation R and translation t (table frame -> camera frame), estimated from the
  4 cushion-nose corners and the measured playing-area size (cv2.solvePnP).
* For a horizontal plane at height z above the cloth, the table -> image homography is

      H_z = K [r1  r2  z*r3 + t]

  It maps (x, y, 1) on that plane to an undistorted pixel (u, v, 1).
  Ball centres live on the plane z = R_ball, not z = 0.

Table frame: metres, origin at the corner pocket nearest the camera, where the two cushion-nose
lines meet; x along the long cushion (0..L), y along the short cushion (0..W), z up, z = 0 on the
cloth. Image frame: pixels (u, v) of the raw (distorted) frame, u to the right, v down.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class CameraModel:
    K: np.ndarray                 # 3x3 intrinsics
    dist: np.ndarray              # OpenCV distortion coefficients
    image_size: tuple[int, int]   # (width, height) the calibration was done at

    @classmethod
    def load(cls, path: str) -> "CameraModel":
        """Read a JSON file written by save()."""
        import json
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return cls(K=np.array(d["K"], float), dist=np.array(d["dist"], float),
                   image_size=tuple(d["image_size"]))

    def save(self, path: str, extra: dict | None = None) -> None:
        """Write K, dist and image_size as JSON (human-readable, easy to diff). `extra` holds
        provenance such as the source video and the RMS reprojection error."""
        import json
        d = {"K": np.asarray(self.K).tolist(), "dist": np.asarray(self.dist).ravel().tolist(),
             "image_size": list(self.image_size), **(extra or {})}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(d, f, indent=2)


@dataclass
class TablePose:
    R: np.ndarray    # 3x3 rotation, table -> camera
    t: np.ndarray    # (3,) translation in metres
    length: float    # L, along x (m)
    width: float     # W, along y (m)

    @classmethod
    def load(cls, path: str) -> "TablePose":
        """Read a JSON file written by save() (one pose per camera session, data/calib/<session>_pose.json)."""
        import json
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return cls(R=np.array(d["R"], float), t=np.array(d["t"], float).ravel(),
                   length=float(d["length"]), width=float(d["width"]))

    def save(self, path: str, extra: dict | None = None) -> None:
        """Write R, t, L, W as JSON; `extra` holds provenance (source video, frames used, corners...)."""
        import json
        d = {"R": np.asarray(self.R).tolist(), "t": np.asarray(self.t).ravel().tolist(),
             "length": self.length, "width": self.width, **(extra or {})}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(d, f, indent=2)


# ---------------------------------------------------------------------------------------------
# Week 1: naive homography (from scratch). Course: week 3 (DLT, RANSAC), week 4/6 (normalisation).
# ---------------------------------------------------------------------------------------------

def to_homogeneous(pts: np.ndarray) -> np.ndarray:
    """(N, 2) -> (N, 3) by appending a column of ones."""
    pts = np.asarray(pts, dtype=float)
    return np.hstack([pts, np.ones((len(pts), 1))])


def apply_homography(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Map (N, 2) points with H: p' ~ H p, then divide by the third coordinate."""
    q = to_homogeneous(pts) @ H.T
    return q[:, :2] / q[:, 2:3]


def normalisation_transform(pts: np.ndarray) -> np.ndarray:
    """Hartley normalisation T (3x3): move the centroid to the origin and scale so that the mean
    distance to it is sqrt(2).

    Why: in the DLT matrix A, pixel coordinates (~10^3) appear next to 1 and products like x'x
    (~10^6), so A is badly conditioned and the SVD solution is sensitive to noise. After
    normalising both point sets, all entries are of order 1."""
    pts = np.asarray(pts, dtype=float)
    c = pts.mean(axis=0)
    mean_dist = np.linalg.norm(pts - c, axis=1).mean()
    s = np.sqrt(2) / mean_dist
    return np.array([[s, 0, -s * c[0]],
                     [0, s, -s * c[1]],
                     [0, 0, 1.0]])


def homography_dlt(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Homography H with dst ~ H src, by the normalised DLT (from scratch).

    For each match (x, y) -> (x', y'), writing w (x', y', 1) = H (x, y, 1) and eliminating w
    gives two equations that are linear in h = (h00 ... h22):
        [x y 1 0 0 0 -x'x -x'y -x'] h = 0
        [0 0 0 x y 1 -y'x -y'y -y'] h = 0
    With N >= 4 matches we solve min ||A h|| s.t. ||h|| = 1: h is the right singular vector of A
    for the smallest singular value (SVD of A itself, not of A^T A, which would square the
    condition number). We do this on normalised points and undo it: H = T_dst^-1 H_n T_src."""
    src = np.asarray(src, dtype=float)
    dst = np.asarray(dst, dtype=float)
    if len(src) < 4 or len(src) != len(dst):
        raise ValueError("need at least 4 matches, same number in src and dst")

    T_src = normalisation_transform(src)
    T_dst = normalisation_transform(dst)
    s = apply_homography(T_src, src)
    d = apply_homography(T_dst, dst)

    rows = []
    for (x, y), (xp, yp) in zip(s, d):
        rows.append([x, y, 1, 0, 0, 0, -xp * x, -xp * y, -xp])
        rows.append([0, 0, 0, x, y, 1, -yp * x, -yp * y, -yp])
    A = np.array(rows)

    _, _, Vt = np.linalg.svd(A)
    H_n = Vt[-1].reshape(3, 3)

    H = np.linalg.inv(T_dst) @ H_n @ T_src
    return H / H[2, 2]


def fit_line_tls(pts: np.ndarray) -> np.ndarray:
    """Total-least-squares line through (N, 2) points, as homogeneous l = (a, b, c) with
    a^2 + b^2 = 1, so that a x + b y + c is the signed perpendicular distance.

    The line goes through the centroid along the principal eigenvector of the covariance; its
    normal (a, b) is the eigenvector with the smallest eigenvalue. Unlike y-on-x regression, this
    minimises perpendicular distances and works for steep lines too."""
    pts = np.asarray(pts, dtype=float)
    c = pts.mean(axis=0)
    cov = (pts - c).T @ (pts - c)
    eigval, eigvec = np.linalg.eigh(cov)      # eigenvalues in increasing order
    n = eigvec[:, 0]
    return np.array([n[0], n[1], -n @ c])


def fit_line_ransac(pts: np.ndarray, threshold: float = 2.0, p_success: float = 0.99,
                    outlier_ratio: float = 0.5, rng=None) -> tuple[np.ndarray, np.ndarray]:
    """Robust line fit by RANSAC (from scratch), then a TLS refit on the inliers.

    Each round samples s = 2 points, builds the line through them, and counts the points whose
    perpendicular distance is below `threshold` (px). The number of rounds comes from the
    course formula N = log(1 - p) / log(1 - (1 - e)^s): 17 rounds for p = 0.99, e = 0.5.
    Returns (line, inlier_mask)."""
    pts = np.asarray(pts, dtype=float)
    rng = np.random.default_rng(0) if rng is None else rng
    n_rounds = int(np.ceil(np.log(1 - p_success) / np.log(1 - (1 - outlier_ratio) ** 2)))
    best = np.zeros(len(pts), bool)
    for _ in range(n_rounds):
        i, j = rng.choice(len(pts), 2, replace=False)
        line = np.cross(to_homogeneous(pts[[i]])[0], to_homogeneous(pts[[j]])[0])
        line = line / np.linalg.norm(line[:2])
        inliers = np.abs(line_residuals(line, pts)) < threshold
        if inliers.sum() > best.sum():
            best = inliers
    line = fit_line_tls(pts[best])
    return line, np.abs(line_residuals(line, pts)) < threshold


def line_residuals(line: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Signed perpendicular distances (px) of (N, 2) points to a line from fit_line_tls."""
    return to_homogeneous(pts) @ line


def intersect_lines(l1: np.ndarray, l2: np.ndarray) -> np.ndarray:
    """Intersection of two homogeneous lines: the cross product l1 x l2 (a point that lies on
    both lines, since l . (l1 x l2) = 0 for l = l1, l2)."""
    p = np.cross(l1, l2)
    if abs(p[2]) < 1e-12:
        raise ValueError("lines are parallel in the image")
    return p[:2] / p[2]


def corners_from_cushion_lines(lines: dict[str, np.ndarray]) -> np.ndarray:
    """4 table corners in the image from the 4 cushion-nose lines.

    Keys: 'x0' (short cushion at x = 0), 'xL' (short cushion at x = L), 'y0' (long cushion at
    y = 0), 'yW' (long cushion at y = W). Returns (4, 2) pixels in the order
    C0 = (0, 0), C1 = (L, 0), C2 = (L, W), C3 = (0, W).
    The corners are virtual: the nose lines meet inside the pocket, where nothing can be clicked."""
    return np.array([
        intersect_lines(lines["y0"], lines["x0"]),
        intersect_lines(lines["y0"], lines["xL"]),
        intersect_lines(lines["yW"], lines["xL"]),
        intersect_lines(lines["yW"], lines["x0"]),
    ])


def table_corners(length: float, width: float) -> np.ndarray:
    """Table coordinates (m) of C0..C3, matching corners_from_cushion_lines."""
    return np.array([[0, 0], [length, 0], [length, width], [0, width]], dtype=float)


def homography_from_corners(corners_px: np.ndarray, length: float, width: float) -> np.ndarray:
    """Week-1 baseline: plain homography H (table (x, y, 1) in metres -> raw pixel) from the
    4 corners C0..C3 of the playing area, by our own DLT.

    Same direction as H_z (table -> image); use np.linalg.inv(H) for image -> table.
    Ignores lens distortion and the fact that ball centres (z = R) and cushion noses
    (z = h_nose) are not on one plane: this is the "naive" row of the geometry ablation."""
    return homography_dlt(table_corners(length, width), corners_px)


def bilinear_sample(image: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Sample image at real-valued pixel positions (u right, v down) by bilinear interpolation.
    Pixels whose 2x2 neighbourhood falls outside the image get 0. Works for grey or colour."""
    img = image.astype(np.float32, copy=False)   # no copy if already float32 (snap_to_edge calls this per profile)
    h, w = img.shape[:2]
    u0 = np.floor(u).astype(int)
    v0 = np.floor(v).astype(int)
    a = (u - u0)[..., None] if img.ndim == 3 else u - u0     # fractional parts
    b = (v - v0)[..., None] if img.ndim == 3 else v - v0
    inside = (u0 >= 0) & (v0 >= 0) & (u0 < w - 1) & (v0 < h - 1)
    u0c = np.clip(u0, 0, w - 2)
    v0c = np.clip(v0, 0, h - 2)
    out = ((1 - a) * (1 - b) * img[v0c, u0c] + a * (1 - b) * img[v0c, u0c + 1]
           + (1 - a) * b * img[v0c + 1, u0c] + a * b * img[v0c + 1, u0c + 1])
    out[~inside] = 0
    return out


def warp_top_view(image: np.ndarray, H_table_to_img: np.ndarray, length: float, width: float,
                  px_per_m: float = 500.0, margin: float = 0.10) -> np.ndarray:
    """Top view of the table by inverse warping (course week 2/3): for every output pixel, compute
    its table point, map it into the photo with H and sample bilinearly. No holes, unlike
    forward warping.

    Output: x to the right, y up (so the y = W cushion is at the top), `margin` metres of
    rail shown around the playing area."""
    out_w = int(round((length + 2 * margin) * px_per_m))
    out_h = int(round((width + 2 * margin) * px_per_m))
    cols, rows = np.meshgrid(np.arange(out_w), np.arange(out_h))
    x = (cols + 0.5) / px_per_m - margin
    y = width + margin - (rows + 0.5) / px_per_m
    uv = apply_homography(H_table_to_img, np.column_stack([x.ravel(), y.ravel()]))
    u = uv[:, 0].reshape(out_h, out_w)
    v = uv[:, 1].reshape(out_h, out_w)
    return np.clip(bilinear_sample(image, u, v), 0, 255).astype(np.uint8)


def snap_to_edge(gray: np.ndarray, p0, p1, outward, polarity: int, n_samples: int = 60,
                 half_width: float = 20.0, keep=((0.08, 0.92),), window=None,
                 anchor_gap: tuple[float, float] | None = None) -> np.ndarray:
    """Refine a rough cushion line onto the real nose edge.

    Along the segment p0 -> p1 we take n_samples intensity profiles perpendicular to it (the
    normal is oriented towards `outward`, a point outside the table). On each profile we pick
    the strongest step of the given polarity: +1 = intensity increases going outward,
    -1 = decreases. The peak is refined to sub-pixel by fitting a parabola through the
    derivative at the peak and its two neighbours.

    `keep` lists the (t_start, t_end) ranges of the segment to use (0 = p0, 1 = p1), so we can
    skip the pockets. `window` = (lo, hi) searches only offsets lo..hi along the outward normal
    instead of -half_width..half_width (e.g. only inward of a rough line that lies on the back
    edge of the cushion).

    `anchor_gap` = (a, b), for a high camera above the near cushion: there the
    profile crosses TWO steps of the same polarity, cloth bed -> cushion top (the nose) and, a little
    further out, cushion -> wooden rail (stronger). Taking the strongest step flips between them
    from frame to frame as the rough line moves. With anchor_gap, the strongest step is only the
    anchor (the rail edge); we return the strongest local step a..b px INWARD of it.
    Returns (M, 2) edge points."""
    p0 = np.asarray(p0, float)
    p1 = np.asarray(p1, float)
    d = (p1 - p0) / np.linalg.norm(p1 - p0)
    n = np.array([-d[1], d[0]])
    if n @ (np.asarray(outward, float) - p0) < 0:
        n = -n

    smooth = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.5)
    lo, hi = window if window is not None else (-half_width, half_width)
    offsets = np.arange(lo, hi + 1.0)
    points = []
    for t in np.linspace(0, 1, n_samples):
        if not any(a <= t <= b for a, b in keep):
            continue
        base = p0 + t * (p1 - p0)
        prof_pts = base + offsets[:, None] * n
        prof = bilinear_sample(smooth, prof_pts[:, 0], prof_pts[:, 1])
        deriv = polarity * np.gradient(prof)
        k = int(np.argmax(deriv[1:-1])) + 1
        if deriv[k] <= 0:
            continue
        if anchor_gap is not None:
            # local maxima of the step strength, a..b samples inward of the anchor k (1 sample = 1 px)
            lo_k, hi_k = k - anchor_gap[1], k - anchor_gap[0]
            inner = [j for j in range(max(1, int(lo_k)), int(hi_k) + 1)
                     if deriv[j] > 0 and deriv[j] >= deriv[j - 1] and deriv[j] >= deriv[j + 1]]
            if not inner:
                continue
            k = max(inner, key=lambda j: deriv[j])
        y_m, y_0, y_p = deriv[k - 1], deriv[k], deriv[k + 1]
        denom = y_m - 2 * y_0 + y_p
        shift = 0.5 * (y_m - y_p) / denom if denom != 0 else 0.0
        points.append(base + (offsets[k] + shift) * n)
    return np.array(points)


# ---------------------------------------------------------------------------------------------
# Calibrated camera + table pose (week 2). Course: week 4 (pinhole, calibration, H = M A').
# ---------------------------------------------------------------------------------------------

def undistort_px(uv: np.ndarray, cam: CameraModel) -> np.ndarray:
    """Raw (distorted) pixels -> ideal pinhole pixels (same K). Inverts the lens distortion."""
    uv = np.asarray(uv, np.float64).reshape(-1, 1, 2)
    return cv2.undistortPoints(uv, cam.K, cam.dist, P=cam.K).reshape(-1, 2)


def distort_px(uv_und: np.ndarray, cam: CameraModel) -> np.ndarray:
    """Ideal pinhole pixels (N, 2) -> raw pixels: the inverse of undistort_px, OpenCV model
    (k1, k2, p1, p2, k3). With x = (u - cx) / fx, y = (v - cy) / fy and r^2 = x^2 + y^2:
        x_d = x (1 + k1 r^2 + k2 r^4 + k3 r^6) + 2 p1 x y + p2 (r^2 + 2 x^2)
        y_d = y (1 + k1 r^2 + k2 r^4 + k3 r^6) + p1 (r^2 + 2 y^2) + 2 p2 x y
    then back to pixels with K. Closed form in this direction (undistorting needs iterations)."""
    d = np.zeros(5)
    dd = np.ravel(cam.dist)[:5]
    d[:len(dd)] = dd
    k1, k2, p1, p2, k3 = d
    K = cam.K
    uv_und = np.asarray(uv_und, float).reshape(-1, 2)
    x = (uv_und[:, 0] - K[0, 2]) / K[0, 0]
    y = (uv_und[:, 1] - K[1, 2]) / K[1, 1]
    r2 = x * x + y * y
    radial = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
    xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return np.column_stack([K[0, 0] * xd + K[0, 2], K[1, 1] * yd + K[1, 2]])


def pose_from_corners(corners_undist: np.ndarray, cam: CameraModel, length: float, width: float,
                      nose_height: float) -> TablePose:
    """Table pose from the 4 nose corners C0..C3 (undistorted pixels).

    The corners are the intersections of the cushion-nose lines, so they lie at z = nose_height,
    not on the cloth. solvePnP with the planar IPPE solver finds R, t such that
    X_cam = R X_table + t, by minimising the reprojection error of the 4 points."""
    obj = np.array([[0, 0, nose_height], [length, 0, nose_height],
                    [length, width, nose_height], [0, width, nose_height]], float)
    ok, rvec, tvec = cv2.solvePnP(obj, np.asarray(corners_undist, float), cam.K, None,
                                  flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        raise ValueError("solvePnP failed")
    return TablePose(R=cv2.Rodrigues(rvec)[0], t=tvec.ravel(), length=length, width=width)


def camera_centre(pose: TablePose) -> np.ndarray:
    """Camera centre in table coordinates: C = -R^T t (the point where X_cam = 0)."""
    return -pose.R.T @ pose.t


def homography_at_height(cam: CameraModel, pose: TablePose, z: float) -> np.ndarray:
    """H_z: table (x, y, 1) at height z  ->  undistorted pixel (u, v, 1).

    X_cam = R (x, y, z)^T + t = r1 x + r2 y + (z r3 + t), so on the plane at height z the
    projection K X_cam is the 3x3 matrix K [r1  r2  z r3 + t] applied to (x, y, 1)."""
    R, t = pose.R, pose.t
    return cam.K @ np.column_stack([R[:, 0], R[:, 1], z * R[:, 2] + t])


def pixel_to_table(uv: np.ndarray, cam: CameraModel, pose: TablePose, z: float) -> np.ndarray:
    """(N, 2) raw pixels -> (N, 2) table coordinates (m) on the plane at height z.
    Steps: undistort the points (cv2.undistortPoints with P=K), then apply H_z^-1."""
    return apply_homography(np.linalg.inv(homography_at_height(cam, pose, z)), undistort_px(uv, cam))


def table_to_pixel(xy: np.ndarray, cam: CameraModel, pose: TablePose, z: float) -> np.ndarray:
    """(N, 2) table coordinates (m) at height z -> (N, 2) raw pixels (with distortion re-applied)."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    X = np.column_stack([xy, np.full(len(xy), z)])
    p, _ = cv2.projectPoints(X, cv2.Rodrigues(pose.R)[0], pose.t, cam.K, cam.dist)
    return p.reshape(-1, 2)


def ball_radius_px(uv: np.ndarray, cam: CameraModel, pose: TablePose, r_ball: float) -> np.ndarray:
    """Expected apparent ball radius in pixels at each image position (for the detector's size filter).

    Back-project the pixel to the ball-centre plane z = r_ball, take the distance d from the
    camera centre. The sphere subtends a half-angle a with sin a = r / d, so its image radius is
    about f tan a = f r / sqrt(d^2 - r^2) (exact on the optical axis, a little larger off-axis,
    where a sphere images as an ellipse)."""
    X = pixel_to_table(uv, cam, pose, r_ball)
    X = np.column_stack([X, np.full(len(X), r_ball)])
    d = np.linalg.norm(X - camera_centre(pose), axis=1)
    f = 0.5 * (cam.K[0, 0] + cam.K[1, 1])
    return f * r_ball / np.sqrt(d**2 - r_ball**2)


def table_mask(cam: CameraModel, pose: TablePose, shape: tuple[int, int], z: float = 0.0,
               margin: float = 0.0) -> np.ndarray:
    """Boolean mask (H, W) of the playing surface in the raw image.

    The rectangle [margin, L - margin] x [margin, W - margin] at height z is sampled densely
    along its edges and projected with distortion (edges are slightly curved in the raw image),
    then filled."""
    L, W = pose.length, pose.width
    s = np.linspace(0, 1, 50)[:, None]
    a, b = margin, margin
    A, B = L - margin, W - margin
    poly = np.vstack([np.hstack([a + s * (A - a), np.full_like(s, b)]),
                      np.hstack([np.full_like(s, A), b + s * (B - b)]),
                      np.hstack([A - s * (A - a), np.full_like(s, B)]),
                      np.hstack([np.full_like(s, a), B - s * (B - b)])])
    px = table_to_pixel(poly, cam, pose, z)
    mask = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.round(px).astype(np.int32)], 1)
    return mask.astype(bool)
