"""Camera calibration (K + lens distortion) from a checkerboard video.
Command-line tool: scripts/calibrate_camera.py.

Course: week 4, calibration with a known planar object + non-linear minimisation of the reprojection
error (Zhang's method, as in cv2.calibrateCamera). Model: pinhole p ~ K [R | t] X, then radial
(k1, k2, k3) and tangential (p1, p2) distortion.

heldout_errors (reprojection error on frames left out of the fit) and plumb_line_rms (straightness of
the undistorted cushion edges) are the two tests used to choose the distortion model.
"""
from __future__ import annotations

import cv2
import numpy as np

from pool import geometry as g


def board_points(pattern: tuple[int, int], square: float) -> np.ndarray:
    """Board corners in the board frame (metres), z = 0, row by row like findChessboardCorners."""
    obj = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    obj[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * square
    return obj


def scan(video, pattern: tuple[int, int], step: int, verbose: bool = True) -> dict:
    """Every `step`-th frame: find the inner corners (findChessboardCornersSB on a half-size image,
    then cornerSubPix at full size) and measure the sharpness (variance of the Laplacian on the board)."""
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames, corners, sharp = [], [], []
    size = None
    for f in range(n):
        if not cap.grab():
            break
        if f % step:
            continue
        ok, img = cap.retrieve()
        if not ok:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        size = gray.shape[::-1]
        half = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        found, c = cv2.findChessboardCornersSB(half, pattern, cv2.CALIB_CB_NORMALIZE_IMAGE)
        if not found:
            continue
        # Half-size pixel centre i maps to full-size 2i + 0.5 (each half pixel covers 2 full ones).
        c = c.reshape(-1, 1, 2) * 2 + 0.5
        c = cv2.cornerSubPix(gray, c.astype(np.float32), (7, 7), (-1, -1),
                             (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.01))
        x0, y0 = np.floor(c.reshape(-1, 2).min(0)).astype(int)
        x1, y1 = np.ceil(c.reshape(-1, 2).max(0)).astype(int)
        roi = gray[max(y0, 0):y1, max(x0, 0):x1]
        frames.append(f)
        corners.append(c.reshape(-1, 2))
        sharp.append(cv2.Laplacian(roi, cv2.CV_64F).var())
        if verbose and len(frames) % 20 == 0:
            print(f"  frame {f}/{n}: {len(frames)} boards found")
    return {"frames": np.array(frames), "corners": np.array(corners), "sharpness": np.array(sharp),
            "image_size": np.array(size)}


def view_features(c: np.ndarray, size) -> np.ndarray:
    """Per-view descriptors for diversity: board centre (normalised), size, and a tilt proxy
    (ratio of opposite edge lengths, which differs from 1 when the board is seen at an angle)."""
    w, h = size
    gr = c.reshape(6, 9, 2)
    centre = c.mean(0) / [w, h]
    scale = np.sqrt(cv2.contourArea(np.float32([gr[0, 0], gr[0, -1], gr[-1, -1], gr[-1, 0]])) / (w * h))
    top, bot = np.linalg.norm(gr[0, -1] - gr[0, 0]), np.linalg.norm(gr[-1, -1] - gr[-1, 0])
    left, right = np.linalg.norm(gr[-1, 0] - gr[0, 0]), np.linalg.norm(gr[-1, -1] - gr[0, -1])
    return np.array([*centre, 3 * scale, np.log(top / bot), np.log(left / right)])


def select(data: dict, n_max: int) -> np.ndarray:
    """Drop blurry views (sharpness < half the median), then farthest-point sampling on the view
    features, starting from the sharpest view, so that near-duplicate frames don't dominate."""
    sharp = data["sharpness"]
    ok = np.flatnonzero(sharp >= 0.5 * np.median(sharp))
    feats = np.array([view_features(data["corners"][i], data["image_size"]) for i in ok])
    feats = (feats - feats.mean(0)) / (feats.std(0) + 1e-9)
    chosen = [int(np.argmax(sharp[ok]))]
    dist = np.linalg.norm(feats - feats[chosen[0]], axis=1)
    while len(chosen) < min(n_max, len(ok)):
        k = int(np.argmax(dist))
        chosen.append(k)
        dist = np.minimum(dist, np.linalg.norm(feats - feats[k], axis=1))
    return ok[np.array(chosen)]


# Distortion models. With boards mostly near the image centre, k2, k3 and the tangential terms are
# poorly constrained: they fit the board equally well but extrapolate wildly at the edges. The
# plumb-line test on the cushion edges picked "k1".
MODELS = {
    "k1": cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST,
    "k1k2": cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST,
    "k1k2p": cv2.CALIB_FIX_K3,
    "full": 0,
}
PARAM_NAMES = ["fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3"]


def calibrate(obj: np.ndarray, imgpts: list, size, flags: int = 0) -> dict:
    """cv2.calibrateCameraExtended: Levenberg-Marquardt on the total reprojection error, with the
    standard deviation of every parameter and the RMS error of every view."""
    rms, K, dist, rvecs, tvecs, std_in, _, per_view = cv2.calibrateCameraExtended(
        [obj] * len(imgpts), imgpts, tuple(int(s) for s in size), None, None, flags=flags)
    return {"rms": rms, "K": K, "dist": dist.ravel(), "rvecs": rvecs, "tvecs": tvecs,
            "std": std_in.ravel(), "per_view": per_view.ravel()}


def calibrate_with_rejection(data: dict, obj: np.ndarray, idx: np.ndarray, flags: int,
                             factor: float = 2.5) -> tuple[dict, np.ndarray]:
    """Calibrate on views idx, drop views whose error exceeds factor x median, recalibrate."""
    size = tuple(int(s) for s in data["image_size"])
    res = calibrate(obj, [data["corners"][i].astype(np.float32) for i in idx], size, flags)
    keep = res["per_view"] < factor * np.median(res["per_view"])
    if not keep.all():
        idx = idx[keep]
        res = calibrate(obj, [data["corners"][i].astype(np.float32) for i in idx], size, flags)
    return res, idx


def heldout_errors(data: dict, obj: np.ndarray, used: np.ndarray, K, dist) -> np.ndarray:
    """Reprojection RMS (px) on sharp views NOT used in the fit: solvePnP gives each board's pose
    with K and dist fixed, so the error measures how well the model generalises."""
    sharp_ok = np.flatnonzero(data["sharpness"] >= 0.5 * np.median(data["sharpness"]))
    errs = []
    for i in np.setdiff1d(sharp_ok, used):
        c = data["corners"][i].astype(np.float32)
        _, rv, tv = cv2.solvePnP(obj, c, K, dist)
        pr, _ = cv2.projectPoints(obj, rv, tv, K, dist)
        errs.append(np.sqrt(((pr.reshape(-1, 2) - c) ** 2).sum(1).mean()))
    return np.array(errs)


def plumb_line_rms(edge_pts_raw: np.ndarray, cam: g.CameraModel, threshold: float = 3.0) -> dict:
    """Plumb-line test: a straight 3D line (a cushion nose) must be straight after undistortion.
    Undistort the raw edge points with this camera model, RANSAC + TLS line, and report the
    inlier RMS and the bow (mean residual of the middle third minus that of the two outer thirds;
    a non-zero bow = curvature left over by the distortion model)."""
    p = g.undistort_px(edge_pts_raw, cam)
    line, inl = g.fit_line_ransac(p, threshold=threshold)
    r = g.line_residuals(line, p)
    along = p @ np.array([-line[1], line[0]])
    t = (along - along.min()) / np.ptp(along)
    mid, outer = inl & (t > 1 / 3) & (t < 2 / 3), inl & ((t < 1 / 3) | (t > 2 / 3))
    return {"inliers": int(inl.sum()), "rms_px": float(np.sqrt(np.mean(r[inl] ** 2))),
            "bow_px": float(r[mid].mean() - r[outer].mean()) if mid.any() and outer.any() else float("nan")}
