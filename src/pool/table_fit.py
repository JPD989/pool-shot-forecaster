"""Automatic table fit on one frame: cloth mask -> rough cushion lines -> nose edges -> RANSAC lines
-> corners -> pose.
"""
from __future__ import annotations

import cv2
import numpy as np

from pool import geometry as g


def cloth_mask(img: np.ndarray) -> np.ndarray:
    """Blue-hue pixels. Low saturation threshold: lamp glare makes part of the cloth almost grey."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (9, 9), 0), cv2.COLOR_BGR2HSV)
    # Low value threshold so that dark ball shadows (still blue) count as cloth, not as ball.
    return cv2.inRange(hsv, (95, 12, 15), (135, 255, 255)) > 0


def cushion_segments(cloth: np.ndarray) -> dict | None:
    """Rough cushion lines: the 4 longest edges of the simplified convex hull of the cloth."""
    m = cv2.morphologyEx(cloth.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    contours, _ = cv2.findContours((lab == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(max(contours, key=cv2.contourArea))
    poly = cv2.approxPolyDP(hull, 0.01 * cv2.arcLength(hull, True), True).reshape(-1, 2).astype(float)
    if len(poly) < 4:
        return None
    edges = [(poly[i], poly[(i + 1) % len(poly)]) for i in range(len(poly))]

    def angle(e):
        d = e[1] - e[0]
        return np.degrees(np.arctan2(d[1], d[0]))

    # Merge neighbouring edges that are nearly collinear (a cushion split by a small bend of the
    # cloth outline near a pocket), until no pair differs by less than 10 degrees.
    merged = True
    while merged and len(edges) > 4:
        merged = False
        for i in range(len(edges)):
            j = (i + 1) % len(edges)
            da = abs((angle(edges[i]) - angle(edges[j]) + 180) % 360 - 180)
            if da < 10:
                edges[i] = (edges[i][0], edges[j][1])
                del edges[j]
                merged = True
                break
    if len(edges) < 4:
        return None
    longest = sorted(range(len(edges)), key=lambda i: -np.linalg.norm(edges[i][1] - edges[i][0]))[:4]
    longest = sorted(longest)                      # keep the order around the hull
    segs = [edges[i] for i in longest]
    mids = np.array([(a + b) / 2 for a, b in segs])
    order_y = np.argsort(mids[:, 1])
    far, near = order_y[0], order_y[-1]
    sides = [i for i in range(4) if i not in (far, near)]
    left, right = sorted(sides, key=lambda i: mids[i, 0])
    out = {}
    for name, i in (("y0", near), ("yW", far), ("x0", left), ("xL", right)):
        a, b = segs[i]
        if (name in ("y0", "yW") and a[0] > b[0]) or (name in ("x0", "xL") and a[1] < b[1]):
            a, b = b, a
        out[name] = (a, b)
    return out


# polarity, search window (px along the outward normal from the rough line), kept fraction of the
# edge (skip pockets). The rough lines come from the cloth outline, and the cushions are covered in
# the same blue cloth, so the outline is the BACK edge of the cushion (against the wood):
#   near cushion (face away from the camera): the nose is the cloth-bed / cushion-top edge, further
#     INWARD; it is weaker than the cushion/wood edge, so search inward only;
#   far and side cushions (face towards the camera): the nose is the dark-face / light-top edge,
#     a little inward of the outline, the only brightening step going outward.
SNAP = {
    "y0": (-1, (-90, -6), [(0.03, 0.44), (0.56, 0.97)]),
    "yW": (+1, (-40, 20), [(0.03, 0.44), (0.56, 0.97)]),
    "x0": (+1, (-40, 20), [(0.06, 0.94)]),
    "xL": (+1, (-40, 20), [(0.06, 0.94)]),
}

# High camera above the near cushion (tripod sessions; camera ~1.27 m above the cloth, ~1.16 m
# behind the near cushion). Going outward across the near cushion the profile now has two darkening steps:
# cloth bed -> cushion top (the NOSE) and, ~25 px further out, cushion -> wooden rail (stronger). The cloth
# outline lies between or on them depending on the frame, so "the strongest step" flipped between the two
# (27 px = 3 cm at the near corners). Fourth element = anchor_gap of geometry.snap_to_edge: find the rail
# step, then take the strongest step 8-35 px inward of it. Checked against the tape: nose 1.1 cm RMS,
# rail edge 2.3 cm.
SNAP_HIGH = dict(SNAP, y0=(-1, (-10, 50), [(0.03, 0.44), (0.56, 0.97)], (8, 35)))

SNAP_PROFILES = {"low": SNAP, "high": SNAP_HIGH}


def snap_profile(media) -> dict:
    """The cushion-search profile of a raw video's session (data/sessions.csv `cushion_profile`, default low)."""
    from pool.io import session_of
    return SNAP_PROFILES[((session_of(media) or {}).get("cushion_profile") or "low")]


def fit_table(img, cam, L, W, h, snap: dict | None = None):
    """Cushion lines -> corners -> pose. Returns a dict, or a string saying why it failed.
    `snap` = one of SNAP_PROFILES (default SNAP, the low-camera profile)."""
    snap = SNAP if snap is None else snap
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cloth = cloth_mask(img)
    rough = cushion_segments(cloth)
    if rough is None:
        return "no table"
    centre = np.mean([(a + b) / 2 for a, b in rough.values()], axis=0)
    raw_lines, und_lines, pts_all, inl_all, rms = {}, {}, {}, {}, {}
    for name, (a, b) in rough.items():
        pol, win, keep, *gap = snap[name]
        mid = (a + b) / 2
        pts = g.snap_to_edge(gray, a, b, mid + (mid - centre), pol, n_samples=80, keep=keep, window=win,
                             anchor_gap=gap[0] if gap else None)
        if len(pts) < 10:
            return "edge not found"
        raw_lines[name], _ = g.fit_line_ransac(pts, threshold=3.0)
        upts = g.undistort_px(pts, cam)
        und_lines[name], inl = g.fit_line_ransac(upts, threshold=3.0)
        if inl.sum() < 20:
            return "cushion line not clean"
        pts_all[name], inl_all[name] = pts, inl
        rms[name] = float(np.sqrt(np.mean(g.line_residuals(und_lines[name], upts[inl]) ** 2)))
    c_raw = g.corners_from_cushion_lines(raw_lines)
    c_und = g.corners_from_cushion_lines(und_lines)
    pose = g.pose_from_corners(c_und, cam, L, W, h)
    C = g.camera_centre(pose)
    if not 0.3 < C[2] < 3.0:
        return "implausible pose"
    return dict(cloth=cloth, raw_lines=raw_lines, und_lines=und_lines, pts=pts_all, inl=inl_all,
                rms=rms, c_raw=c_raw, c_und=c_und, pose=pose, C=C,
                H_raw=g.homography_from_corners(c_raw, L, W))


def session_fit(video, cam, L, W, h, snap: dict | None = None, step: int = 15,
                start: int = 0, stop: int | None = None) -> dict:
    """One pose for a whole camera session (fixed camera, e.g. the tripod), from many frames.

    fit_table on every `step`-th frame of `video` (best: a clip of the empty table), then the per-corner
    MEDIAN of the undistorted corners over the frames that fitted, then one solvePnP. The median ignores
    the frames where a hand or a cue spoils a cushion line. Small camera motions during later clips are
    left to stabilise.Registrar. Frames are read upright (io.iter_frames), snap defaults to the session's
    profile. Returns a fit_table-like dict (pose, c_und, c_raw, raw_lines, H_raw, C) plus n_used, n_tried,
    failures, frames and corner_mad_px (median absolute deviation of each corner over the frames, px)."""
    from pool.io import iter_frames
    snap = snap_profile(video) if snap is None else snap
    corners, frames, failures, n = [], [], {}, 0
    for f, img in iter_frames(video, step=step, start=start, stop=stop):
        n += 1
        fit = fit_table(img, cam, L, W, h, snap)
        if isinstance(fit, str):
            failures[fit] = failures.get(fit, 0) + 1
            continue
        corners.append(fit["c_und"])
        frames.append(f)
    if not corners:
        raise RuntimeError(f"cushion fit failed on all {n} frames tried: {failures}")
    corners = np.array(corners)
    c_und = np.median(corners, axis=0)
    c_raw = g.distort_px(c_und, cam)
    pose = g.pose_from_corners(c_und, cam, L, W, h)
    # nose lines through neighbouring corners, raw pixels (straight approximation, for figures only)
    hom = np.column_stack([c_raw, np.ones(4)])
    raw_lines = {name: np.cross(hom[i], hom[j]) for name, (i, j) in
                 {"y0": (0, 1), "xL": (1, 2), "yW": (2, 3), "x0": (3, 0)}.items()}
    return dict(pose=pose, c_und=c_und, c_raw=c_raw, raw_lines=raw_lines, C=g.camera_centre(pose),
                H_raw=g.homography_from_corners(c_raw, L, W), n_used=len(corners), n_tried=n,
                failures=failures, frames=frames,
                corner_mad_px=np.median(np.linalg.norm(corners - c_und, axis=2), axis=0))

