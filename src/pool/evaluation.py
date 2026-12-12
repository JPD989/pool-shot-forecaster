"""Geometry accuracy against tape-measured ball positions.

The ablation maps one detected ball centre (raw pixel) to the table three ways:
  naive H (raw)   : week-1 homography of the 4 raw nose corners, raw pixel (nose plane, distorted)
  + undistortion  : homography of the undistorted corners, undistorted pixel (still the nose plane)
  H_z (z = R)     : calibrated, height-aware: pixel_to_table(uv, cam, pose, z = R_ball)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from pool import geometry as g

METHODS = ["naive H (raw)", "+ undistortion", "H_z (z = R)"]


def ablation(uv: np.ndarray, fit: dict, cam: g.CameraModel, z: float, L: float, W: float) -> dict:
    """{method: (x, y) in m} for one raw-pixel centre; `fit` is a table_fit.fit_table result."""
    uv = np.asarray(uv, float).reshape(1, 2)
    H_und = g.homography_from_corners(fit["c_und"], L, W)
    return {
        METHODS[0]: g.apply_homography(np.linalg.inv(fit["H_raw"]), uv)[0],
        METHODS[1]: g.apply_homography(np.linalg.inv(H_und), g.undistort_px(uv, cam))[0],
        METHODS[2]: g.pixel_to_table(uv, cam, fit["pose"], z)[0],
    }


def summarise(per_frame: pd.DataFrame, truth: dict) -> pd.DataFrame:
    """per_frame: one row per (frame, ball, method) with columns x, y (m).
    Per method and ball: error = |median over frames - tape| (cm), dx, dy, and the spread = RMS
    distance of the per-frame estimates to their median (cm). Plus an 'RMS' row over the balls."""
    rows = []
    for (m, b), d in per_frame.groupby(["method", "ball"], sort=False):
        e = d[["x", "y"]].to_numpy()
        med = np.median(e, axis=0)
        err = med - truth[b]
        rows.append({"method": m, "ball": b, "n": len(e), "err_cm": 100 * np.linalg.norm(err),
                     "dx_cm": 100 * err[0], "dy_cm": 100 * err[1],
                     "spread_cm": 100 * np.sqrt(np.mean(np.sum((e - med) ** 2, axis=1)))})
    s = pd.DataFrame(rows)
    tot = [{"method": m, "ball": "RMS", "n": d.n.sum(), "err_cm": np.sqrt(np.mean(d.err_cm ** 2)),
            "dx_cm": d.dx_cm.mean(), "dy_cm": d.dy_cm.mean(), "spread_cm": d.spread_cm.mean()}
           for m, d in s.groupby("method", sort=False)]
    return pd.concat([s, pd.DataFrame(tot)], ignore_index=True)


def pivot_errors(summary: pd.DataFrame, value: str = "err_cm") -> pd.DataFrame:
    """Methods x balls table of one column of summarise()."""
    t = summary.pivot(index="method", columns="ball", values=value)
    balls = [b for b in summary.ball.unique() if b != "RMS"] + ["RMS"]
    return t.loc[[m for m in METHODS if m in t.index], balls]
