"""Camera calibration (K + lens distortion) from a checkerboard video: one run per new session.
Library: pool.calibration.

Steps: scan the video (cached in data/calib/<session>_<video>_corners.npz) -> drop blurry views and
pick a diverse subset -> calibrate, drop outlier views, recalibrate -> held-out test -> save
data/calib/<session>_<video>_camera.json and a before/after figure in outputs/<session>/<video>/.

Usage:
  python scripts/calibrate_camera.py data/raw/2026-11-06_redyellow_handheld/checker_002.mp4
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml

from pool import calibration as cb
from pool.geometry import CameraModel
from pool.io import ROOT, output_dir, read_frame


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", help="checkerboard video (data/raw/<session>/<video>.mp4)")
    ap.add_argument("--step", type=int, default=3, help="scan every step-th frame")
    ap.add_argument("--n-views", type=int, default=40, help="views used for the fit (diverse subset)")
    ap.add_argument("--model", choices=list(cb.MODELS), default="k1", help="distortion model (calibration.MODELS)")
    ap.add_argument("--rescan", action="store_true", help="scan the video again instead of using the corner cache")
    ap.add_argument("--out", help="camera JSON path (default data/calib/<session>_<video>_camera.json)")
    args = ap.parse_args()

    video = Path(args.video)
    board = yaml.safe_load((ROOT / "config" / "table.yaml").read_text())["checkerboard"]
    pattern = tuple(board["inner_corners"])
    session = video.parent.name
    cache = ROOT / "data" / "calib" / f"{session}_{video.stem}_corners.npz"
    if cache.exists() and not args.rescan:
        data = dict(np.load(cache))
    else:
        print(f"Scanning {video} (every {args.step} frames)...")
        data = cb.scan(video, pattern, args.step)
        np.savez(cache, **data)
    size = tuple(int(s) for s in data["image_size"])
    print(f"{len(data['frames'])} frames with the full board, image size {size}")

    obj = cb.board_points(pattern, board["square_size"])
    res, idx = cb.calibrate_with_rejection(data, obj, cb.select(data, args.n_views), cb.MODELS[args.model])
    print(f"{len(idx)} views, RMS {res['rms']:.3f} px")
    K, d, s = res["K"], res["dist"], res["std"]
    for name, v, sd in zip(cb.PARAM_NAMES, [K[0, 0], K[1, 1], K[0, 2], K[1, 2], *d[:5]], s[:9]):
        print(f"  {name:<4} {v:12.5f} +/- {sd:.5f}")
    errs = cb.heldout_errors(data, obj, idx, K, d)
    print(f"Held-out views: {len(errs)}, reprojection RMS median {np.median(errs):.3f} px")
    allc = np.concatenate([data["corners"][i] for i in idx])
    r = np.linalg.norm((allc - [K[0, 2], K[1, 2]]) / K[0, 0], axis=1)
    r_corner = np.linalg.norm(np.array(size) / 2 / K[0, 0])
    print(f"Board corners reach normalised radius {r.max():.2f}; the image corner is at {r_corner:.2f}")

    out = Path(args.out) if args.out else ROOT / "data" / "calib" / f"{session}_{video.stem}_camera.json"
    CameraModel(K=K, dist=d, image_size=size).save(str(out), extra={
        "video": video.as_posix(), "frames": data["frames"][idx].tolist(), "rms_px": res["rms"],
        "model": args.model, "heldout_median_px": float(np.median(errs)),
        "std": dict(zip(cb.PARAM_NAMES, map(float, s[:9]))),
        "max_board_radius": float(r.max()), "image_corner_radius": float(r_corner)})
    print(f"Saved {out}")

    figs = output_dir(video)
    frame = read_frame(video, int(data["frames"][idx[0]]))
    und = cv2.undistort(frame, K, d)
    cv2.imwrite(str(figs / "calib_undistorted.jpg"),
                np.hstack([cv2.resize(frame, (1280, 720)), cv2.resize(und, (1280, 720))]))
    print(f"Figures in {figs}")


if __name__ == "__main__":
    main()
