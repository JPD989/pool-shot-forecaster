"""The whole chain on one or more videos of a camera session, in one command (pool.pipeline):

    activity -> detect -> track -> shots -> forecast

  python scripts/run_pipeline.py <video> [<video> ...] --pose <pose.json> [--camera <camera.json>]
         [--empty <empty-table video>] [--stages activity,detect,track,shots,forecast] [--workers 6]

The detection uses the ball CNN (pool.cnn) when its weights are there (data/models/cnn_finetuned_data5.pt):
it replaces most full colour searches (faster) and gives every detection a ball_score, used to drop hand / cue
tracks. --no-cnn switches it off (torch is then not needed). --hybrid adds the black ball found by background
subtraction against the empty table (pool.fusion).

The tracker runs with its clutter guards (pipeline.tracker_params), the shots are split from balls at rest
(pipeline.shot_params), and the forecasts use simulation.Physics() on our table with its pockets.

Every stage writes its result into outputs/<session>/<recording>/ and is skipped when that result exists, so
the same command resumes an interrupted run (the detection resumes per chunk of 600 frames). --force redoes
everything.

Before the first run of a new session:
  * data/sessions.csv has a row for the session (its `rotation` and `cushion_profile`; `raw_folder` if the raw
    folder name is not the session name);
  * the camera file exists for the video mode (scripts/calibrate_camera.py writes
    data/calib/<session>_<video>_camera.json; default: data/calib/2026-11-06_redyellow_handheld_camera.json,
    the ultra-wide 4K60 calibration);
  * the pose exists, or pass --empty <empty-table video> and it is fitted and saved at --pose.
With --stages track,shots,forecast the video file is not read (its path only names the session and the
recording, hence the output folder): a folder of cached detections (shot_f<a>-<b>_table_xy.csv, or .csv.gz,
and activity_segments.csv) is enough, e.g. the demo run of data/demo/validation_run (see README.txt).

Examples
  # a new session, every shot video:
  python scripts/run_pipeline.py data/raw/<session>/shot_*.mp4 --pose data/calib/<session>_layout_001_pose.json \
      --empty data/raw/<session>/layout_001.mp4 --camera data/calib/<session>_camera.json
  # two stretches of a clip only, into a scratch output folder:
  python scripts/run_pipeline.py "data/raw/10 Nov tripod/10 Nov tripod/20261110_124557_3.mp4" \
      --pose data/calib/2026-11-10_redyellow_tripod_20261110_124557_4_pose.json \
      --ranges 420-2820,6790-7330 --out-root outputs/_scratch
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pool import pipeline as pl
from pool.io import ROOT


def parse_ranges(text: str | None):
    if not text:
        return None
    out = []
    for part in text.split(","):
        a, b = part.split("-")
        out.append((int(a), int(b)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="*")
    ap.add_argument("--pose", help="session pose JSON (fitted from --empty if it does not exist)")
    ap.add_argument("--camera", default=str(pl.DEFAULT_CAMERA),
                    help="camera model JSON of the video mode (default: the ultra-wide 4K60 calibration)")
    ap.add_argument("--empty", help="empty-table video of the session (to fit the pose if missing)")
    ap.add_argument("--stages", default=",".join(pl.STAGES), help="stages to run (default: all five, in order)")
    ap.add_argument("--workers", type=int, default=6, help="processes for the activity scan and the detection")
    ap.add_argument("--force", action="store_true", help="redo the stages even if their outputs exist")
    ap.add_argument("--out-root", default=str(ROOT / "outputs"), help="output root (default outputs/)")
    ap.add_argument("--ranges", help="only these frames, e.g. 420-2820,6790-7330 (intersected with the segments)")
    ap.add_argument("--frames", default=",".join(map(str, pl.FORECAST_FRAMES)), help="forecast after N frames")
    ap.add_argument("--methods", default="strike,state", help="strike (A) and/or state (B)")
    ap.add_argument("--no-cnn", action="store_true", help="colour detector only (no torch needed)")
    ap.add_argument("--hybrid", action="store_true",
                    help="hybrid detector (pool.fusion): adds the black ball found by background subtraction "
                         "against the empty table and the balls in CNN boxes that the colour detector missed")
    ap.add_argument("--in-order", action="store_true", help="no seeking (variable-frame-rate videos)")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)          # progress lines reach a log file at once

    if not args.videos or not args.pose:
        ap.error("give the videos and --pose")
    stages = tuple(s.strip() for s in args.stages.split(",") if s.strip())
    unknown = set(stages) - set(pl.STAGES)
    if unknown:
        ap.error(f"unknown stages {sorted(unknown)}; choose from {pl.STAGES}")
    cnn = None if args.no_cnn else (pl.DEFAULT_CNN if pl.DEFAULT_CNN.exists() else None)
    if cnn is not None:
        print(f"ball CNN: {cnn}")
    rc = pl.RunConfig(pose=Path(args.pose), camera=Path(args.camera), empty=Path(args.empty) if args.empty else None,
                      stages=stages, workers=args.workers, force=args.force, out_root=Path(args.out_root),
                      ranges=parse_ranges(args.ranges), forecast_frames=tuple(int(n) for n in args.frames.split(",")),
                      methods=tuple(m.strip() for m in args.methods.split(",")), in_order=args.in_order, cnn=cnn,
                      hybrid=args.hybrid)
    try:
        summary = pl.run(args.videos, rc)
    except pl.PipelineError as e:
        sys.exit(f"error: {e}")
    pl.print_summary(summary)


if __name__ == "__main__":
    main()
