"""Project files: the root folder, the table configuration, the sessions of data/sessions.csv, the output
folders, and the frame readers.

Outputs mirror the raw data, one folder per session and recording:

    data/raw/<session>/<recording>.<ext>  ->  outputs/<session>/<recording>/

Session metadata (data/sessions.csv) is looked up from a media path with session_of(): a raw file belongs to
the session whose `raw_folder` (path under data/raw, when the folder has another name) or whose name is its
parent folder. Per-session settings read from there:
  rotation         : none | ccw90 | cw90 | 180, how to turn the stored frames into the upright landscape
                     frame of the calibration (some phone videos are stored in portrait without a
                     rotation flag);
  cushion_profile  : low | high, which cushion-edge search table_fit uses (see table_fit.SNAP_PROFILES).
"""
from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
SESSIONS_CSV = ROOT / "data" / "sessions.csv"


def load_config() -> dict:
    """config/table.yaml, plus convenient fields: L, W, h_nose, R_obj, R_cue (metres) and `pocket_geometry`,
    the 6 pockets (list of pool.table.Pocket, from the `pockets` section)."""
    from pool.table import pockets_from_config
    cfg = yaml.safe_load((ROOT / "config" / "table.yaml").read_text())
    cfg["L"] = cfg["playing_area"]["length"]
    cfg["W"] = cfg["playing_area"]["width"]
    cfg["h_nose"] = cfg["cushion_nose_height"]
    cfg["R_obj"] = cfg["balls"]["red_yellow_set"]["object_ball_diameter"] / 2
    cfg["R_cue"] = cfg["balls"]["red_yellow_set"]["cue_ball_diameter"] / 2
    cfg["pocket_geometry"] = pockets_from_config(cfg)
    return cfg


@lru_cache(maxsize=1)
def _sessions() -> tuple[dict, ...]:
    with open(SESSIONS_CSV, newline="", encoding="utf-8") as f:
        return tuple(csv.DictReader(f))


def session_of(media: str | Path) -> dict | None:
    """The data/sessions.csv row of a raw photo or video, or None if its folder is not registered."""
    parent = Path(media).resolve().parent
    try:
        rel = parent.relative_to((ROOT / "data" / "raw").resolve()).as_posix()
    except ValueError:
        rel = parent.name
    for row in _sessions():
        if rel in (row["session"], row.get("raw_folder") or None):
            return row
    return None


def frame_rotation(media: str | Path) -> str:
    """Rotation to apply to the stored frames ('none' if the session is unknown or has none)."""
    row = session_of(media)
    return (row or {}).get("rotation") or "none"


def output_dir(media: str | Path) -> Path:
    """Output folder of a raw photo or video (created if needed). Uses the session name when the raw folder
    is registered in data/sessions.csv, so a folder with another name still lands in outputs/<session>/."""
    media = Path(media)
    row = session_of(media)
    out = ROOT / "outputs" / (row["session"] if row else media.parent.name) / media.stem
    out.mkdir(parents=True, exist_ok=True)
    return out


ROTATIONS = {"none": None, "ccw90": cv2.ROTATE_90_COUNTERCLOCKWISE, "cw90": cv2.ROTATE_90_CLOCKWISE,
             "180": cv2.ROTATE_180}


def upright(img: np.ndarray, video: str | Path, rotation: str | None = None) -> np.ndarray:
    """The frame in the upright landscape orientation of the calibration ("raw frame" of the interface).

    `rotation` defaults to the session's setting in data/sessions.csv (frame_rotation). A frame
    rotation is lossless (pixels are only moved), so this is equivalent to having filmed in landscape.
    Guard: a portrait frame with no rotation configured is an error, not a silent wrong calibration."""
    rot = rotation if rotation is not None else frame_rotation(video)
    if ROTATIONS[rot] is not None:
        img = cv2.rotate(img, ROTATIONS[rot])
    if img.shape[0] > img.shape[1]:
        raise ValueError(f"{video}: portrait frame {img.shape[1]}x{img.shape[0]}; set its session's `rotation` "
                         "in data/sessions.csv (the calibration is landscape)")
    return img


def read_frame(video: str | Path, frame: int, rotation: str | None = None) -> np.ndarray:
    """One frame of a video (raw, distorted, BGR, upright landscape: see upright()), by seeking.

    Caution: seeking is by time, using the average frame rate. On variable-frame-rate phone videos it returns a frame 3-5 frames EARLIER than asked (asking 315 gives true frame 310);
    on constant-frame-rate videos it is exact. Fine for looking at one image; when frame indices must be true (tracking,
    matching detections), read in order with iter_frames."""
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
    ok, img = cap.read()
    if not ok:
        raise ValueError(f"cannot read frame {frame} of {video}")
    return upright(img, video, rotation)


def iter_frames(video: str | Path, step: int = 1, start: int = 0, stop: int | None = None,
                rotation: str | None = None, with_time: bool = False):
    """Yield (frame_index, image) for frames start, start + step, ... by reading the video IN ORDER.
    Images are upright landscape (see upright()). with_time=True yields (frame_index, t_seconds, image), t from
    the video's own timestamps (phones drop a few frames, so frame / fps drifts).

    Why not cap.set(CAP_PROP_POS_FRAMES): phone videos store a full picture only about once per second
    and every other frame as a difference, so a seek decodes everything from the previous full picture
    (3-5 s per seek in 4K). cap.grab() decodes each frame once (~90 ms) and retrieve() converts only the
    frames we keep."""
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    stop = n if stop is None else min(stop, n)
    for f in range(stop):
        if not cap.grab():
            return
        if f >= start and (f - start) % step == 0:
            ok, img = cap.retrieve()
            if ok and with_time:
                yield f, cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0, upright(img, video, rotation)
            elif ok:
                yield f, upright(img, video, rotation)
