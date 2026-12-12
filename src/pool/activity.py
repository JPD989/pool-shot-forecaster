"""Where something moves on the table: the time segments of a long video worth running the detector on.
Used by pool.pipeline (stage `activity`).

A 45 min session is ~160,000 frames, but balls roll during only a fraction of it. Detecting only there is the
cheapest speed-up of all. The test must be much cheaper than the detector, and must never miss a slow ball.

Method (course: week 1 image operations, thresholding; frame differencing = the simplest background model)
  1. Every `step`-th frame (default 6, i.e. 10 samples per second at 60 fps), read IN ORDER through
     pool.io.upright (the session's rotation), downscaled by `scale` (default 1/8: 480 x 270 for 4K) with area
     averaging, which also averages the sensor and compression noise of 64 pixels away.
  2. Change between the sample at frame f and the one `lag_s` seconds earlier (default 0.5 s), inside the table
     mask (geometry.table_mask at the ball-centre height, so a ball resting against a cushion is inside):
        c(p) = max over the B, G, R channels of | I_f(p) - I_{f-lag}(p) - m |,
     m = the per-channel median of the difference over the mask, which removes a global brightness change
     (lamp flicker with a 1/1000 s shutter, auto exposure). The max over the colour channels, not a grey
     level, because a red ball on the blue cloth has almost the same grey value as the cloth but differs
     strongly in the R and B channels.
     n(f) = number of mask pixels with c(p) > `pixel_threshold` (default 25 levels).
  3. Why a lag of 0.5 s instead of consecutive frames: the slowest motion that matters is a ball about to
     stop. The tracker calls a ball "at rest" below v_rest = 5 cm/s, and at the far cushion 1 m is about
     550 px of the 4K frame, i.e. ~70 px at 1/8 scale. Between consecutive frames (1/60 s) a 5 cm/s ball moves
     0.06 px of the small image: invisible. Over 0.5 s it moves 2.5 cm = ~1.7 px, enough to change the pixels
     on both sides of the ball (a ball is ~3.5 px wide there, with a strong contrast to the cloth). A longer
     lag would see even slower balls but blurs the segment ends by the lag; 0.5 s is below the 1 s padding.
  4. Hysteresis: a sample is active when n >= `on_pixels`, and stays active until n < `off_pixels`. A sample
     at frame f compares f with f - lag, so it marks [f - lag, f] as moving.
  5. Segments = the moving frames, padded by `pad_s` (>= 1 s) before and after: the tracker needs every ball
     at rest >= 0.5 s before a strike (start positions) and >= 0.8 s after the last ball stops (0.5 s hold +
     0.3 s final positions, tracking.split_shots). Segments closer than `merge_gap_s` are merged.

The scan can be split into chunks read by parallel processes (`scan_activity(..., workers=)`): each worker
seeks ONCE to its chunk (minus the lag) and then reads in order. A seek can land a few frames off on phone
videos with a variable frame rate; for activity that does not matter (segments are padded by 60
frames), and the detector later reads its frames itself.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from pool import geometry as g
from pool.io import upright


@dataclass(frozen=True)
class ActivityParams:
    step: int = 6                  # sample every step-th frame (10 Hz at 60 fps)
    scale: float = 1 / 8           # downscale factor of the samples
    lag_s: float = 0.5             # compare each sample with the one lag_s earlier (see 3. above)
    pixel_threshold: float = 25.0  # colour change (levels, 0-255) for a small-image pixel to count as changed
    on_pixels: int = 4             # hysteresis: active when at least this many pixels changed ...
    off_pixels: int = 2            # ... and until fewer than this changed
    pad_s: float = 1.0             # padding of every segment, before and after
    merge_gap_s: float = 1.0       # merge segments separated by less than this


def small_mask(cam: g.CameraModel, pose: g.TablePose, shape, R_ball: float, scale: float) -> np.ndarray:
    """Table mask at the ball-centre height (playing area [0, L] x [0, W] at z = R), downscaled to the samples."""
    mask = g.table_mask(cam, pose, shape, z=R_ball, margin=0.0).astype(np.uint8)
    h, w = shape[:2]
    small = cv2.resize(mask, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    return small > 0


def shrink(img: np.ndarray, scale: float) -> np.ndarray:
    """Area-averaged downscale (each output pixel = mean of the input pixels it covers), as int16 for differences."""
    h, w = img.shape[:2]
    return cv2.resize(img, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA).astype(np.int16)


def changed_pixels(a: np.ndarray, b: np.ndarray, mask: np.ndarray, threshold: float) -> int:
    """n = number of mask pixels whose colour changed by more than `threshold` between the small images a and b,
    after removing the per-channel median change (a global brightness change). See 2. in the module doc."""
    diff = (a - b)[mask].astype(np.float32)                  # (n_mask, 3)
    diff -= np.median(diff, axis=0)
    return int((np.abs(diff).max(axis=1) > threshold).sum())


def _scan_chunk(job: dict) -> list[dict]:
    """One worker: samples of frames job['start'] .. job['stop'] - 1 (step job['step']), each compared with the
    sample `lag` frames earlier (read from before the chunk if needed). Returns one dict per sample."""
    cv2.setNumThreads(1)
    video, step, lag, start, stop = Path(job["video"]), job["step"], job["lag"], job["start"], job["stop"]
    mask, scale, thr = job["mask"], job["scale"], job["threshold"]
    first = max(0, start - lag)
    cap = cv2.VideoCapture(str(video))
    if first > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    history: dict[int, np.ndarray] = {}
    rows = []
    for f in range(first, stop):
        if not cap.grab():
            break
        if f % step:
            continue                                           # decoded but not converted: cheap
        ok, img = cap.retrieve()
        if not ok:
            continue
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        small = shrink(upright(img, video, job["rotation"]), scale)
        history[f] = small
        history.pop(f - lag - step, None)                      # keep only what the lag still needs
        if f >= start:
            prev = history.get(f - lag)
            n = changed_pixels(small, prev, mask, thr) if prev is not None else -1
            rows.append(dict(frame=f, t=t, changed=n))
    return rows


def scan_activity(video: str | Path, cam: g.CameraModel, pose: g.TablePose, R_ball: float,
                  params: ActivityParams = ActivityParams(), workers: int = 1, rotation: str | None = None,
                  start: int = 0, stop: int | None = None) -> pd.DataFrame:
    """Changed-pixel count n(f) of every step-th frame of a video: DataFrame frame, t, changed (-1 = no sample
    `lag` earlier, at the very start). Frames in [start, stop)."""
    from pool.io import frame_rotation
    video = Path(video)
    cap = cv2.VideoCapture(str(video))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    ok, img = cap.read()
    if not ok:
        raise ValueError(f"cannot read {video}")
    rotation = rotation or frame_rotation(video)
    shape = upright(img, video, rotation).shape
    stop = n_frames if stop is None else min(stop, n_frames)
    lag = params.step * max(1, int(round(params.lag_s * fps / params.step)))   # a multiple of step
    mask = small_mask(cam, pose, shape, R_ball, params.scale)
    first = start - start % params.step                         # samples on multiples of step
    edges = np.linspace(first, stop, max(1, workers) + 1).astype(int)
    edges = edges - edges % params.step
    edges[0], edges[-1] = first, stop
    jobs = [dict(video=str(video), start=int(a), stop=int(b), step=params.step, lag=lag, mask=mask,
                 scale=params.scale, threshold=params.pixel_threshold, rotation=rotation)
            for a, b in zip(edges[:-1], edges[1:]) if b > a]
    if len(jobs) == 1:
        parts = [_scan_chunk(jobs[0])]
    else:
        with Pool(len(jobs)) as pool:
            parts = pool.map(_scan_chunk, jobs)
    out = pd.DataFrame([r for part in parts for r in part], columns=["frame", "t", "changed"])
    out = out.drop_duplicates("frame").sort_values("frame").reset_index(drop=True)
    out.attrs.update(fps=fps, n_frames=n_frames, lag=lag, mask_pixels=int(mask.sum()))
    return out


def hysteresis(values: np.ndarray, on: float, off: float) -> np.ndarray:
    """Boolean state per sample: switches on when value >= on, back off when value < off (off <= on). Unlike a
    single threshold, a signal hovering around the threshold does not flicker on and off."""
    state, out = False, np.zeros(len(values), bool)
    for i, v in enumerate(values):
        state = v >= on if not state else v >= off
        out[i] = state
    return out


def segments_from_activity(samples: pd.DataFrame, fps: float, n_frames: int, lag: int,
                           params: ActivityParams = ActivityParams()) -> pd.DataFrame:
    """Moving segments of a video from scan_activity's samples: DataFrame segment, start, stop (frames, stop
    excluded), t_start, t_stop (s, from frame / fps), active_samples. Steps 4-5 of the module doc."""
    s = samples[samples.changed >= 0]
    active = hysteresis(s.changed.to_numpy(), params.on_pixels, params.off_pixels)
    pad = int(round(params.pad_s * fps))
    gap = int(round(params.merge_gap_s * fps))
    intervals = []                                             # each active sample: [f - lag - pad, f + pad]
    for f in s.frame.to_numpy()[active]:
        a, b = max(0, f - lag - pad), min(n_frames, f + pad + 1)
        if intervals and a <= intervals[-1][1] + gap:
            intervals[-1][1] = max(intervals[-1][1], b)
            intervals[-1][2] += 1
        else:
            intervals.append([a, b, 1])
    return pd.DataFrame([dict(segment=k, start=a, stop=b, t_start=a / fps, t_stop=b / fps, active_samples=n)
                         for k, (a, b, n) in enumerate(intervals)],
                        columns=["segment", "start", "stop", "t_start", "t_stop", "active_samples"])


def find_segments(video, cam, pose, R_ball, params: ActivityParams = ActivityParams(), workers: int = 1,
                  start: int = 0, stop: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """scan_activity + segments_from_activity. Returns (segments, samples)."""
    samples = scan_activity(video, cam, pose, R_ball, params, workers=workers, start=start, stop=stop)
    a = samples.attrs
    segs = segments_from_activity(samples, a["fps"], a["n_frames"], a["lag"], params)
    segs.attrs.update(a, params=asdict(params))
    return segs, samples
