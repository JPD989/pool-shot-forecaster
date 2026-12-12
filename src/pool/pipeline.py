"""The whole chain in one call: video -> moving segments -> detections -> tracks -> shots -> forecast error.
Command line: scripts/run_pipeline.py.

Stages (each writes its files into the video's output folder and is SKIPPED when they already exist, so an
interrupted overnight run restarts where it stopped; force=True redoes them):
  1. activity  segments where something moves (pool.activity)          -> activity_segments.csv (+ _samples)
  2. detect    FastDetector on every frame of every segment, in parallel -> outputs/detections/<video>_f<a>-<b>.csv
               (resumable per chunk of frames: detect_parts/)               and shot_f<a>-<b>_table_xy.csv
  3. track     tracking.track_detections -> select_ball_tracks -> find_events, per segment
                                                                        -> shot_f<a>-<b>_tracks.csv, _events.csv
  4. shots     tracking.split_shots on every segment                    -> shots.csv (one row per strike)
  5. forecast  simulation.forecast_job, methods A and B, for every scored shot and every N
                                                                        -> forecast_vs_frames.csv (+ _summary),
                                                                           forecast_vs_events.csv (+ _summary),
                                                                           forecast_final_by_events.csv

The fast detector (FastDetector, below) is the reason the chain can run overnight. Measured on the reference
clip (session 2026-11-10_redyellow_tripod, clip `_3`, 4K): the colour detector takes ~5.2 s per frame; the
profile shows where:
    classify_lab (nearest colour shade of 1.6 million pixels, 5 KD-trees) ....... 2.8 s
    point-in-polygon test of the same pixels (`inside`, the same for every frame) . 0.75 s
    Lab conversion, smoothing, Sobel ............................................. 0.6 s
    components, Hough circles, the rest .......................................... 1 s
Speed-ups:
  1. session constants computed once (detection.SearchRegion) and pixels classified only where a ball can be
     (detection.detect(region=...)): identical detections, ~1.6x faster;
  2. a search window around each ball's predicted position (detection.detect(windows=...)): between two full
     searches only ~12 % of the crop's pixels are classified (measured). Full searches still run every
     `full_every` frames, and on any frame where a window search may have missed something (see FastDetector).
     Measured on the reference clip with 5-6 processes: 0.8-1.2 s per frame and process (2 s in a stretch where
     the players' hands are over the table) against 7.8 s for the original detector; ball centres 0.06 mm RMS
     from the full search, same ball tracks and events.
  3. (optional) the ball CNN (pool.cnn) instead of most full colour searches: the CNN on the
     search crop costs ~0.16 s per frame against ~3.3 s, and its boxes say where to run the colour detector.
     It also gives every detection a ball_score, and tracks the CNN does not see as balls (the player's hand,
     the cue) are dropped from the ball tracks (cnn_ball_tracks, used by stage_track).
"""
from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import dataclass, replace
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from pool import detection as det
from pool import geometry as g
from pool.io import ROOT, load_config, read_frame, session_of, upright
from pool.types import DETECTION_CSV_COLUMNS

DEFAULT_CAMERA = ROOT / "data/calib/2026-11-06_redyellow_handheld_camera.json"
DEFAULT_SAMPLES = ROOT / "data/samples"
DEFAULT_CNN = ROOT / "data/models/cnn_finetuned_data5.pt"      # pool.cnn's weights (see pool.cnn)
FORECAST_FRAMES = (2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192)
STAGES = ("activity", "detect", "track", "shots", "forecast")
METHOD_NAMES = {"strike": "A: from the strike", "state": "B: from the tracked state"}


# ------------------------------------------------------------------------------------------------
# 1. The fast detector: the colour detector, run in windows around the balls
# ------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class FastParams:
    """Window search settings. Distances in pixels of the raw 4K frame; r = the ball's image radius (~14-20 px)."""
    full_every: int = 30           # a full search at least every 30 frames (0.5 s): catches new balls, hands
    warmup: int = 5                # full searches on the first frames: balls the detector misses on one frame
                                   # (touching balls: ~half of the frames) are collected before windows start
    window_radii: float = 3.0      # window half-size = window_radii r + |predicted motion per frame| + margin_px
    margin_px: float = 6.0
    border_radii: float = 1.5      # a detection closer than this many r to a window edge -> full search
    change_level: int = 30         # a window pixel "changed" if a colour channel moved by more than this ...
    change_frac: float = 0.02      # ... and a window "changed" if more than this fraction of its pixels did
    moving_px: float = 2.0         # a ball faster than this (px / frame) counts as moving
    keep_missed: int = 60          # frames a resting ball keeps its window while not detected (1 s)
    keep_moving: int = 10          # frames a moving ball keeps its (extrapolated) window while not detected
    reach_radii: float = 6.0       # matching gate after a search (see FastDetector._update)
    change_scale: float = 0.25     # change windows: consecutive frames compared at this scale ...
    change_min_px: int = 2         # ... blobs of at least this many changed (small) pixels get a window,
    change_max_px: int = 400       # ... unless larger than this (a hand, an arm, the cue: ~10 ball areas)
    # only with a CNN (FastDetector(cnn=...)); without one these are not used
    cnn_full: int = 1              # full COLOUR searches at the start of a job (they also give the cloth model);
                                   # every other warm-up / periodic / 'ball lost' / 'window edge' full search
                                   # becomes a CNN-guided window search (FastDetector._cnn_search)
    cnn_crop_radii: float = 4.0    # a new object found between CNN frames is scored at once by the CNN on a
                                   # square of half-size cnn_crop_radii r around it (a few ms)
    reuse_still: bool = True       # (with a CNN) a resting ball whose window has not changed since it was last
    reuse_max_px: int = 20         # measured (at most reuse_max_px pixels with a channel moving by more than
    reuse_max_frames: int = 30     # change_level, measurement at most reuse_max_frames old) is not searched again:
                                   # its last detection is repeated (FastDetector._still)


@dataclass
class _Ball:
    """A ball (or anything the detector reported) followed between frames, in raw pixels."""
    u: float
    v: float
    r: float
    du: float = 0.0                # motion per frame (px)
    dv: float = 0.0
    frame: int = 0                 # last frame it was detected on
    missed: int = 0                # frames since then
    ball_score: float = float("nan")   # CNN score of the box containing it at the last CNN frame (0 = no box;
                                       # nan = not seen by the CNN yet, or no CNN)
    last: object = None                # its last Detection (with a CNN: repeated while it rests, see _still)
    ref: object = None                 # (window box, image patch, frame) of its last real measurement at rest

    def predicted(self, frame: int) -> np.ndarray:
        n = frame - self.frame
        return np.array([self.u + self.du * n, self.v + self.dv * n])

    @property
    def speed(self) -> float:
        return float(np.hypot(self.du, self.dv))


def _overlap(a, b) -> bool:
    """Do the boxes (x0, y0, x1, y1) a and b overlap?"""
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _inside(a, b) -> bool:
    """Is box a inside box b?"""
    return b[0] <= a[0] and b[1] <= a[1] and a[2] <= b[2] and a[3] <= b[3]


class FastDetector:
    """detection.detect, made fast by searching only around where the balls are expected.

    Every frame is processed in order. A FULL search (the whole table, detection.detect(region=...)) runs on the
    first `warmup` frames, then every `full_every` frames, and on any frame where the window search may have
    missed something. In between, a WINDOW search, on
      * one square per ball known from the previous frames, centred on its constant-velocity prediction (last
        position + motion per frame x frames elapsed, in pixels: over one frame the perspective change of the
        velocity is negligible), of half-size window_radii r + |predicted motion| + margin_px;
      * one CHANGE window around every blob of pixels that changed since the previous frame (consecutive frames
        compared at 1/4 scale inside the search region, padded by window_radii r) and is not already inside a
        ball's square: a ball that reappears after the detector lost it (e.g. along the near cushion), a ball
        rolled in by hand. Blobs larger than ~10 balls (hands, arms, the cue) get no window (see _change_windows).
    Inside a window the detector does exactly what a full search does (same pixels, same filters, same
    thresholds); the only difference is the cloth colour model, taken from the last full search instead of
    re-fitted by k-means on this frame (the cloth does not change colour in 0.5 s).

    A window search is replaced by a full search of the same frame when
      * a ball is not found, no (small) change blob touches its square, and either it was detected on the
        previous frame while moving, or its square changed since the previous frame. At a strike, a collision or
        a cushion the velocity changes within a frame and the ball can leave its square; it is then normally
        inside a change window, since it moved, except when it moves next to a hand or the cue (a large blob,
        no window): then its square changes and the frame gets a full search. This also holds for a resting
        ball that was already missed (hidden by the cue while the player aims, then struck). A ball at rest
        that the detector simply misses, as happens to balls touching each other, leaves its square unchanged:
        no full search. If the full search misses the ball too, a moving ball's square keeps
        following the prediction for keep_moving frames, a resting ball's stays in place for keep_missed frames;
      * a detection lies within border_radii r of a window edge (the ball may be leaving the window, and its
        outline is cut by the edge).
    So a ball the window search misses normally costs one full search, not a missed detection.

    With a CNN (cnn = a callable (img, crop box) -> (N, 5) ball boxes [x0, y0, x1, y1, score] in raw pixels,
    e.g. pool.cnn.BallCNN):
      * only the first cnn_full frames of a job get a full COLOUR search (it also gives the cloth model). Every
        other full search above (warm-up, periodic, ball lost, window edge) is replaced by a CNN-GUIDED search:
        the CNN on the search crop (~0.16 s per 4K frame, one thread, against ~3.3 s for the colour search),
        then the colour detector in windows around the CNN boxes, the known balls and the change blobs. The
        colour detector still gives the class and the centre of every ball; the CNN only says where to look.
        Measured on 60 reference frames (hand-checked): the CNN boxes contain 246/246 real ball detections,
        including touching balls, and 1/65 of the hand / cue / pocket false detections.
      * every followed ball carries `ball_score`: the score of the CNN box containing it at the last CNN frame
        (0 if none). An object first found between CNN frames (in a change window) is scored at once by the CNN
        on a small square around it (_score_new). Objects scored 0 (the player's hand and arm, the cue, pocket
        shadows) are NOT followed: without this their windows (moving, extrapolated: up to ~1000 px wide)
        were most of the pixels searched while a player is at the table. Their detections of the frame are still
        returned, with score 0. The scores of the detections of the last frame are in self.ball_scores (same
        order); pipeline.cnn_ball_tracks uses them to drop hand tracks.
    Without a CNN the detector is exactly as described above (ball_scores is then all nan).
    """

    def __init__(self, cam: g.CameraModel, pose: g.TablePose, model: det.ColourModel, R_obj: float, R_cue: float,
                 shape, params: FastParams = FastParams(), cnn=None):
        self.cam, self.pose, self.model, self.R_obj, self.R_cue, self.p = cam, pose, model, R_obj, R_cue, params
        self.cnn = cnn
        self.ball_scores = np.zeros(0)
        self.last_boxes = None          # CNN boxes (N, 5) of the whole search crop if the CNN ran on it for the
                                        # current frame, else None (read by pool.fusion in the hybrid mode)
        self.region = det.search_region(cam, pose, R_obj, shape)
        # exact lookup of the colour classification (detection.ShadeLUT: same detections, ~2x faster pixels)
        self.lut = det.shade_lut(model) if model is not None else None
        self.cloth = None
        self.balls: list[_Ball] = []
        self.last_full = -10 ** 9
        self.last_cloth = -10 ** 9
        self._reused = set()            # ids of the Detections repeated by _still on the current frame
        self.prev_img = None
        self.prev_small = None
        x0, y0, x1, y1 = self.region.box
        s = params.change_scale
        self.small_roi = cv2.resize(self.region.roi.astype(np.uint8), None, fx=s, fy=s,
                                    interpolation=cv2.INTER_NEAREST).astype(bool)
        corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)  # largest expected radius: near side
        self.r_max = float(np.max(det.expected_radius(corners, cam, pose, R_obj)))
        self.stats = Counter()          # number of window searches and of full searches, by reason
        self.n_frames = 0

    # -- the two kinds of search
    def _timed(self, what: str, fn, *args, **kwargs):
        """fn(*args, **kwargs), its run time added to stats['s: ' + what] (seconds, for the speed report)."""
        t0 = time.perf_counter()
        out = fn(*args, **kwargs)
        self.stats["s: " + what] += time.perf_counter() - t0
        return out

    def _full(self, img, frame, t):
        dets, _, debug = self._timed("full colour search", det.detect, img, self.cam, self.pose, self.model,
                                     self.R_obj, self.R_cue, frame=frame, t=t, region=self.region, lut=self.lut)
        if debug["cloth"] is not None:
            self.cloth, self.last_cloth = debug["cloth"], frame
        self.last_full = frame
        return dets

    def _change_windows(self, img) -> list:
        """Boxes (raw px) around the blobs of change between this frame and the previous one: max over the colour
        channels of |difference| > change_level at change_scale, inside the search region, blobs of
        change_min_px to change_max_px pixels, each padded by window_radii r_max (r_max = largest ball radius on
        the table). Larger blobs (the players' hands and arms, the cue) get no window: searching them would cost
        almost a full search on every frame while they move; a ball lost under them is caught by the 'ball lost'
        rule (full search), and new things there by the periodic full search.
        Returns [(blob box, padded window box), ...]."""
        x0, y0, x1, y1 = self.region.box
        s = self.p.change_scale
        small = cv2.resize(img[y0:y1, x0:x1], None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        prev, self.prev_small = self.prev_small, small
        if prev is None or prev.shape != small.shape:
            return []
        changed = (cv2.absdiff(small, prev).max(axis=2) > self.p.change_level) & self.small_roi
        n, _, stats, _ = cv2.connectedComponentsWithStats(changed.astype(np.uint8), connectivity=8)
        pad = self.p.window_radii * self.r_max
        boxes = []
        for bx, by, bw, bh, area in stats[1:]:
            if self.p.change_min_px <= area <= self.p.change_max_px:
                blob = (x0 + bx / s, y0 + by / s, x0 + (bx + bw) / s, y0 + (by + bh) / s)
                boxes.append((blob, (blob[0] - pad, blob[1] - pad, blob[2] + pad, blob[3] + pad)))
        return boxes

    def _window_box(self, ball: _Ball, frame: int):
        p = self.p
        (u, v), n = ball.predicted(frame), frame - ball.frame
        half = p.window_radii * ball.r + ball.speed * n + p.margin_px
        return (u - half, v - half, u + half + 1, v + half + 1)

    def _tiles(self, boxes):
        """The windows clipped to the search crop and merged where they overlap (as detect() does)."""
        x0, y0, x1, y1 = self.region.box
        clipped = [(max(x0, int(a)), max(y0, int(b)), min(x1, int(c)), min(y1, int(d))) for a, b, c, d in boxes]
        return det.merge_boxes([bx for bx in clipped if bx[2] > bx[0] and bx[3] > bx[1]])

    def _near_cut_edge(self, d, tiles) -> bool:
        """Is detection d within border_radii r of an edge of its tile that is not an edge of the search crop?"""
        X0, Y0, X1, Y1 = self.region.box
        m = self.p.border_radii * d.r_px
        for a, b, c, e in tiles:
            if a <= d.u < c and b <= d.v < e:
                return ((a > X0 and d.u - a < m) or (c < X1 and c - d.u < m)
                        or (b > Y0 and d.v - b < m) or (e < Y1 and e - d.v < m))
        return True                                            # outside every tile: should not happen

    def _changed(self, img, box) -> bool:
        """Did the window's pixels change since the previous frame (fraction of pixels with a channel moving by
        more than change_level)?"""
        if self.prev_img is None:
            return True
        h, w = img.shape[:2]
        a, b = max(0, int(box[0])), max(0, int(box[1]))
        c, e = min(w, int(box[2])), min(h, int(box[3]))
        if c <= a or e <= b:
            return False
        diff = cv2.absdiff(img[b:e, a:c], self.prev_img[b:e, a:c]).max(axis=2)
        return float((diff > self.p.change_level).mean()) > self.p.change_frac

    # -- bookkeeping
    @staticmethod
    def _associate(balls: list[_Ball], dets, frame: int, gates) -> dict:
        """Greedy nearest-neighbour matching of balls (predicted positions) to detections, within each ball's gate.
        Returns {ball index: detection index}."""
        pairs = []
        for i, b in enumerate(balls):
            p = b.predicted(frame)
            for j, d in enumerate(dets):
                dist = float(np.hypot(d.u - p[0], d.v - p[1]))
                if dist < gates[i]:
                    pairs.append((dist, i, j))
        out, used = {}, set()
        for _, i, j in sorted(pairs):
            if i not in out and j not in used:
                out[i] = j
                used.add(j)
        return out

    def _half(self, ball: _Ball, frame: int) -> float:
        """Window half-size (px): window_radii r + the predicted motion since the ball was seen + margin_px."""
        return self.p.window_radii * ball.r + ball.speed * (frame - ball.frame) + self.p.margin_px

    def _update(self, dets, frame: int, scores=None) -> np.ndarray:
        """New list of followed balls after a frame: matched balls move to their detection (motion per frame =
        displacement / frames elapsed), unmatched detections become new balls (at rest). Unmatched balls are kept:
        at rest, where they were, for keep_missed frames (the detector misses balls touching each other on about
        half of the frames); moving, along their constant-velocity prediction, for keep_moving frames.
        Matching gate: the window half-size, or reach_radii r (a ball struck at up to ~8 m/s moves 13 cm, ~5 r,
        in one frame) if larger, so that a ball found far from its window by a full search keeps its identity
        and gets its new velocity at once.
        scores (CNN frames only): the CNN score of each detection; matched balls take it, otherwise they keep
        theirs. Returns the ball_score of each detection (the score of the ball it now belongs to)."""
        gates = [max(self._half(b, frame), self.p.reach_radii * b.r) for b in self.balls]
        match = self._associate(self.balls, dets, frame, gates)
        new, taken = [], set(match.values())
        out = np.full(len(dets), np.nan)
        for i, b in enumerate(self.balls):
            if i in match:
                j = match[i]
                d = dets[j]
                n = max(1, frame - b.frame)
                out[j] = b.ball_score if scores is None else scores[j]
                new.append(_Ball(d.u, d.v, d.r_px, (d.u - b.u) / n, (d.v - b.v) / n, frame, 0, out[j], d, b.ref))
            elif b.speed < self.p.moving_px and frame - b.frame <= self.p.keep_missed:      # resting: stays put
                new.append(_Ball(b.u, b.v, b.r, 0.0, 0.0, b.frame, frame - b.frame, b.ball_score, b.last))
            elif b.speed >= self.p.moving_px and frame - b.frame <= self.p.keep_moving:     # moving: extrapolated
                new.append(replace(b, missed=frame - b.frame))
        for j, d in enumerate(dets):
            if j not in taken:
                out[j] = np.nan if scores is None else scores[j]
                new.append(_Ball(d.u, d.v, d.r_px, 0.0, 0.0, frame, 0, out[j], d))
        self.balls = new
        return out

    def _window_search(self, img, frame: int, t: float, change: list):
        """Detections inside the windows (around the balls and the change blobs), and the reason to redo the frame
        with a full search (None if not needed)."""
        p = self.p
        boxes = [self._window_box(b, frame) for b in self.balls]
        # a blob inside a ball's window is that ball moving: it needs no window of its own
        extra = [win for blob, win in change if not any(_inside(blob, b) for b in boxes)]
        reused = []
        if self.cnn is None:
            tiles = self._tiles(boxes + extra)
        else:
            extra = self._cnn_windows(img, extra)
            still = [p.reuse_still and self._still(img, b, frame, change) for b in self.balls]
            reused = [replace(b.last, frame=frame, t=t) for b, s in zip(self.balls, still) if s]
            self._reused = {id(d) for d in reused}
            self.stats["still balls repeated"] += len(reused)
            tiles = self._tiles([bx for bx, s in zip(boxes, still) if not s] + extra)
        self.stats["window pixels"] += sum((c - a) * (e - b) for a, b, c, e in tiles)
        self.stats["change windows"] += len(extra)
        self.stats["change window pixels"] += sum((c - a) * (e - b) for a, b, c, e in self._tiles(extra))
        dets, _, _ = self._timed("window search", det.detect, img, self.cam, self.pose, self.model, self.R_obj,
                                 self.R_cue, frame=frame, t=t, region=self.region, windows=tiles, cloth=self.cloth,
                                 lut=self.lut) if tiles else ([], [], {})
        self.stats["window"] += 1
        if reused:                       # a repeated ball also seen in a neighbour's window: keep the repeat only
            dets = [d for d in dets if not any(np.hypot(d.u - a.u, d.v - a.v) < a.r_px for a in reused)] + reused
        match = self._associate(self.balls, dets, frame, [self._half(b, frame) for b in self.balls])
        for i, b in enumerate(self.balls):
            if (i not in match and not any(_overlap(boxes[i], blob) for blob, _ in change)
                    and ((b.missed == 0 and b.speed >= p.moving_px) or self._changed(img, boxes[i]))):
                return dets, "full: ball lost"
        near_edge = [j for j, d in enumerate(dets) if id(d) not in self._reused and self._near_cut_edge(d, tiles)]
        if self.cnn is not None:
            # with a CNN only the followed balls count (CNN score > 0): an object near a window edge that matches
            # none of them is new, and the windows of new objects are centred on CNN boxes, so it is not a ball
            # cut by the edge but clutter (a hand, the cue) at the edge of a window
            near_edge = [j for j in near_edge if j in match.values()]
        if near_edge:
            return dets, "full: window edge"
        return dets, None

    def _cnn_scores(self, dets, boxes) -> np.ndarray:
        """CNN score of each detection: the best box containing its centre, the box grown by r/2 on each side."""
        from pool.cnn import score_at
        return score_at(np.array([[d.u, d.v] for d in dets]).reshape(-1, 2), boxes, [d.r_px for d in dets])

    def _still(self, img, b: _Ball, frame: int, change: list) -> bool:
        """Can the resting ball b keep its last detection on this frame (with a CNN, reuse_still)? Yes if it was
        detected on the previous frame, at rest, its last real measurement is at most reuse_max_frames old, no
        change blob touches its window, and at most reuse_max_px pixels of the window moved by more than
        change_level (in a colour channel) SINCE THAT MEASUREMENT (not since the previous frame: a ball creeping
        by a fraction of a pixel per frame would accumulate). A ball shifted by 1 px changes ~100 pixels of its
        outline; sensor noise, almost none at change_level = 30."""
        p = self.p
        if (b.last is None or b.ref is None or b.missed or b.frame != frame - 1 or b.speed >= p.moving_px
                or frame - b.ref[2] > p.reuse_max_frames):
            return False
        (a, c0, c, e), patch = b.ref[0], b.ref[1]
        if any(_overlap((a, c0, c, e), blob) for blob, _ in change):
            return False
        diff = cv2.absdiff(img[c0:e, a:c], patch).max(axis=2)
        return int((diff > p.change_level).sum()) <= p.reuse_max_px

    def _refresh_still(self, img, frame: int) -> None:
        """After a frame (with a CNN): a resting ball measured for real on this frame gets a new reference patch
        (its window, now); a moving one none; a repeated one keeps its reference."""
        h, w = img.shape[:2]
        for b in self.balls:
            if b.frame != frame or b.last is None or id(b.last) in self._reused:
                continue
            if b.speed >= self.p.moving_px:
                b.ref = None
                continue
            x0, y0, x1, y1 = self._window_box(b, frame)
            a, c0, c, e = max(0, int(x0)), max(0, int(y0)), min(w, int(x1)), min(h, int(y1))
            b.ref = ((a, c0, c, e), img[c0:e, a:c].copy(), frame)

    def _box_windows(self, boxes) -> list:
        """A search window around each CNN box: half-size window_radii r + margin_px, r = half the box's larger
        side (so a ball in the box is well inside its window)."""
        wins = []
        for x0, y0, x1, y1, _ in boxes:
            cu, cv, r = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) / 2
            half = self.p.window_radii * r + self.p.margin_px
            wins.append((cu - half, cv - half, cu + half + 1, cv + half + 1))
        return wins

    def _cnn_windows(self, img, change_windows: list) -> list:
        """With a CNN, change windows are not searched blindly: the CNN looks at each one first (a few ms on a
        ~200 px square, against ~50-100 ms for the colour detector on it) and the colour detector then searches
        only around the balls it finds there. While a player is at the table most change blobs are the hand, the
        arm or the cue: their windows were most of the searched pixels."""
        wins = []
        for win in self._tiles(change_windows):            # overlapping windows merged: one CNN call each
            boxes = np.asarray(self._timed("cnn on change windows", self.cnn, img, win), float).reshape(-1, 5)
            self.stats["cnn on change windows"] += 1
            wins += self._box_windows(boxes)
        return wins

    def _cnn_search(self, img, frame: int, t: float, change: list):
        """CNN-guided search (replaces a full colour search when a CNN is given): the CNN on the search crop, then
        the colour detector in windows of half-size window_radii r + margin_px around every CNN box (r = half the
        box's larger side), plus the usual windows around the known balls (no change windows: the CNN has just
        looked at the whole crop).
        The cloth model is refitted on this frame, as a full search would (detection.cloth_shades), if the last
        fit is full_every frames old or more.
        Returns (detections, their CNN scores)."""
        p = self.p
        self._reused = set()                                # this search's detections are all measured
        if frame - self.last_cloth >= p.full_every:        # the cloth model, as a full search would (~0.3 s,
            cloth = self._timed("cloth", det.cloth_shades, img, self.region)   # no classification), at most
            if cloth is not None:                                               # every full_every frames
                self.cloth, self.last_cloth = cloth, frame
        boxes = np.asarray(self._timed("cnn", self.cnn, img, self.region.box), float).reshape(-1, 5)
        self.last_boxes = boxes
        self.stats["cnn boxes"] += len(boxes)
        wins = [self._window_box(b, frame) for b in self.balls] + self._box_windows(boxes)
        # the CNN has just looked at the whole crop: change blobs need no window of their own
        tiles = self._tiles(wins)
        self.stats["window pixels"] += sum((c - a) * (e - b) for a, b, c, e in tiles)
        dets, _, _ = self._timed("cnn-guided windows", det.detect, img, self.cam, self.pose, self.model, self.R_obj,
                                 self.R_cue, frame=frame, t=t, region=self.region, windows=tiles, cloth=self.cloth,
                                 lut=self.lut)
        self.last_full = frame
        return dets, self._cnn_scores(dets, boxes)

    def _call_cnn(self, img, frame: int, t: float, change: list):
        """__call__ with a CNN: (detections, their CNN scores or None on frames without a CNN run)."""
        p = self.p
        if self.n_frames <= p.cnn_full or self.cloth is None:
            dets = self._full(img, frame, t)
            self.stats["full: start"] += 1
            self._reused = set()
            boxes =np.asarray(self._timed("cnn", self.cnn, img, self.region.box), float).reshape(-1, 5)
            self.last_boxes = boxes
            return dets, self._cnn_scores(dets, boxes)
        if self.n_frames <= p.warmup or not self.balls or frame - self.last_full >= p.full_every:
            self.stats["cnn: warm-up" if self.n_frames <= p.warmup else "cnn: periodic"] += 1
            return self._cnn_search(img, frame, t, change)
        dets, why = self._window_search(img, frame, t, change)
        if why is None:
            return dets, None
        self.stats[why.replace("full", "cnn")] += 1
        return self._cnn_search(img, frame, t, change)

    def _score_new(self, img, frame: int, dets, scores: np.ndarray) -> None:
        """CNN score of the objects first seen on this frame (score nan): the CNN on a small square around each
        (on 88 reference detections it agrees with the CNN on the whole crop 87 times; the exception is a hand
        detection it calls a ball). Updates the followed balls and `scores` (per detection) in place."""
        for b in self.balls:
            if b.frame == frame and np.isnan(b.ball_score):
                k = self.p.cnn_crop_radii * b.r
                boxes = np.asarray(self._timed("cnn on new objects", self.cnn, img,
                                               (b.u - k, b.v - k, b.u + k + 1, b.v + k + 1)), float).reshape(-1, 5)
                self.stats["cnn on new objects"] += 1
                from pool.cnn import score_at
                b.ball_score = float(score_at([[b.u, b.v]], boxes, [b.r])[0])
                for j, d in enumerate(dets):
                    if d.u == b.u and d.v == b.v:
                        scores[j] = b.ball_score

    def __call__(self, img: np.ndarray, frame: int, t: float) -> list:
        """Detections (types.Detection, raw pixels) of one frame; frames must come in increasing order.
        Their CNN ball scores are left in self.ball_scores (all nan without a CNN), and the CNN boxes of the whole
        search crop in self.last_boxes (None if the CNN did not run on the whole crop on this frame)."""
        self.last_boxes = None
        change = self._timed("change windows", self._change_windows, img)
        self.n_frames += 1
        if self.cnn is not None:
            dets, scores = self._call_cnn(img, frame, t, change)
            self.ball_scores = self._update(dets, frame, scores)
            self._score_new(img, frame, dets, self.ball_scores)
            self._refresh_still(img, frame)
            self._reused = set()
            # objects the CNN does not see as balls (hands, the cue, pocket shadows) are not followed: no window,
            # no 'ball lost' search for them. Their detections of this frame are still returned (score 0).
            self.balls = [b for b in self.balls if not b.ball_score == 0.0]
            self.prev_img = img
            return dets
        if self.n_frames <= self.p.warmup:
            dets = self._full(img, frame, t)
            self.stats["full: warm-up"] += 1
        elif self.cloth is None or not self.balls or frame - self.last_full >= self.p.full_every:
            dets = self._full(img, frame, t)
            self.stats["full: periodic"] += 1
        else:
            dets, why = self._window_search(img, frame, t, change)
            if why is not None:
                dets = self._full(img, frame, t)
                self.stats[why] += 1
        self.ball_scores = self._update(dets, frame)
        self.prev_img = img
        return dets


# ------------------------------------------------------------------------------------------------
# 2. Detection of a range of frames (one worker process)
# ------------------------------------------------------------------------------------------------

def frames_from(video: Path, start: int, stop: int, step: int = 1, in_order: bool = False):
    """Yield (frame, t, upright image) for frame = start, start + step, ... < stop.

    Seeks ONCE to `start`, then reads in order (a seek costs 3-5 s in 4K; reading costs ~25 ms per frame).
    Caution, measured on session 2026-11-10_redyellow_tripod clip `_3`: a seek can land one frame early or late (2
    of 6 chunk starts), so
    the frame LABELS of a chunk can be off by one; t, read from the decoder for the image actually decoded,
    is right, and everything downstream (tracking, events, shots) uses t. On variable-frame-rate videos
    the seek is off by 3-5 frames: use in_order=True (decodes from frame 0)."""
    from pool.io import iter_frames
    if in_order:
        yield from iter_frames(video, step=step, start=start, stop=stop, with_time=True)
        return
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    for f in range(start, stop):
        if not cap.grab():
            return
        if (f - start) % step == 0:
            ok, img = cap.retrieve()
            if ok:
                yield f, cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0, upright(img, video)


def run_frame_times(out: Path) -> tuple[np.ndarray, np.ndarray]:
    """(frames, times) of a pipeline output folder: every (frame, t) pair the run recorded (tracks and detection
    tables of all segments, plain or gzip-compressed), sorted by t. These are the frame LABELS every other file of
    the run uses, with the video timestamp of the image the detector actually saw under that label."""
    pairs = []
    for pattern in ("shot_f*_tracks.csv", "shot_f*_table_xy.csv", "shot_f*_table_xy.csv.gz"):
        for p in sorted(Path(out).glob(pattern)):
            try:
                d = pd.read_csv(p, usecols=["frame", "t"])
            except (pd.errors.EmptyDataError, ValueError):          # empty segment, or no such columns
                continue
            pairs.append(d)
    if not pairs:
        raise PipelineError(f"no (frame, t) pairs in {out}")
    d = pd.concat(pairs).drop_duplicates().sort_values("t")
    return d.frame.to_numpy(int), d.t.to_numpy(float)


def label_of_time(t: float, frames: np.ndarray, times: np.ndarray, tol: float = 0.002) -> int | None:
    """The run's frame label of the image with timestamp t (s): the label whose recorded time is nearest to t, if
    it is within tol (2 ms, an eighth of a frame at 60 fps), else None (a frame the run never labelled).
    `times` must be sorted (run_frame_times)."""
    if not len(times):
        return None
    i = int(np.searchsorted(times, t))
    best = min((j for j in (i - 1, i) if 0 <= j < len(times)), key=lambda j: abs(times[j] - t))
    return int(frames[best]) if abs(times[best] - t) <= tol else None


def frames_by_time(video: Path, start: int, stop: int, frames: np.ndarray, times: np.ndarray, step: int = 1,
                   back: int = 180, tol: float = 0.002):
    """Yield (frame, t, upright image) for the run's frame labels start, start + step, ... < stop, labelled as by
    the run that recorded `frames`, `times` (run_frame_times), without decoding the video from frame 0.

    A seek is fast but lands near, not on, the asked frame (it goes by time with the average frame rate, and
    phones drop frames), so a frame count started at the seek can drift from the run's labels. The timestamp
    belongs to the image: seek `back` frames before `start`, grab until a frame whose timestamp is in the run's
    (frame, t) list (that gives its label), then read in order, taking every frame's label from its timestamp
    again, or the previous label + 1 for a frame the run never labelled. If the first labelled frame is after
    `start`, seek further back (back doubles, 4 times at most). Images are turned upright with the session
    rotation (pool.io.upright)."""
    want = start
    for _ in range(5):
        cap = cv2.VideoCapture(str(video))
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, start - back))
        f = None
        for _ in range(back + 600):
            if not cap.grab():
                break
            f = label_of_time(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0, frames, times, tol)
            if f is not None:
                break
        if f is None:
            raise PipelineError(f"{video}: no frame near {start} has a timestamp in the run's frame list")
        if f <= start:
            break
        if start - back <= 0:
            raise PipelineError(f"{video}: the first labelled frame after the seek is {f} > {start}")
        back *= 2
    else:
        raise PipelineError(f"{video}: could not seek before frame {start}")
    while f < stop:
        if f >= want:
            ok, img = cap.retrieve()
            if ok:
                yield f, cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0, upright(img, video)
            want = f + step
        if not cap.grab():
            return
        known = label_of_time(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0, frames, times, tol)
        f = known if known is not None else f + 1


def registrar_for(pose_path: str | Path, cam: g.CameraModel, pose: g.TablePose, with_ref: bool = False):
    """Camera-motion compensation (stabilise.Registrar) against the frame the session pose was fitted on,
    with features on the rails only (a ring from 3 cm inside to 15 cm outside the cushion noses).
    with_ref: return (registrar, that reference frame) instead (the hybrid mode's empty table, read only once)."""
    from pool import stabilise as st
    info = json.loads(Path(pose_path).read_text())
    ref = read_frame(ROOT / info["video"], info["frames"][0])
    ring = (g.table_mask(cam, pose, ref.shape, z=0.0, margin=-0.15)
            & ~g.table_mask(cam, pose, ref.shape, z=0.0, margin=0.03))
    register = st.Registrar(ref, ring, cam)
    return (register, ref) if with_ref else register


def detect_range(job: dict) -> dict:
    """One worker: detections (with table coordinates) of the frames job['start'] .. job['stop'] - 1.
    job: video, pose, camera, samples, start, stop, step, in_order,
    cnn (optional: path of the ball CNN weights, pool.cnn),
    hybrid (optional, default False: pool.fusion after the detector: black ball by background subtraction against
    the pose's reference frame, balls in CNN boxes without a colour detection).
    Returns {rows: list of dicts (Detection fields + x, y, G_inliers [+ ball_score with a CNN]), frames,
    seconds, stats}."""
    from pool import stabilise as st
    cv2.setNumThreads(1)                                    # the processes are the parallelism
    cfg = load_config()
    R_obj, R_cue = cfg["R_obj"], cfg["R_cue"]
    cam = g.CameraModel.load(str(job["camera"]))
    pose = g.TablePose.load(str(job["pose"]))
    model = det.train_colours(job["samples"])
    if job.get("hybrid"):
        from pool import fusion as fu
        from pool import pockets as pk
        register, ref = registrar_for(job["pose"], cam, pose, with_ref=True)
        fusion = fu.Fusion(cam, pose, model, R_obj, R_cue, empty=pk.EmptyTable(image=ref, cam=cam, pose=pose))
    else:
        register, fusion = registrar_for(job["pose"], cam, pose), None
    params = FastParams()
    ball_cnn = None
    if job.get("cnn"):
        from pool import cnn as cnn_mod                     # torch only imported when the CNN is used
        ball_cnn = cnn_mod.BallCNN(job["cnn"], scale=cnn_mod.crop_scale(cam, pose, R_obj), threads=1)
    detector = None                                         # created on the first frame (needs the frame size)

    rows, n, t0 = [], 0, time.time()
    timing, t_read = Counter(), time.perf_counter()
    for f, t, img in frames_from(Path(job["video"]), job["start"], job["stop"], job.get("step", 1),
                                 job.get("in_order", False)):
        timing["s: decode"] += time.perf_counter() - t_read
        if detector is None:
            detector = FastDetector(cam, pose, model, R_obj, R_cue, img.shape, params, cnn=ball_cnn)
        t_reg = time.perf_counter()
        G, n_inliers = register(img)
        timing["s: registration"] += time.perf_counter() - t_reg
        dets = detector(img, f, t)
        scores = detector.ball_scores
        if fusion is not None:
            dets, scores = fusion(img, f, t, dets, scores, detector.last_boxes, G)
        for d, s in zip(dets, scores):
            z = R_cue if d.cls == "cue" else R_obj
            x, y = st.pixel_to_table_moved(np.array([[d.u, d.v]]), cam, pose, z, G)[0]
            row = {**d.__dict__, "x": x, "y": y, "G_inliers": n_inliers}
            if ball_cnn is not None:
                row["ball_score"] = float(s)
            rows.append(row)
        n += 1
        t_read = time.perf_counter()
    stats = {**detector.stats, **timing} if detector else {}
    if fusion is not None:
        stats.update({("s: fusion " + k[3:] if k.startswith("s: ") else "fusion " + k): v    # 's: ' first: shown
                      for k, v in fusion.stats.items()})                                        # per frame
    return dict(rows=rows, frames=n, seconds=time.time() - t0, stats=stats,
                start=job["start"], stop=job["stop"])


XY_COLUMNS = list(DETECTION_CSV_COLUMNS) + ["x", "y", "G_inliers"]


def _xy_columns(rows: list[dict]) -> list:
    """Columns of a _table_xy.csv: the Detection fields, x, y, G_inliers, and ball_score if any row has one."""
    return XY_COLUMNS + (["ball_score"] if any("ball_score" in r for r in rows) else [])


def detections_table(rows: list[dict]) -> pd.DataFrame:
    """Rows of detect_range -> one table sorted by frame, best score first. Frames decoded twice
    (two chunks whose seeks overlapped by a frame) are recognised by their time stamp and kept once.
    If any row has a CNN `ball_score`, the table gets that column (nan for rows without one, e.g. from part
    files written without the CNN)."""
    table = pd.DataFrame(rows, columns=_xy_columns(rows))
    if not len(table):
        return table
    first_frame_of_t = table.groupby("t").frame.min()
    table = table[table.frame == table.t.map(first_frame_of_t)]
    return table.sort_values(["frame", "score"], ascending=[True, False]).reset_index(drop=True)


# ------------------------------------------------------------------------------------------------
# 3. Session inputs and output files
# ------------------------------------------------------------------------------------------------

class PipelineError(RuntimeError):
    """A missing input (session row, pose, camera file): stops the run with a message saying what to do."""


def require_session(video: Path) -> dict:
    """The video's data/sessions.csv row (the frame rotation and the cushion profile come from there)."""
    row = session_of(video)
    if row is None:
        raise PipelineError(
            f"{video}: its folder is not in data/sessions.csv. Add a row for the session (column `session` = the "
            f"folder name under data/raw, or `raw_folder` = its path under data/raw) with its `rotation` "
            f"(none | ccw90 | cw90 | 180) and `cushion_profile` (low | high) before running the pipeline.")
    return row


def ensure_pose(pose_path: Path, cam: g.CameraModel, camera_path: Path, empty: Path | None = None) -> g.TablePose:
    """Load the session pose, or fit it on the empty-table video (table_fit.session_fit) and
    save it with the same provenance fields, so that the registration reference frame is known."""
    if pose_path.exists():
        return g.TablePose.load(str(pose_path))
    if empty is None:
        raise PipelineError(f"pose {pose_path} does not exist; pass --empty <empty-table video> to fit it "
                            "(or fit it with table_fit.session_fit)")
    from pool import table_fit as tf
    empty = Path(empty).resolve()
    row = require_session(empty)
    cfg = load_config()
    fit = tf.session_fit(empty, cam, cfg["L"], cfg["W"], cfg["h_nose"], step=15)
    pose_path.parent.mkdir(parents=True, exist_ok=True)
    fit["pose"].save(str(pose_path), extra={
        "video": _rel(empty), "rotation": row.get("rotation") or "none", "camera": _rel(camera_path),
        "nose_height": cfg["h_nose"], "frames": fit["frames"], "corners_undist_px": fit["c_und"].tolist(),
        "corner_mad_px": fit["corner_mad_px"].tolist(), "made_by": "pool.pipeline.ensure_pose (session_fit)"})
    print(f"pose fitted on {fit['n_used']}/{fit['n_tried']} frames of {empty.name} "
          f"(corner MAD {np.round(fit['corner_mad_px'], 2)} px) -> {pose_path}")
    return fit["pose"]


def _rel(path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(Path(path).resolve())


@dataclass
class RunConfig:
    pose: Path
    camera: Path = DEFAULT_CAMERA
    samples: Path = DEFAULT_SAMPLES
    empty: Path | None = None
    stages: tuple = STAGES
    workers: int = 6
    forecast_workers: int = 3          # forecasts need more memory (pooltool + numba)
    force: bool = False
    out_root: Path = ROOT / "outputs"
    ranges: list | None = None         # [(a, b), ...] restrict the run to these frames (tests)
    chunk: int = 600                   # frames per detection job (resume granularity; each job starts with a full search)
    forecast_frames: tuple = FORECAST_FRAMES
    methods: tuple = ("strike", "state")
    in_order: bool = False             # decode from frame 0 instead of seeking (variable-frame-rate videos)
    hybrid: bool = False               # pool.fusion after the detector (black ball by background subtraction, balls
                                       # in CNN boxes without a colour detection); part files tagged _hybrid
    cnn: Path | None = None            # ball CNN weights (pool.cnn): CNN-guided searches + ball_score; None = off
    cnn_min_support: float = 0.5       # ball tracks need this CNN support (cnn_ball_tracks), when scores exist
    event_window: tuple = (0.1, 0.2)   # s after each real event where the per-event error is measured


def video_dir(video: Path, out_root: Path) -> Path:
    """outputs/<session>/<recording>/ under out_root (pool.io.output_dir, with another root for tests)."""
    row = session_of(video)
    out = Path(out_root) / (row["session"] if row else video.parent.name) / video.stem
    out.mkdir(parents=True, exist_ok=True)
    return out


def _done(paths, force: bool) -> bool:
    return not force and all(Path(p).exists() for p in paths)


# ------------------------------------------------------------------------------------------------
# 4. The stages
# ------------------------------------------------------------------------------------------------

def stage_activity(video: Path, cam, pose, cfg, rc: RunConfig, out: Path) -> pd.DataFrame:
    """Segments where something moves (pool.activity), intersected with rc.ranges if given."""
    from pool import activity as act
    path = out / "activity_segments.csv"
    if _done([path], rc.force):
        return pd.read_csv(path)
    t0 = time.time()
    segs, samples = act.find_segments(video, cam, pose, cfg["R_obj"], workers=rc.workers)
    if rc.ranges:
        cut = []
        for _, s in segs.iterrows():
            for a, b in rc.ranges:
                lo, hi = max(int(s.start), a), min(int(s.stop), b)
                if hi > lo:
                    cut.append(dict(start=lo, stop=hi, active_samples=int(s.active_samples)))
        fps = samples.attrs["fps"]
        segs = pd.DataFrame([dict(segment=k, start=c["start"], stop=c["stop"], t_start=c["start"] / fps,
                                  t_stop=c["stop"] / fps, active_samples=c["active_samples"])
                             for k, c in enumerate(cut)], columns=segs.columns)
    seconds = time.time() - t0
    n = samples.attrs["n_frames"]
    kept = int((segs.stop - segs.start).sum())
    samples.to_csv(out / "activity_samples.csv", index=False)
    segs.to_csv(path, index=False)
    print(f"  activity: {len(segs)} segments, {kept}/{n} frames kept ({kept / max(n, 1):.0%}); "
          f"scan {seconds:.0f} s ({1000 * seconds / max(n, 1):.1f} ms per frame)")
    return segs


def _span(a: int, b: int) -> str:
    return f"f{a}-{b}"


def stage_detect(video: Path, segs: pd.DataFrame, rc: RunConfig, out: Path) -> dict:
    """FastDetector on every frame of every segment. Jobs of rc.chunk frames run on rc.workers processes; each
    finished job is saved in detect_parts/ at once, so a restarted run only does the missing ones. Then one
    Detection CSV per segment in <out_root>/detections/ and shot_f<a>-<b>_table_xy.csv next to the others."""
    det_dir = Path(rc.out_root) / "detections"
    det_dir.mkdir(parents=True, exist_ok=True)
    parts = out / "detect_parts"
    parts.mkdir(exist_ok=True)
    use_cnn = rc.cnn is not None
    tag = "fast" + ("_cnn" if use_cnn else "")          # parts of runs with and without the CNN are kept apart
    if rc.hybrid:
        tag += "_hybrid"                                # ... and those with and without the fusion
    jobs, todo_segments = [], []
    for _, s in segs.iterrows():
        a, b = int(s.start), int(s.stop)
        final = [det_dir / f"{video.stem}_{_span(a, b)}.csv", out / f"shot_{_span(a, b)}_table_xy.csv"]
        if _done(final, rc.force):
            continue
        todo_segments.append((a, b, final))
        for c in range(a, b, rc.chunk):
            d = min(b, c + rc.chunk)
            part = parts / f"{_span(c, d)}_{tag}.csv"
            if rc.force or not part.exists():
                jobs.append(dict(video=str(video), pose=str(rc.pose), camera=str(rc.camera), samples=str(rc.samples),
                                 start=c, stop=d, step=1, in_order=rc.in_order,
                                 cnn=str(rc.cnn) if use_cnn else None, part=str(part),
                                 **({"hybrid": True} if rc.hybrid else {})))
    stats, frames, worker_seconds, t0 = Counter(), 0, 0.0, time.time()
    if jobs:
        print(f"  detect: {len(jobs)} jobs of <= {rc.chunk} frames on {min(rc.workers, len(jobs))} processes")
        with Pool(min(rc.workers, len(jobs))) as pool:
            for res in pool.imap_unordered(_detect_job, jobs):
                frames += res["frames"]
                worker_seconds += res["seconds"]
                stats.update(res["stats"])
                print(f"    frames {res['start']}-{res['stop']}: {res['seconds'] / max(res['frames'], 1):.2f} s/frame "
                      f"({_fmt_stats(res['stats'], res['frames'])})", flush=True)
    for a, b, (det_csv, xy_csv) in todo_segments:
        pieces = [pd.read_csv(parts / f"{_span(c, min(b, c + rc.chunk))}_{tag}.csv")
                  for c in range(a, b, rc.chunk)]
        table = detections_table([r for p in pieces for r in p.to_dict("records")])
        table[list(DETECTION_CSV_COLUMNS)].to_csv(det_csv, index=False)
        table.to_csv(xy_csv, index=False)
    wall = time.time() - t0
    if frames:
        print(f"  detect: {frames} frames in {wall:.0f} s wall, {worker_seconds / frames:.2f} s per frame per "
              f"process, {wall / frames:.3f} s per frame overall; searches {_fmt_stats(stats, frames)}")
    return dict(frames=frames, wall=wall, per_frame=worker_seconds / frames if frames else np.nan, stats=dict(stats))


def _fmt_stats(stats: dict, frames: int) -> dict:
    """Search counts as they are; times ('s: ...', seconds) as seconds per frame."""
    return {k: (round(v / max(frames, 1), 3) if k.startswith("s: ") else v) for k, v in stats.items()}


def _detect_job(job: dict) -> dict:
    """detect_range + save its rows to job['part'] (written to a temporary name first, so a run killed while
    writing never leaves a truncated part that would be taken as done)."""
    res = detect_range(job)
    cols = XY_COLUMNS + (["ball_score"] if job.get("cnn") else [])
    tmp = Path(job["part"] + ".tmp")
    pd.DataFrame(res["rows"], columns=cols).to_csv(tmp, index=False)
    tmp.replace(job["part"])
    return {k: v for k, v in res.items() if k != "rows"}


def cnn_ball_tracks(tracks: pd.DataFrame, dets: pd.DataFrame, threshold: float = 0.3) -> pd.Series:
    """CNN support of every track: the fraction of its detected rows whose detection has ball_score >= threshold
    (the CNN saw a ball there). Tracks are joined to the detections on (t, x_det, y_det) = (t, x, y). Rows whose
    score is nan (a new object not yet seen by the CNN) are left out of the fraction; a track with no scored row
    at all gets 0 (no evidence that it is a ball: with a CNN run at least every FastParams.full_every frames,
    every long-lived real ball gets scored).
    Returns a Series indexed by track id (nan for every track if `dets` has no ball_score column)."""
    ids = tracks.track.unique()
    if "ball_score" not in dets or dets.ball_score.isna().all():
        return pd.Series(np.nan, index=ids, name="cnn_support")
    rows = tracks[tracks.detected][["track", "t", "x_det", "y_det"]].merge(
        dets[["t", "x", "y", "ball_score"]], left_on=["t", "x_det", "y_det"], right_on=["t", "x", "y"], how="left")
    rows = rows[rows.ball_score.notna()]
    support = (rows.ball_score >= threshold).groupby(rows.track).mean()
    return support.reindex(ids).fillna(0.0).rename("cnn_support")


def ball_track_ids(tracks: pd.DataFrame, dets: pd.DataFrame, min_support: float = 0.5) -> list:
    """tracking.select_ball_tracks, and, when the detections carry CNN scores, CNN support >= min_support
    (cnn_ball_tracks): a hand or cue track that passes the tracker's rules (long-lived, detected often) but that
    the CNN does not see as a ball is dropped."""
    from pool import tracking as tk
    ids = list(tk.select_ball_tracks(tracks))
    support = cnn_ball_tracks(tracks, dets)
    if support.isna().all():
        return ids
    return [i for i in ids if support.get(i, 0.0) >= min_support]


def read_table_xy(out: Path, span: str) -> pd.DataFrame:
    """The cached detections shot_<span>_table_xy.csv of a run folder, or its gzip-compressed copy
    shot_<span>_table_xy.csv.gz (as shipped in data/demo/) when the plain file is absent."""
    path = out / f"shot_{span}_table_xy.csv"
    gz = path.with_name(path.name + ".gz")
    return pd.read_csv(gz if not path.exists() and gz.exists() else path)


def tracker_params(cfg) -> "tracking.TrackerParams":
    """The tracker settings of the pipeline: tracking.TrackerParams with the six clutter guards on (tracking module
    docstring, section 5): score floor (tracking.SCORE_FLOORS) with support by confident tracks, one cue ball per
    frame, class-compatible matching, physical reach for uncertain tracks (with the table box and the pocket centres
    of the configuration, cfg = pool.io.load_config()), and resting balls first."""
    from pool import tracking as tk
    return tk.TrackerParams(score_floor=dict(tk.SCORE_FLOORS), floor_supported=True, one_cue=True, class_gate=True,
                            guard_uncertain=True, rest_priority=True, table=(cfg["L"], cfg["W"], cfg["R_obj"]),
                            pocket_centres=tuple(tuple(map(float, pk.centre)) for pk in cfg["pocket_geometry"]))


def stage_track(segs: pd.DataFrame, cfg, rc: RunConfig, out: Path) -> None:
    """Per segment: Kalman tracking (tracker_params), track repair (tracking.stitch_tracks, log in
    shot_<span>_stitches.csv), ball tracks (+ CNN support if the detections have ball scores), events
    (tracking.find_events, with the pockets)."""
    from pool import tracking as tk
    for _, s in segs.iterrows():
        span = _span(int(s.start), int(s.stop))
        tracks_csv, events_csv = out / f"shot_{span}_tracks.csv", out / f"shot_{span}_events.csv"
        if _done([tracks_csv, events_csv], rc.force):
            continue
        dets = read_table_xy(out, span)
        if not len(dets):
            pd.DataFrame().to_csv(tracks_csv, index=False)
            pd.DataFrame().to_csv(events_csv, index=False)
            continue
        tracks, _ = tk.track_detections(dets, tracker_params(cfg))
        pockets = cfg["pocket_geometry"]
        if len(tracks):
            tracks, stitches = tk.stitch_tracks(tracks, cfg["L"], cfg["W"], cfg["R_obj"], pockets=pockets)
            stitches.to_csv(out / f"shot_{span}_stitches.csv", index=False)
        balls = tracks[tracks.track.isin(ball_track_ids(tracks, dets, rc.cnn_min_support))] if len(tracks) else tracks
        events = (tk.find_events(balls, cfg["L"], cfg["W"], cfg["R_obj"], pockets=pockets) if len(balls)
                  else pd.DataFrame())
        balls.to_csv(tracks_csv, index=False)
        events.to_csv(events_csv, index=False)


def _read(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def shot_params() -> "tracking.StrictShotParams":
    """The shot rule of the pipeline: a shot starts from a ball AT REST that then moves away
    (tracking.split_shots(strict=True)), so tracks that were not resting balls before the strike (a hand, the cue)
    are ignored; with flip_modes, a resting ball whose circle fit flips between two places ~12 mm apart still
    counts as at rest (tracking.two_modes)."""
    from pool import tracking as tk
    return tk.StrictShotParams(flip_modes=True)


def load_shots(segs: pd.DataFrame, out: Path) -> list[tuple]:
    """tracking.split_shots (with shot_params) on every segment's saved tracks and events: [(segment row,
    ShotRecord), ...] in time order. The index in this list is the shot number used in shots.csv and
    forecast_vs_frames.csv."""
    from pool import tracking as tk
    shots = []
    for _, s in segs.iterrows():
        span = _span(int(s.start), int(s.stop))
        tracks, events = _read(out / f"shot_{span}_tracks.csv"), _read(out / f"shot_{span}_events.csv")
        if len(tracks) and len(events) and "kind" in events:
            shots += [(s, rec) for rec in tk.split_shots(tracks, events, strict=True, strict_params=shot_params())]
    return shots


def moved(rec, tid, threshold: float = 0.02) -> bool:
    """Did this ball move during the shot (start and final positions > 2 cm apart, or pocketed/lost)?"""
    return rec.final[tid] is None or np.linalg.norm(rec.final[tid] - rec.start[tid]) > threshold


def scored(rec) -> bool:
    """A shot is scored if it is complete, lasting >= 1 s, and the struck ball still on the table at the end (a hand that
    pushes a ball and picks it up makes a short 'shot' whose struck ball disappears). The struck track can be
    missing from rec.final altogether (it had no detection in the 0.5 s before the strike: no start position)."""
    return bool(rec.complete and rec.t_rest - rec.t_strike >= 1.0 and rec.final.get(rec.struck) is not None)


def stage_shots(video: Path, segs: pd.DataFrame, rc: RunConfig, out: Path) -> pd.DataFrame:
    """shots.csv: one row per strike (video, segment, t_strike, frame, struck class, balls, moved, gone = balls
    without a final position, of which pocketed = seen entering a pocket ('pocket' events) and lost = track
    ended while moving elsewhere, complete, t_rest, first_hit, scored)."""
    path = out / "shots.csv"
    if _done([path], rc.force):
        return pd.read_csv(path)
    rows = []
    for k, (s, rec) in enumerate(load_shots(segs, out)):
        cls = rec.tracks.groupby("track").cls.first()
        if len(rec.tracks):
            frame = rec.tracks.loc[(rec.tracks.t - rec.t_strike).abs().idxmin(), "frame"]
        else:
            # no participant (e.g. a segment that starts < 0.2 s before the strike: no track was alive before
            # it, tracking._one_shot): frame and struck class from the strike event itself
            ev = _read(out / f"shot_{_span(int(s.start), int(s.stop))}_events.csv")
            ev = ev[ev.track == rec.struck]
            e = ev.loc[(ev.t - rec.t_strike).abs().idxmin()]
            frame, cls = e.frame, pd.Series({rec.struck: e.cls})
        rows.append(dict(video=video.name, segment=int(s.segment), shot=k, t_strike=rec.t_strike, frame=int(frame),
                         struck=cls.get(rec.struck, "?"), balls=len(rec.start),
                         moved=sum(moved(rec, t) for t in rec.start),
                         gone=sum(rec.final[t] is None for t in rec.start), pocketed=len(rec.pocketed),
                         lost=len(rec.lost), complete=rec.complete,
                         t_rest=rec.t_rest, first_hit=rec.first_hit, scored=scored(rec)))
    table = pd.DataFrame(rows, columns=["video", "segment", "shot", "t_strike", "frame", "struck", "balls", "moved",
                                        "gone", "pocketed", "lost", "complete", "t_rest", "first_hit", "scored"])
    table.to_csv(path, index=False)
    return table


def stage_forecast(segs: pd.DataFrame, cfg, rc: RunConfig, out: Path) -> pd.DataFrame | None:
    """forecast_vs_frames.csv for every scored shot, N in rc.forecast_frames and both
    methods, + forecast_vs_frames_summary.csv. Physics: simulation.Physics().
    The simulated table has our pocket mouths (config/table.yaml, pool.table).
    Also the error just after each real event (simulation.event_errors, the main result for chaotic shots):
    forecast_vs_events.csv (one row per forecast, ball and event k), forecast_vs_events_summary.csv (median and
    quartiles per method, N in EVENT_SUMMARY_FRAMES and k = 0..3, 4+) and forecast_final_by_events.csv (final
    error binned by the ball's number of events).
    Pocket columns (simulation.score_forecast): error_rest_m = error_m only when the forecast also leaves the ball
    at rest (nan if it pockets it), and pocket_ok = True / False for a ball pocketed in the forecast or in reality (same pocket or not), empty
    otherwise. A ball really pocketed has a row with error_m = nan.
    pocket_seen: the pocket's name for a ball that method B had already SEEN go into it
    at frame N (simulation.potted_before): an observation, so pocket_ok is empty there and the ball is not
    simulated; empty otherwise."""
    from pool import simulation as sim
    path = out / "forecast_vs_frames.csv"
    if _done([path], rc.force):
        return pd.read_csv(path)
    shots = load_shots(segs, out)
    keep = [k for k, (_, rec) in enumerate(shots) if scored(rec)]
    cols = ["method", "shot", "n_frames", "track", "cls", "moved", "error_m", "fit_rms_m", "speed", "angle", "roll",
            "side", "seconds", "error_rest_m", "pocket_ok", "pocket_seen"]
    if not keep:
        pd.DataFrame(columns=cols).to_csv(path, index=False)
        return None
    physics = sim.Physics()
    R_sim = (cfg["R_obj"] + cfg["R_cue"]) / 2                # one radius for all balls in pooltool (equal balls)
    pockets = cfg["pocket_geometry"]
    events = {k: _read(out / f"shot_{_span(int(shots[k][0].start), int(shots[k][0].stop))}_events.csv") for k in keep}
    jobs = [(m, k, shots[k][1], n, physics, cfg["L"], cfg["W"], cfg["h_nose"], R_sim, pockets, events[k],
             tuple(rc.event_window)) for m in rc.methods for k in keep for n in rc.forecast_frames]
    t0 = time.time()
    with Pool(max(1, min(rc.forecast_workers, len(jobs)))) as pool:
        results = pool.map(sim.forecast_job, jobs, chunksize=1)
    rows, ev_rows = [], []
    for r in results:
        if r.get("event_errors") is not None and len(r["event_errors"]):
            ev_rows.append(r["event_errors"].assign(method=r["method"], shot=r["shot"], n_frames=r["n_frames"]))
        rec = shots[r["shot"]][1]
        cls = rec.tracks.groupby("track").cls.first()
        est = r["estimate"]
        seen = r.get("pocket_seen", {})
        for tid in sorted(set(r["errors"]) | set(r["pocket_ok"]) | set(seen)):
            rows.append({"method": r["method"], "shot": r["shot"], "n_frames": r["n_frames"], "track": tid,
                         "cls": cls.get(tid, "?"), "moved": moved(rec, tid), "error_m": r["errors"].get(tid, np.nan),
                         "error_rest_m": r["errors_rest"].get(tid, np.nan), "pocket_ok": r["pocket_ok"].get(tid),
                         "pocket_seen": seen.get(tid, ""),
                         "fit_rms_m": r["fit_rms"],
                         "speed": est.speed if est else np.nan, "angle": est.angle if est else np.nan,
                         "roll": est.roll if est else np.nan, "side": est.side if est else np.nan,
                         "seconds": r["seconds"]})
    fc = pd.DataFrame(rows, columns=cols)
    fc.to_csv(path, index=False)
    print(f"  forecast: {len(jobs)} forecasts of {len(keep)} shots in {time.time() - t0:.0f} s")
    summary = forecast_summary(fc, {k: shots[k][1] for k in keep})
    summary.to_csv(out / "forecast_vs_frames_summary.csv")
    fe = (pd.concat(ev_rows, ignore_index=True) if ev_rows else pd.DataFrame(columns=EVENT_COLUMNS))[EVENT_COLUMNS]
    fe.to_csv(out / "forecast_vs_events.csv", index=False)
    ev_summary = forecast_events_summary(fe)
    ev_summary.to_csv(out / "forecast_vs_events_summary.csv", index=False)
    final_by_events(fc, fe).to_csv(out / "forecast_final_by_events.csv", index=False)
    print_events_summary(ev_summary)
    return fc


EVENT_COLUMNS = ["method", "shot", "n_frames", "track", "cls", "k", "n_events", "t_eval", "error_m", "in_fit"]
EVENT_SUMMARY_FRAMES = (8, 32, 96)


def _k_label(k) -> str:
    return "4+" if int(k) >= 4 else str(int(k))


def forecast_events_summary(fe: pd.DataFrame, frames=EVENT_SUMMARY_FRAMES) -> pd.DataFrame:
    """forecast_vs_events.csv -> per method, N (frames seen) and k (0, 1, 2, 3, 4+: the ball's own real events
    so far): median, 25 % and 75 % of the error (cm) and the number of (ball, event) cells, counting only
    PREDICTIONS (in_fit False: the window starts after the last frame seen; method B's windows before t_now are
    observations and have no error). frames=None: every N."""
    cols = ["method", "n_frames", "k", "median_cm", "q25_cm", "q75_cm", "n"]
    d = fe[(~fe.in_fit.astype(bool)) & fe.error_m.notna()]
    d = d[d.n_frames.isin(frames)] if frames else d
    if not len(d):
        return pd.DataFrame(columns=cols)
    d = d.assign(k=d.k.map(_k_label))
    g = d.groupby(["method", "n_frames", "k"]).error_m
    out = pd.DataFrame({"median_cm": 100 * g.median(), "q25_cm": 100 * g.quantile(0.25),
                        "q75_cm": 100 * g.quantile(0.75), "n": g.size()}).reset_index()
    return out[cols]


EVENT_BINS = ((0, 1), (2, 2), (3, 3), (4, 5), (6, 99))


def final_by_events(fc: pd.DataFrame, fe: pd.DataFrame, bins=EVENT_BINS) -> pd.DataFrame:
    """Final-position error of each ball that moved (forecast_vs_frames error_rest_m: at rest in both) binned by
    the number of real events (collisions + cushions) the ball went through: per method, N and bin, the median
    (cm) and the number of balls."""
    cols = ["method", "n_frames", "events", "median_cm", "n"]
    if not len(fe) or not len(fc):
        return pd.DataFrame(columns=cols)
    nev = fe.drop_duplicates(["shot", "track"]).set_index(["shot", "track"]).n_events
    d = fc[fc.moved.astype(bool) & fc.error_rest_m.notna()].copy()
    d["n_events"] = [nev.get((s, t), np.nan) for s, t in zip(d.shot, d.track)]
    d = d[d.n_events.notna()]
    label = {}
    for a, b in bins:
        for n in range(a, b + 1):
            label[n] = f"{a}+" if b >= 99 else (str(a) if a == b else f"{a}-{b}")
    d["events"] = d.n_events.astype(int).map(label)
    g = d.groupby(["method", "n_frames", "events"]).error_rest_m
    out = pd.DataFrame({"median_cm": 100 * g.median(), "n": g.size()}).reset_index()
    return out[cols]


def print_events_summary(ev_summary: pd.DataFrame) -> None:
    """Median error (cm) just after the k-th real event, per method and N, with the number of cells."""
    if not len(ev_summary):
        return
    t = ev_summary.assign(cell=[f"{m:.1f} ({n})" for m, n in zip(ev_summary.median_cm, ev_summary.n)])
    t = t.assign(method=t.method.map(lambda m: METHOD_NAMES.get(m, m)))
    print("  error just after the ball's k-th real event (cm, median (cells)), predictions only:")
    print(t.pivot_table(index=["method", "n_frames"], columns="k", values="cell", aggfunc="first").to_string())


def forecast_summary(fc: pd.DataFrame, records: dict) -> pd.DataFrame:
    """Summary: per method and N, the median over shots of the mean final-position error (cm) of the
    balls that moved; plus the number of shots and the 'nothing moves' baseline (mean distance travelled, cm)."""
    per_shot = {m: d[d.moved].groupby(["shot", "n_frames"]).error_m.mean().unstack(0) * 100
                for m, d in fc.groupby("method")}
    summary = pd.concat({METHOD_NAMES.get(m, m): p.median(axis=1) for m, p in per_shot.items()}, axis=1)
    summary["shots"] = next(iter(per_shot.values())).notna().sum(axis=1)
    base = [np.linalg.norm(rec.final[t] - rec.start[t]) for rec in records.values() for t in rec.start
            if rec.final[t] is not None and moved(rec, t)]
    summary["baseline nothing moves"] = 100 * float(np.mean(base)) if base else np.nan
    summary.index.name = "frames seen"
    return summary


# ------------------------------------------------------------------------------------------------
# 5. Everything
# ------------------------------------------------------------------------------------------------

def run(videos: list, rc: RunConfig) -> dict:
    """Run the chosen stages on every video (same camera session: one pose). Returns a summary per video."""
    cfg = load_config()
    videos = [Path(v).resolve() for v in videos]
    needs_pixels = bool({"activity", "detect"} & set(rc.stages))   # track, shots and forecast read only CSV files
    for v in videos:
        if needs_pixels and not v.exists():
            raise PipelineError(f"video not found: {v}")
        require_session(v)
    if not Path(rc.camera).exists():
        raise PipelineError(f"camera file not found: {rc.camera} (scripts/calibrate_camera.py makes one)")
    cam = g.CameraModel.load(str(rc.camera))
    pose = ensure_pose(Path(rc.pose), cam, Path(rc.camera), rc.empty)
    summary = {}
    for video in videos:
        out = video_dir(video, rc.out_root)
        print(f"{video.name} -> {out}")
        info = dict(video=video.name)
        segs = stage_activity(video, cam, pose, cfg, rc, out) if "activity" in rc.stages else None
        if segs is None:
            if not (out / "activity_segments.csv").exists():
                raise PipelineError(f"{out / 'activity_segments.csv'} missing: run the activity stage first")
            segs = pd.read_csv(out / "activity_segments.csv")
        info["segments"] = len(segs)
        info["frames_kept"] = int((segs.stop - segs.start).sum())
        if "detect" in rc.stages:
            info["detect"] = stage_detect(video, segs, rc, out)
        if "track" in rc.stages:
            stage_track(segs, cfg, rc, out)
        if "shots" in rc.stages:
            info["shots"] = stage_shots(video, segs, rc, out)
        if "forecast" in rc.stages:
            stage_forecast(segs, cfg, rc, out)
            path = out / "forecast_vs_frames_summary.csv"
            info["forecast"] = pd.read_csv(path, index_col=0) if path.exists() else None
        summary[video.name] = info
    return summary


def print_summary(summary: dict) -> None:
    """The short report printed at the end of scripts/run_pipeline.py."""
    pd.set_option("display.width", 200)
    for name, info in summary.items():
        print(f"\n=== {name}: {info['segments']} segments, {info['frames_kept']} frames kept")
        d = info.get("detect")
        if d and d["frames"]:
            print(f"detected {d['frames']} frames this run: {d['per_frame']:.2f} s per frame per process, "
                  f"{d['wall']:.0f} s wall; searches {_fmt_stats(d['stats'], d['frames'])}")
        shots = info.get("shots")
        if shots is not None:
            print(f"{len(shots)} strikes, {int(shots.complete.sum())} complete, {int(shots.scored.sum())} scored, "
                  f"{int(shots.pocketed.sum())} balls pocketed")
            if len(shots):
                print(shots[["segment", "shot", "t_strike", "frame", "struck", "balls", "moved", "pocketed", "lost",
                             "complete", "scored"]].round(3).to_string(index=False))
        fc = info.get("forecast")
        if fc is not None:
            print("forecast error (cm), median over the scored shots:")
            print(fc.round(1).to_string())
