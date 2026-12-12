"""Drawing the forecast on the video: where every ball will roll and stop, drawn before it happens.

Two halves:

1. **The forecast as trajectories** (`forecast_paths`, `ForecastPaths`). simulation.forecast_paths makes a
   forecast exactly as the pipeline does (method A = forecast_after_frames, method B = forecast_from_state) and
   re-runs the same deterministic simulation to recover the trajectories:
     A  the estimated shot from the start positions, time 0 = the strike;
     B  the tracked state at tau_N = N / fps, time 0 = tau_N (before the struck ball's first hit B falls back
        on A, and so does the drawing).
   This module adds what the drawing needs: the class of every ball (for its colour), the balls whose track
   had already ended at tau_N without being seen to go into a pocket (`absent`: lost balls, which method B
   keeps at their last tracked position; they are not drawn), and a self-check: the re-simulated rest
   positions must equal the forecast's own (`resim_check_m`, 0 up to rounding) for the balls the forecast
   leaves on the table. A ball the forecast pockets is not compared: its sampled path stops where pooltool
   captures it, at the pocket mouth, while its final position is where pooltool parks it inside the pocket;
   the drawing marks the pocket instead.

2. **Drawing** (`draw_forecast`, `draw_tracks`, `draw_truth`, `draw_caption`, `draw_legend`). Pure functions:
   a frame in, a new frame out (the input is never modified). Table points are projected into the RAW frame
   with the calibrated camera and the table pose, at the height of the ball centre (z = R_cue for the cue
   ball, R_obj for the others; projected on the cloth plane z = 0 they would be drawn under the ball, about
   R tan(viewing angle) too close to the camera):

       raw pixel = distort( G . H_z . (x, y, 1) ),      H_z = K [r1  r2  z r3 + t]

   H_z maps a point (x, y) of the horizontal plane at height z to an undistorted pixel of the frame the pose
   was fitted on (geometry.homography_at_height). G (stabilise.Registrar) maps undistorted pixels of that frame
   to undistorted pixels of the current frame: it absorbs the few pixels the tripod moves when people walk
   near it. distort() re-applies the lens distortion (geometry.distort_px). G = None is the static pose
   (G = identity): then this is exactly geometry.table_to_pixel. It is the inverse of the mapping the
   detector used to turn (u, v) into (x, y) (stabilise.pixel_to_table_moved).

   The frame may be a downscaled copy of the raw frame (e.g. 4K -> 1080p, `scale` = 0.5): points are projected
   in raw pixels, multiplied by `scale`, and drawn at the output resolution (anti-aliased, sub-pixel positions
   with cv2's `shift`), so line widths are those of the output. Every line has a dark halo drawn under it (a
   light one under black), so it stays visible on the blue cloth, on the balls and on a player's arm.

3. **Top-view diagram** (`topview_camera`, `topview_background`, `draw_balls`, `side_by_side`): the same
   drawings seen from straight above, through a virtual camera (see the section at the end).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields

import cv2
import numpy as np

from pool import geometry as g
from pool import simulation as sim

# ------------------------------------------------------------------------------------------------
# Styles (BGR). Sizes are given for a 1080-line output and scaled with the output height.
#
# Visual convention (one look tells the forecast from reality):
#   FORECAST = DASHED, in the ball's colour, with a dark halo: the path still to come, a hollow ring at the
#              predicted rest position (a little larger than the ball), a ring + cross on a pocket the forecast
#              sends the ball into.
#   REAL     = SOLID: a thin line for the path really followed so far (the tracks), and once the shot is over
#              a ring with a filled centre dot on the true rest position, joined to the forecast ring by a thin
#              white line labelled with the error in cm.
# ------------------------------------------------------------------------------------------------

BALL_COLOURS = {"cue": (245, 245, 245), "red": (40, 40, 235), "yellow": (0, 215, 255), "black": (35, 35, 35)}
OTHER_COLOUR = (255, 120, 255)                  # a class without its own colour (numbered balls 1..15)
OUTLINE_DARK = (15, 15, 15)
OUTLINE_LIGHT = (230, 230, 230)                 # halo under black lines (a dark halo would not show)
ERROR_COLOUR = (255, 255, 255)
SHIFT = 4                                       # cv2 sub-pixel bits: coordinates * 16
MOVE_THRESHOLD = 0.01                           # m: a ball the forecast moves by less than this is not drawn
DASH, GAP = 20.0, 12.0                          # px at 1080 lines: forecast dashes
LABEL_NEAR = 0.20                               # m: label rest rings when two balls of one colour end this close


def ball_colour(cls: str) -> tuple:
    return BALL_COLOURS.get(str(cls), OTHER_COLOUR)


def outline_colour(cls: str) -> tuple:
    return OUTLINE_LIGHT if str(cls) == "black" else OUTLINE_DARK


def ball_height(cls: str, R_obj: float, R_cue: float) -> float:
    """Height of the ball centre above the cloth (= its radius): the cue ball of the red/yellow set is smaller."""
    return R_cue if str(cls) == "cue" else R_obj


def _k(img) -> float:
    """Size factor of the output frame relative to 1080 lines."""
    return img.shape[0] / 1080.0


# ------------------------------------------------------------------------------------------------
# Projection
# ------------------------------------------------------------------------------------------------

def project(xy, cam: g.CameraModel, pose: g.TablePose, z: float, G: np.ndarray | None = None) -> np.ndarray:
    """(N, 2) table points (m) at height z -> (N, 2) RAW pixels of the current frame: distort(G H_z (x, y, 1)).
    G = None: the static pose, geometry.table_to_pixel."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    if G is None:
        return g.table_to_pixel(xy, cam, pose, z)
    M = np.asarray(G, float) @ g.homography_at_height(cam, pose, z)
    return g.distort_px(g.apply_homography(M, xy), cam)


def ball_radius_at(xy, cam: g.CameraModel, pose: g.TablePose, r_ball: float) -> float:
    """Apparent radius (raw pixels) of a ball of radius r_ball whose centre is at table point xy
    (geometry.ball_radius_px at the static projection of that point: f r / sqrt(d^2 - r^2), d = distance to
    the camera centre). The registration G moves a ball by a few pixels; it does not change its size."""
    return float(g.ball_radius_px(g.table_to_pixel(np.reshape(xy, (1, 2)), cam, pose, r_ball), cam, pose, r_ball)[0])


# ------------------------------------------------------------------------------------------------
# Primitives, all in OUTPUT pixels (q = raw pixels * scale)
# ------------------------------------------------------------------------------------------------

def _pts(q) -> np.ndarray:
    """Output-pixel coordinates for cv2 drawing with SHIFT fractional bits."""
    return np.round(np.asarray(q, float) * (1 << SHIFT)).astype(np.int32)


def _halo(width: float) -> int:
    return int(round(width)) + max(3, int(round(0.9 * width)))


def _solid(img, q, colour, outline, width: float, closed: bool = False) -> None:
    """Solid polyline with a halo drawn under it (in place)."""
    if len(q) < 2:
        return
    p = _pts(q).reshape(-1, 1, 2)
    cv2.polylines(img, [p], closed, outline, _halo(width), cv2.LINE_AA, SHIFT)
    cv2.polylines(img, [p], closed, colour, max(1, int(round(width))), cv2.LINE_AA, SHIFT)


def _dash_pieces(q: np.ndarray, dash: float, gap: float) -> list:
    """Cut a polyline into dashes: walk along its arc length s and keep the parts with (s mod (dash + gap)) < dash.
    Each dash is returned as a short polyline (it can turn a corner, e.g. at a cushion)."""
    q = np.asarray(q, float)
    if len(q) < 2:
        return []
    seg = np.linalg.norm(np.diff(q, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] <= 0:
        return []
    pieces = []
    start = 0.0
    while start < s[-1]:
        end = min(start + dash, s[-1])
        inner = (s > start) & (s < end)
        piece = np.vstack([[np.interp(start, s, q[:, 0]), np.interp(start, s, q[:, 1])], q[inner],
                           [np.interp(end, s, q[:, 0]), np.interp(end, s, q[:, 1])]])
        pieces.append(piece)
        start += dash + gap
    return pieces


def _dashed(img, q, colour, outline, width: float, k: float, dash: float = DASH, gap: float = GAP) -> None:
    """Dashed polyline (in place): all the halos first, then all the dashes, so a halo never covers a dash."""
    ps = [_pts(p).reshape(-1, 1, 2) for p in _dash_pieces(q, dash * k, gap * k)]
    if not ps:
        return
    cv2.polylines(img, ps, False, outline, _halo(width), cv2.LINE_AA, SHIFT)
    cv2.polylines(img, ps, False, colour, max(1, int(round(width))), cv2.LINE_AA, SHIFT)


def _ring_points(c, r: float, n: int = 72) -> np.ndarray:
    a = np.linspace(0, 2 * np.pi, n + 1)
    return np.column_stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a)])


def _dot(img, q, k: float, colour, outline) -> None:
    """Filled centre dot with a halo (in place)."""
    c = tuple(int(v) for v in _pts(q))
    cv2.circle(img, c, int(round(3.5 * k * (1 << SHIFT))), outline, -1, cv2.LINE_AA, SHIFT)
    cv2.circle(img, c, int(round(2.5 * k * (1 << SHIFT))), colour, -1, cv2.LINE_AA, SHIFT)


def _cross(img, q, d: float, colour, outline, k: float) -> None:
    """An X of half-size d centred on q (output pixels), with a halo."""
    for s in (1, -1):
        _solid(img, np.array([[q[0] - d, q[1] - s * d], [q[0] + d, q[1] + s * d]]), colour, outline, 2.5 * k)


def _text(img, text, org, size: float, colour=(255, 255, 255), outline=OUTLINE_DARK) -> None:
    """Text with a dark border (org = bottom-left, output pixels)."""
    k = _k(img)
    org = (int(round(org[0])), int(round(org[1])))
    fs = 0.6 * size * k
    th = max(1, int(round(1.5 * size * k)))
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, fs, outline, th + max(3, int(round(3.5 * k))), cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, fs, colour, th, cv2.LINE_AA)


def _text_size(img, text, size: float):
    k = _k(img)
    return cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6 * size * k, max(1, int(round(1.5 * size * k))))[0]


def _box(img, x0, y0, x1, y1, alpha: float = 0.35) -> None:
    """Darken a rectangle (in place) under a caption or legend."""
    x0, y0 = max(0, int(x0)), max(0, int(y0))
    x1, y1 = min(img.shape[1], int(x1)), min(img.shape[0], int(y1))
    img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * alpha).astype(img.dtype)


# ------------------------------------------------------------------------------------------------
# The forecast as trajectories
# ------------------------------------------------------------------------------------------------

@dataclass
class ForecastPaths(sim.ForecastPaths):
    """simulation.ForecastPaths (method, n_frames, tau0, tau, paths, final, pocketed, errors, errors_rest,
    pocket_ok, shot) plus what the drawing needs:
      cls     ball id -> class ('cue', 'red', ...), for the colours and the ball-centre height;
      absent  ids of the balls whose track had ended at tau_N without a pocket (lost): not drawn;
      resim_check_m  max |re-simulated rest - forecast's rest| over the balls the forecast leaves on the table;
      fps     frame rate of the video (the forecast is available at tau_made = n_frames / fps after the strike).
    Ball ids are strings (track ids), times are in seconds after the strike."""
    cls: dict = field(default_factory=dict)
    absent: list = field(default_factory=list)
    resim_check_m: float = 0.0
    fps: float = 60.0

    @property
    def tau_made(self) -> float:
        """When the forecast becomes available: N frames after the strike."""
        return self.n_frames / self.fps

    @property
    def start(self) -> dict:
        """Ball id -> position at the first sample (tau0)."""
        return {b: p[0] for b, p in self.paths.items()}

    def moving(self, threshold: float = MOVE_THRESHOLD) -> list:
        """Ids of the balls the forecast moves (a sample farther than `threshold` from the first one), except the
        `absent` ones: a ball that has left the table is not forecast, whatever the simulation did with it."""
        gone = {str(b) for b in self.absent}
        return [b for b, p in self.paths.items()
                if str(b) not in gone and len(p) and np.max(np.linalg.norm(p - p[0], axis=1)) > threshold]

    def at(self, tau_now: float) -> dict:
        """Predicted position of every ball at tau_now (s after the strike), linear between samples."""
        t = np.clip(tau_now, self.tau[0], self.tau[-1])
        return {b: np.array([np.interp(t, self.tau, p[:, 0]), np.interp(t, self.tau, p[:, 1])])
                for b, p in self.paths.items()}

    def to_json(self) -> dict:
        """A JSON-serialisable dict (lists and floats), read back by from_json."""
        d = {f.name: getattr(self, f.name) for f in fields(self)}
        d["tau"] = np.asarray(self.tau, float).tolist()
        for key in ("paths", "final"):
            d[key] = {str(b): np.asarray(v, float).tolist() for b, v in d[key].items()}
        for key in ("errors", "errors_rest"):
            d[key] = {str(b): float(v) for b, v in d[key].items()}
        d["pocket_ok"] = {str(b): bool(v) for b, v in self.pocket_ok.items()}
        d["shot"] = None if self.shot is None else asdict(self.shot)
        return d

    @classmethod
    def from_json(cls, d: dict) -> "ForecastPaths":
        d = dict(d)
        d["tau"] = np.asarray(d["tau"], float)
        d["paths"] = {b: np.asarray(p, float).reshape(-1, 2) for b, p in d["paths"].items()}
        d["final"] = {b: np.asarray(v, float) for b, v in d["final"].items()}
        d["shot"] = None if d.get("shot") is None else sim.Shot(**d["shot"])
        return cls(**d)


def forecast_paths(record, n_frames: int, method: str, physics: sim.Physics, table, R: float,
                   fps: float = 60.0, dt: float = 1 / 120) -> ForecastPaths:
    """The forecast of one tracked shot (tracking.ShotRecord) after n_frames, as the pipeline makes it, with its
    simulated trajectories (simulation.forecast_paths), the ball classes, the absent balls and the self-check
    (module docstring)."""
    fp = sim.forecast_paths(record, n_frames, method, physics, table, R, fps, dt)
    cls = {str(t): str(c) for t, c in record.tracks.groupby("track").cls.first().items()}
    absent = []
    if fp.tau0 > 0:          # simulated from the tracked state at tau_N: balls already gone are not drawn
        absent = [b for b in sim.ended_tracks(record.tracks, record.t_strike + fp.tau0) if b in fp.paths]
    check = max((float(np.linalg.norm(p[-1] - fp.final[b])) for b, p in fp.paths.items()
                 if b in fp.final and b not in fp.pocketed and b not in absent), default=0.0)
    return ForecastPaths(**{f.name: getattr(fp, f.name) for f in fields(fp)},
                         cls={b: cls.get(b, "?") for b in fp.paths}, absent=absent, resim_check_m=check, fps=fps)


# ------------------------------------------------------------------------------------------------
# Drawing (pure: frame in, new frame out). Style: see "Visual convention" at the top.
# ------------------------------------------------------------------------------------------------

def ball_names(fc: ForecastPaths) -> dict:
    """Short labels tying a forecast ring to its ball when the colour alone is ambiguous: {ball id: 'red 2'} for
    the balls of a class that has two or more moving balls whose forecast rest positions are within LABEL_NEAR
    of each other; other balls get no label (their colour is enough). Numbered by track id within the class."""
    moving = fc.moving()
    names = {}
    for cls in sorted({fc.cls.get(b, "?") for b in moving}):
        same = sorted((b for b in moving if fc.cls.get(b) == cls), key=lambda b: (len(b), b))
        if len(same) < 2:
            continue
        close = any(np.linalg.norm(fc.final[a] - fc.final[b]) < LABEL_NEAR for i, a in enumerate(same)
                    for b in same[i + 1:] if a in fc.final and b in fc.final)
        if close:
            names.update({b: f"{cls} {i + 1}" for i, b in enumerate(same)})
    return names


def _rest_radius(r_px: float, scale: float, k: float) -> float:
    """Forecast ring radius (output px): 1.3 ball radii + 3 px, so it shows around a ball sitting there."""
    return 1.3 * r_px * scale + 3 * k


def draw_forecast(img: np.ndarray, fc: ForecastPaths, cam, pose, R_obj: float, R_cue: float,
                  tau_now: float | None = None, G: np.ndarray | None = None, scale: float = 1.0,
                  pockets: list | None = None, highlight: float = 0.0) -> np.ndarray:
    """The forecast on a copy of `img`, DASHED, for the balls it moves:
      - the predicted path from tau_now (default: when the forecast was made) to the rest position: only the
        part still to come, so the line runs ahead of the real ball;
      - the predicted rest position: a hollow ring a little larger than the ball's projected size, labelled
        ('red 2') when two balls of one colour end close together; a ball the forecast pockets gets a ring and
        a cross on the pocket centre (cloth plane, z = 0) and the pocket's name instead.
    pockets: pool.table.Pocket list (for the pocket centres). highlight in [0, 1] thickens everything
    (1 = twice as thick): set it just after the forecast changed, so the update is seen. Balls the forecast does
    not move (< MOVE_THRESHOLD) are not drawn."""
    out = img.copy()
    k = _k(out)
    grow = 1.0 + float(np.clip(highlight, 0.0, 1.0))
    tau_now = fc.tau_made if tau_now is None else float(tau_now)
    centres = {p.name: p.centre for p in (pockets or [])}
    names = ball_names(fc)
    now_all = fc.at(tau_now)
    for bid in fc.moving():
        cls = fc.cls.get(bid, "?")
        z = ball_height(cls, R_obj, R_cue)
        col, dark = ball_colour(cls), outline_colour(cls)
        keep = fc.tau > tau_now
        if keep.any():
            seg = np.vstack([now_all[bid][None], fc.paths[bid][keep]])
            _dashed(out, project(seg, cam, pose, z, G) * scale, col, dark, 4.0 * k * grow, k)
        if bid in fc.pocketed and fc.pocketed[bid] in centres:
            c = np.asarray(centres[fc.pocketed[bid]], float)
            q = project(c, cam, pose, 0.0, G).ravel() * scale
            rr = _rest_radius(ball_radius_at(c, cam, pose, z), scale, k)
            _dashed(out, _ring_points(q, rr), col, dark, 3.0 * k * grow, k, dash=8, gap=6)
            _cross(out, q, 0.7 * rr, col, dark, k)
            _text(out, f"into {fc.pocketed[bid]}", (q[0] + rr + 4 * k, q[1] - rr), 1.3, col, dark)
        else:
            end = fc.paths[bid][-1]
            q = project(end, cam, pose, z, G).ravel() * scale
            rr = _rest_radius(ball_radius_at(end, cam, pose, z), scale, k)
            _dashed(out, _ring_points(q, rr), col, dark, 3.5 * k * grow, k, dash=8, gap=6)
            if bid in names:
                _text(out, names[bid], (q[0] + rr + 4 * k, q[1] - 0.5 * rr), 1.2, col, dark)
    return out


def draw_tracks(img: np.ndarray, tracks, frame_now: int, cam, pose, R_obj: float, R_cue: float,
                G: np.ndarray | None = None, scale: float = 1.0, frame_from: int | None = None,
                opacity: float = 0.75) -> np.ndarray:
    """The path REALLY followed so far, a thin SOLID line per track in the ball's colour (on a copy of img), from
    the tracks (columns track, frame, x, y, cls: the Kalman filter's positions), frames frame_from .. frame_now.
    G should be the CURRENT frame's registration: the path is drawn where those table points are now.
    Drawn at `opacity` (blended with the frame) so it stays behind the forecast."""
    out = img.copy()
    k = _k(out)
    sel = tracks.frame <= frame_now
    if frame_from is not None:
        sel &= tracks.frame >= frame_from
    for _, t in tracks[sel].groupby("track"):
        if len(t) < 2:
            continue
        cls = str(t.cls.iloc[0])
        uv = project(t[["x", "y"]].to_numpy(float), cam, pose, ball_height(cls, R_obj, R_cue), G)
        _solid(out, uv * scale, ball_colour(cls), outline_colour(cls), 2.0 * k)
    return out if opacity >= 1 else cv2.addWeighted(out, opacity, img, 1 - opacity, 0)


def draw_truth(img: np.ndarray, fc: ForecastPaths, real_final: dict, cam, pose, R_obj: float, R_cue: float,
               G: np.ndarray | None = None, scale: float = 1.0, real_pocketed: dict | None = None) -> np.ndarray:
    """Forecast against truth once the shot is over (on a copy of img), SOLID: for every ball the forecast moves
    or that really moved, a ring with a filled centre dot at the TRUE rest position (real_final: id -> (x, y),
    None if pocketed or lost), a thin white line from the forecast rest position to it, and a label with the
    error in cm (simulation.score_forecast's `errors`); a ball pocketed in the forecast or in reality
    (real_pocketed: id -> pocket name) is labelled 'pocket ok' / 'pocket wrong' instead."""
    out = img.copy()
    k = _k(out)
    real_pocketed = {str(b): p for b, p in (real_pocketed or {}).items()}
    real = {str(b): (None if v is None else np.asarray(v, float)) for b, v in real_final.items()}
    names = ball_names(fc)
    start = fc.start
    labels = []
    shown = set(fc.moving()) | {b for b, v in real.items()
                                if v is not None and b in start and np.linalg.norm(v - start[b]) > MOVE_THRESHOLD}
    for bid in sorted(shown):
        xy = real.get(bid)
        if xy is None:
            continue
        cls = fc.cls.get(bid, "?")
        z = ball_height(cls, R_obj, R_cue)
        col, dark = ball_colour(cls), outline_colour(cls)
        q = project(xy, cam, pose, z, G).ravel() * scale
        r = ball_radius_at(xy, cam, pose, z) * scale
        if bid in fc.pocketed or bid in real_pocketed:
            label = "pocket ok" if fc.pocket_ok.get(bid) else "pocket wrong"
        elif bid in fc.final:
            qf = project(fc.final[bid], cam, pose, z, G).ravel() * scale
            if np.linalg.norm(q - qf) > r + 2:
                _solid(out, np.vstack([qf, q]), ERROR_COLOUR, OUTLINE_DARK, 2.0 * k)
            err = fc.errors.get(bid, float(np.linalg.norm(fc.final[bid] - xy)))
            label = f"{100 * err:.0f} cm"
        else:
            continue
        _solid(out, _ring_points(q, r + 2 * k), col, dark, 2.5 * k, closed=True)
        _dot(out, q, k, col, dark)
        if bid in names:
            label = f"{names[bid]}: {label}"
        labels.append((q, r, label, col))
    # labels to the lower right of the true position, moved down while they overlap one already placed
    placed = []
    for q, r, label, col in labels:
        tw, th = _text_size(out, label, 1.4)
        x, y = q[0] + r + 8 * k, q[1] + r + th + 6 * k
        while any(x < X1 and X0 < x + tw and y - th - 6 * k < Y1 and Y0 < y + 6 * k for X0, Y0, X1, Y1 in placed):
            y += th + 10 * k
        placed.append((x, y - th - 6 * k, x + tw, y + 6 * k))
        _box(out, x - 4 * k, y - th - 6 * k, x + tw + 4 * k, y + 6 * k, alpha=0.45)
        cv2.rectangle(out, (int(x - 10 * k), int(y - th - 6 * k)), (int(x - 4 * k), int(y + 6 * k)), col, -1)
        _text(out, label, (x, y), 1.4, ERROR_COLOUR)
    return out


def draw_caption(img: np.ndarray, lines: list, colours: list | None = None, sizes: list | None = None) -> np.ndarray:
    """A few lines of text on a darkened box in the top-left corner (on a copy of img). colours / sizes: one per
    line (default white, size 1.4); a bigger first line reads on a phone."""
    out = img.copy()
    k = _k(out)
    sizes = sizes or [1.4] * len(lines)
    colours = colours or [None] * len(lines)
    pad = 14 * k
    steps = [30 * k * z for z in sizes]
    w = max((_text_size(out, s, z)[0] for s, z in zip(lines, sizes)), default=0) + 2 * pad
    x0 = y0 = 20 * k
    _box(out, x0, y0, x0 + w, y0 + sum(steps) + pad)
    y = y0 + pad
    for s, c, z, st in zip(lines, colours, sizes, steps):
        _text(out, s, (x0 + pad, y + 0.72 * st), z, c or (255, 255, 255))
        y += st
    return out


def draw_legend(img: np.ndarray, truth: bool = False) -> np.ndarray:
    """Key in the top-right corner, big enough for a phone: 'FORECAST' = dashed line + dashed ring, 'REAL' = solid
    line (+ solid ring and dot at the rest position once the shot is over: truth=True)."""
    out = img.copy()
    k = _k(out)
    size = 2.0
    rows = [("FORECAST", "dashed"), ("REAL", "solid")]
    step, pad = 58 * k, 14 * k
    sample = 130 * k
    w = sample + 3 * pad + max(_text_size(out, r[0], size)[0] for r in rows)
    x0, y0 = out.shape[1] - 20 * k - w, 20 * k
    _box(out, x0, y0, x0 + w, y0 + len(rows) * step + pad)
    white = (240, 240, 240)
    for i, (text, kind) in enumerate(rows):
        yc = y0 + pad + (i + 0.5) * step
        a = np.array([x0 + pad, yc])
        b = np.array([x0 + pad + sample - 34 * k, yc])
        ring = np.array([x0 + pad + sample - 14 * k, yc])
        if kind == "dashed":
            _dashed(out, np.vstack([a, b]), white, OUTLINE_DARK, 4.0 * k, k)
            _dashed(out, _ring_points(ring, 13 * k), white, OUTLINE_DARK, 3.0 * k, k, dash=8, gap=6)
        else:
            _solid(out, np.vstack([a, b]), white, OUTLINE_DARK, 2.0 * k)
            if truth:
                _solid(out, _ring_points(ring, 11 * k), white, OUTLINE_DARK, 2.5 * k, closed=True)
                _dot(out, ring, k, white, OUTLINE_DARK)
        _text(out, text, (x0 + 2 * pad + sample, yc + 12 * k), size)
    return out


# ------------------------------------------------------------------------------------------------
# Top-view diagram: the same drawings, seen from straight above
# ------------------------------------------------------------------------------------------------
#
# Everything above draws through project(xy, cam, pose, z): table metres -> pixels of a camera. So a top-view
# diagram needs no new drawing code, only another camera: a pinhole camera straight above the table centre,
# looking down, without distortion, so far away that the projection is orthographic for our purposes.
#   Camera frame: X to the right (table x), Y down (minus table y), Z away from the camera (minus table z):
#       X_cam = R X_table + t,   R = diag(1, -1, -1),   t = (-L/2, W/2, H)
#   Pinhole: u = f X / Z + cx with Z = H - z. With f = ppm H:
#       u = ppm (x - L/2) / (1 - z/H) + cx
#   For H = 1000 m and a ball centre at z = 25 mm the factor 1 / (1 - z/H) is 1.000025: a point 1 m from the
#   centre moves by 0.025 mm. The diagram is the true plan of the table at `ppm` pixels per metre, and
#   geometry.ball_radius_px gives ppm R for the balls (f R / d with d = H).
# The background is the empty table of the real camera warped to the cloth plane: the real cloth, cushions and
# pockets, with no ball on it. The balls are DRAWN at their tracked positions (a ball in a warped picture would
# smear over 2-3 diameters, because it is not in the cloth plane).

def topview_camera(L: float, W: float, ppm: float = 600.0, margin: float = 0.10, height: float = 1000.0):
    """(CameraModel, TablePose, (width, height)) of the virtual top-view camera: table (x, y) at any height ->
    pixel (u, v) = ((x + margin) ppm - 0.5, (W + margin - y) ppm - 0.5), a picture of the playing area with
    `margin` metres around it."""
    w, h = int(round((L + 2 * margin) * ppm)), int(round((W + 2 * margin) * ppm))
    f = ppm * height
    K = np.array([[f, 0.0, (L / 2 + margin) * ppm - 0.5], [0.0, f, (W / 2 + margin) * ppm - 0.5], [0.0, 0.0, 1.0]])
    cam = g.CameraModel(K=K, dist=np.zeros(5), image_size=(w, h))
    pose = g.TablePose(R=np.diag([1.0, -1.0, -1.0]), t=np.array([-L / 2, W / 2, height]), length=L, width=W)
    return cam, pose, (w, h)


def topview_background(empty_bgr: np.ndarray, cam, pose, ppm: float = 600.0, margin: float = 0.10) -> np.ndarray:
    """The empty table (raw frame `empty_bgr` of the real camera `cam`, `pose`) warped to the cloth plane z = 0,
    in the pixel layout of topview_camera: the diagram's background. Inverse warp: for every pixel (u, v) of
    the diagram, its table point x = (u + 0.5) / ppm - margin, y = W + margin - (v + 0.5) / ppm, projected into
    the raw frame (project at z = 0) and sampled bilinearly (cv2.remap)."""
    L, W = pose.length, pose.width
    w, h = int(round((L + 2 * margin) * ppm)), int(round((W + 2 * margin) * ppm))
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    xy = np.column_stack([((u + 0.5) / ppm - margin).ravel(), (W + margin - (v + 0.5) / ppm).ravel()])
    uv = project(xy, cam, pose, 0.0)
    mu = uv[:, 0].reshape(h, w).astype(np.float32)
    mv = uv[:, 1].reshape(h, w).astype(np.float32)
    return cv2.remap(empty_bgr, mu, mv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def draw_balls(img: np.ndarray, tracks, frame_now: int, cam, pose, R_obj: float, R_cue: float,
               G: np.ndarray | None = None, scale: float = 1.0, max_age: int = 30,
               rest: dict | None = None) -> np.ndarray:
    """Every tracked ball as a filled disc of its true projected size at its position on frame_now (on a copy):
    the track's row of that frame (the Kalman filter's position, also while it coasts), or its last row if it is
    at most max_age frames old. For the top-view diagram, where the balls are not in the picture.
    rest (optional): track id -> rest position (x, y) or None, e.g. ShotRecord.final. A track that has ENDED
    (rows before frame_now, none in the last max_age frames) is then drawn at its rest position: a shot's tracks
    stop shortly after the last ball stops, but the video goes on and the balls are still there. None (pocketed
    or lost) or a track not in `rest`: not drawn."""
    out = img.copy()
    k = _k(out)
    seen = tracks[tracks.frame <= frame_now]
    recent = seen.frame > frame_now - max_age
    rest = {str(b): v for b, v in (rest or {}).items()}
    for tid, t in seen.groupby("track"):
        cls = str(t.cls.iloc[0])
        alive = recent[t.index]
        if alive.any():
            r = t[alive].iloc[-1]
            xy = (r.x, r.y)
        elif rest.get(str(tid)) is not None:
            xy = tuple(np.asarray(rest[str(tid)], float))
        else:
            continue
        z = ball_height(cls, R_obj, R_cue)
        c = project(np.array([xy], float), cam, pose, z, G)[0] * scale
        rad = ball_radius_at(xy, cam, pose, z) * scale
        centre = tuple(int(v) for v in _pts(c))
        cv2.circle(out, centre, int(round((rad + 1.2 * k) * (1 << SHIFT))), outline_colour(cls), -1, cv2.LINE_AA, SHIFT)
        cv2.circle(out, centre, int(round(rad * (1 << SHIFT))), ball_colour(cls), -1, cv2.LINE_AA, SHIFT)
    return out


def side_by_side(left: np.ndarray, right: np.ndarray, gap: int = 8) -> np.ndarray:
    """left | right in one picture of left's height: right is resized to left's width (aspect kept; to left's
    height if it would be taller) and centred vertically on black."""
    h, w = left.shape[:2]
    rh = int(round(right.shape[0] * w / right.shape[1]))
    r = cv2.resize(right, (w, rh), interpolation=cv2.INTER_AREA if rh < right.shape[0] else cv2.INTER_LINEAR)
    if rh > h:
        rw = int(round(right.shape[1] * h / right.shape[0]))
        r = cv2.resize(right, (rw, h), interpolation=cv2.INTER_AREA)
        rh = h
    panel = np.zeros((h, w, 3), np.uint8)
    y0, x0 = (h - rh) // 2, (w - r.shape[1]) // 2
    panel[y0:y0 + rh, x0:x0 + r.shape[1]] = r
    return np.hstack([left, np.zeros((h, gap, 3), np.uint8), panel])
