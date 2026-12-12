"""Draw the forecast on the video of one scored shot (pool.overlay): where every ball will stop, drawn before it
happens.

    python scripts/overlay_forecast.py <run folder> --shot K [--method state|strike|both] [--freeze-at N]
           [--video VIDEO] [--pose POSE] [--camera CAMERA] [--stills 8,32,96,192] [--side-by-side]
           [--workers 2] [--dest FOLDER] [--force]

<run folder> is a folder written by scripts/run_pipeline.py, outputs/<session>/<recording>/ (with
activity_segments.csv, shots.csv and the shot_f<a>-<b>_tracks / _events / _table_xy files). --shot is the shot
number of its shots.csv, and the shot must be scored. The shot list is rebuilt from the tracks exactly as the
pipeline builds it (pipeline.load_shots) and compared with shots.csv (strike times, struck ball, scored): if
they differ the script stops, so a shot is never drawn under a wrong number.

The video (default data/raw/<raw folder of the session>/<recording>.mp4), the table pose (default
data/calib/<session>_<recording>_pose.json) and the camera model are those of the run. The frame the pose was
fitted on (its empty table) is read from the video named in the pose file; when that file is not under
data/raw/, from --video if it is the same recording.

Method: "state" = B (simulate from the tracked state at frame N), "strike" = A (shot estimated from the strike),
"both" = one video each. Physics, table and pockets are those of the pipeline (simulation.Physics()).

What it writes, in <run folder>/overlay/ (or --dest):
  shot<K>_<method>.mp4             1080p video, from --before s before the strike to --after s after the last
                                   ball stops, cropped around the table. Nothing is drawn before the strike;
                                   N frames after it the forecast made with those N frames appears, updated at
                                   every N of pipeline.FORECAST_FRAMES (2, 4, 8, ... 192); with --freeze-at N only
                                   that forecast is shown (file shot<K>_<method>_N<N>.mp4). Once every ball has
                                   stopped, the true rest positions and the error per ball (cm) are added.
                                   --side-by-side: camera view | top-view diagram (file ..._sbs.mp4).
  shot<K>_<method>_N<n>.jpg        stills: the frame n frames after the strike with that forecast (--stills)
  shot<K>_<method>_final_N<n>.jpg  the last frame: the forecast after n frames, the truth and the errors
  shot<K>_<method>_forecasts.json  the forecasts with their trajectories (overlay.ForecastPaths), reused when the
                                   same shot is drawn again (--force recomputes them)
  shot<K>_G.npz                    the camera-motion registration G of every frame (stabilise.Registrar), reused
  shot<K>_projection_check.csv     per tracked detection: pixel distance between its table position projected
                                   back into the frame (static pose and with G) and the detector's (u, v)

Example, the validation video (pipeline outputs in outputs/2026-12-02_redyellow_tripod/shot_002/):
  python scripts/overlay_forecast.py outputs/2026-12-02_redyellow_tripod/shot_002 --shot 0 --side-by-side
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from pool import geometry as g
from pool import overlay as ov
from pool import pipeline as pl
from pool import simulation as sim
from pool import stabilise as st
from pool.io import ROOT, SESSIONS_CSV, load_config, read_frame

FPS = 60.0
CACHE_VERSION = 1
FORECAST_COLOUR = (120, 230, 255)            # caption line naming the forecast (light amber, BGR)
FLASH = 0.3                                  # s: the forecast is drawn thicker for this long after an update


# ------------------------------------------------------------------------------------------------
# Inputs: video, pose, shot list
# ------------------------------------------------------------------------------------------------

def default_video(out_dir: Path) -> Path:
    """data/raw/<raw folder of the session>/<recording>.mp4 for a run folder outputs/<session>/<recording>/."""
    session, recording = out_dir.parent.name, out_dir.name
    rows = pd.read_csv(SESSIONS_CSV, dtype=str).fillna("")
    row = rows[rows.session == session]
    if not len(row):
        raise SystemExit(f"session {session} is not in data/sessions.csv: pass --video")
    return ROOT / "data" / "raw" / (row.raw_folder.iloc[0] or session) / f"{recording}.mp4"


def pose_reference(pose_path: Path, video: Path) -> np.ndarray:
    """The frame the pose was fitted on (the empty table; `video` and `frames` of the pose file). When the pose's
    video is not under the repository root, --video is used if it is the same recording (same folder and file
    name)."""
    info = json.loads(Path(pose_path).read_text())
    ref_video = ROOT / info["video"]
    if not ref_video.exists():
        if Path(info["video"]).parts[-2:] != Path(video).parts[-2:]:
            raise SystemExit(f"the pose's reference video {ref_video} is missing (and --video is another recording)")
        ref_video = Path(video)
    return read_frame(ref_video, info["frames"][0])


def registrar(ref: np.ndarray, cam: g.CameraModel, pose: g.TablePose) -> st.Registrar:
    """Camera-motion registration against the pose's frame, with features on the rails only: the ring from 3 cm
    inside to 15 cm outside the cushion noses (the same ring as pipeline.registrar_for, used by the detection)."""
    ring = (g.table_mask(cam, pose, ref.shape, z=0.0, margin=-0.15)
            & ~g.table_mask(cam, pose, ref.shape, z=0.0, margin=0.03))
    return st.Registrar(ref, ring, cam)


def shots_table_of(shots: list) -> pd.DataFrame:
    """t_strike, struck class and scored of a shot list (pipeline.load_shots), as in shots.csv."""
    rows = []
    for _, rec in shots:
        cls = rec.tracks.groupby("track").cls.first() if len(rec.tracks) else pd.Series(dtype=object)
        rows.append(dict(t_strike=float(rec.t_strike), struck=str(cls.get(rec.struck, "?")),
                         scored=bool(pl.scored(rec))))
    return pd.DataFrame(rows, columns=["t_strike", "struck", "scored"])


def compare_shot_lists(mine: pd.DataFrame, run: pd.DataFrame, tol: float = 1e-6) -> list:
    """Differences (list of strings, empty = same list) between a rebuilt shot list and the run's shots.csv:
    number of shots, then per shot number the strike time (|dt| > tol s), the struck ball's class (not compared
    when either is '?': shots.csv takes it from the events for a shot without participant tracks) and scored."""
    diffs = []
    if len(mine) != len(run):
        diffs.append(f"{len(mine)} shots rebuilt, {len(run)} in shots.csv")
    for k in range(min(len(mine), len(run))):
        a, b = mine.iloc[k], run.iloc[k]
        if abs(float(a.t_strike) - float(b.t_strike)) > tol:
            diffs.append(f"shot {k}: strike {a.t_strike:.3f} s vs {b.t_strike:.3f} s in shots.csv")
        elif "?" not in (str(a.struck), str(b.struck)) and str(a.struck) != str(b.struck):
            diffs.append(f"shot {k}: struck {a.struck} vs {b.struck} in shots.csv")
        elif bool(a.scored) != bool(b.scored):
            diffs.append(f"shot {k}: scored {bool(a.scored)} vs {bool(b.scored)} in shots.csv")
    return diffs


def run_shots(out_dir: Path) -> list:
    """The shot list [(segment row, ShotRecord)] of a run folder, numbered as its shots.csv (checked)."""
    csv = out_dir / "shots.csv"
    if not csv.exists():
        raise SystemExit(f"{csv} is missing: run the pipeline's shots stage first")
    shots = pl.load_shots(pd.read_csv(out_dir / "activity_segments.csv"), out_dir)
    diffs = compare_shot_lists(shots_table_of(shots), pd.read_csv(csv))
    if diffs:
        raise SystemExit("the rebuilt shot list differs from the run's shots.csv, so the shot numbers would be "
                         "wrong:\n  " + "\n  ".join(diffs[:8]) + "\n(are the tracks newer than shots.csv?)")
    print(f"shot list: {len(shots)} shots, identical to shots.csv")
    return shots


# ------------------------------------------------------------------------------------------------
# Forecasts (computed in worker processes, cached in a JSON file)
# ------------------------------------------------------------------------------------------------

def forecast_job(args) -> dict:
    """One forecast with its trajectories, as the pipeline's forecast stage makes it (simulation.Physics(), our
    table and pockets, one ball radius = the mean of both): args = (ShotRecord, N, method). Returns the JSON form
    (picklable)."""
    record, n, method = args
    cfg = load_config()
    table = sim.make_table(cfg["L"], cfg["W"], cfg["h_nose"], pockets=cfg["pocket_geometry"])
    R = (cfg["R_obj"] + cfg["R_cue"]) / 2
    return ov.forecast_paths(record, n, method, sim.Physics(), table, R, FPS).to_json()


def cache_matches(d: dict, t_strike: float) -> bool:
    """Is a forecast cache usable: same format version, same strike time, same physics values."""
    return (d.get("version") == CACHE_VERSION and abs(d.get("t_strike", np.inf) - t_strike) < 1e-6
            and d.get("physics") == asdict(sim.Physics()))


def load_forecasts(path: Path, rec, method: str, ns: list, workers: int, force: bool) -> dict:
    """{N: overlay.ForecastPaths} for the N values: from the cache file when it matches (cache_matches), the
    missing ones computed in `workers` processes and added to it."""
    cache = {}
    if path.exists() and not force:
        d = json.loads(path.read_text())
        if cache_matches(d, rec.t_strike):
            cache = {int(n): ov.ForecastPaths.from_json(f) for n, f in d["forecasts"].items()}
    todo = sorted((n for n in ns if n not in cache), reverse=True)      # the slow ones (large N) first
    if todo:
        t0 = time.time()
        with Pool(max(1, min(workers, len(todo)))) as pool:
            results = pool.map(forecast_job, [(rec, n, method) for n in todo], chunksize=1)
        cache.update({n: ov.ForecastPaths.from_json(r) for n, r in zip(todo, results)})
        print(f"  method {method}: {len(todo)} forecasts in {time.time() - t0:.0f} s")
        path.write_text(json.dumps({"version": CACHE_VERSION, "t_strike": rec.t_strike, "method": method,
                                    "physics": asdict(sim.Physics()),
                                    "forecasts": {str(n): f.to_json() for n, f in sorted(cache.items())}}))
    return cache


def active(forecasts: dict, tau: float, freeze: int | None):
    """The forecast to show at tau (s after the strike): the latest one already available (N / fps <= tau)."""
    ns = [freeze] if freeze else sorted(forecasts)
    ok = [n for n in ns if n / FPS <= tau + 1e-6]
    return forecasts[max(ok)] if ok else None


# ------------------------------------------------------------------------------------------------
# One output frame
# ------------------------------------------------------------------------------------------------

def caption(fc, tau: float, method: str, over: bool, updated: bool) -> tuple[list, list, list]:
    """Caption lines, colours and sizes: a big 'FORECAST after N frames' (+ 'UPDATED' just after it changed),
    then when that is and the method, the current time, and at the end the shot-over line."""
    if fc is None:
        return [f"t = {tau:+.2f} s after the strike", "forecast: waiting for the first frames"], [None, None], [1.4, 1.4]
    lines = [f"FORECAST after N = {fc.n_frames} frames" + ("  UPDATED" if updated else ""),
             f"= {fc.tau_made:.2f} s after the strike, method {pl.METHOD_NAMES[method]}",
             f"now: t = {tau:+.2f} s"]
    colours, sizes = [FORECAST_COLOUR, None, None], [2.1, 1.3, 1.3]
    if over:
        lines.append("shot over: REAL rest positions and errors")
        colours.append(None)
        sizes.append(1.5)
    return lines, colours, sizes


def render(img, scale, f, tau, fc, method, rec, cam, pose, cfg, G, f_strike, over,
           flash: bool = True, caption_and_legend: bool = True):
    """One output frame (drawn on a copy): the real path since the strike, the forecast available at tau, the
    truth once the shot is over, the caption and the legend. Nothing before the strike.
    caption_and_legend=False: the drawings only (the top-view panel, whose caption is on the camera panel)."""
    if tau < 0:
        return img
    R_obj, R_cue = cfg["R_obj"], cfg["R_cue"]
    out = ov.draw_tracks(img, rec.tracks, f, cam, pose, R_obj, R_cue, G=G, scale=scale, frame_from=f_strike)
    since = tau - fc.tau_made if fc is not None else np.inf
    updated = flash and 0 <= since < FLASH
    if fc is not None:
        out = ov.draw_forecast(out, fc, cam, pose, R_obj, R_cue, tau_now=max(tau, fc.tau_made), G=G, scale=scale,
                               pockets=cfg["pocket_geometry"], highlight=(1 - since / FLASH) if updated else 0.0)
        if over:
            out = ov.draw_truth(out, fc, rec.final, cam, pose, R_obj, R_cue, G=G, scale=scale,
                                real_pocketed=rec.pocketed)
    if not caption_and_legend:
        return out
    lines, colours, sizes = caption(fc, tau, method, over, updated)
    out = ov.draw_caption(out, lines, colours=colours, sizes=sizes)
    return ov.draw_legend(out, truth=over) if fc is not None else out


def topview_panel(background, f, tau, fc, method, rec, top_cam, top_pose, cfg, f_strike, over, flash: bool = True):
    """The top-view diagram of one frame: the tracked balls drawn as discs on the warped empty table, then the
    drawings of the camera panel (real path, forecast, truth), projected with the virtual top-view camera.
    rest=rec.final: the balls stay drawn at their rest positions after the shot's tracks end."""
    out = ov.draw_balls(background, rec.tracks, f, top_cam, top_pose, cfg["R_obj"], cfg["R_cue"], rest=rec.final)
    return render(out, 1.0, f, tau, fc, method, rec, top_cam, top_pose, cfg, None, f_strike, over, flash=flash,
                  caption_and_legend=False)


def table_crop(cam, pose, shape, aspect: float, margin: float = 0.15, top: float = 0.22) -> tuple:
    """Pixel box (x0, y0, x1, y1) of the raw frame around the table: the rectangle [-margin, L + margin] x
    [-margin, W + margin] on the cloth projected, `top` of its height added above for the caption, widened to the
    output aspect ratio and kept inside the frame."""
    L, W = pose.length, pose.width
    s = np.linspace(0, 1, 30)[:, None]
    a, b, A, B = -margin, -margin, L + margin, W + margin
    edge = np.vstack([np.hstack([a + s * (A - a), np.full_like(s, b)]), np.hstack([np.full_like(s, A), b + s * (B - b)]),
                      np.hstack([A - s * (A - a), np.full_like(s, B)]), np.hstack([np.full_like(s, a), B - s * (B - b)])])
    uv = g.table_to_pixel(edge, cam, pose, 0.0)
    x0, y0 = uv.min(axis=0)
    x1, y1 = uv.max(axis=0)
    y0 -= top * (y1 - y0)
    w, h = x1 - x0, y1 - y0
    if w / h < aspect:
        w = h * aspect
    else:
        h = w / aspect
    H, Wd = shape[:2]
    w, h = min(w, Wd), min(h, H)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    x0 = int(np.clip(round(cx - w / 2), 0, Wd - w))
    y0 = int(np.clip(round(cy - h / 2), 0, H - h))
    return x0, y0, int(x0 + w), int(y0 + h)


def crop_camera(cam, x0: float, y0: float):
    """The camera of a crop starting at (x0, y0): the same lens with the principal point moved by (-x0, -y0).
    The distortion model works on (u - cx) / fx, so it is unchanged; projecting with this camera gives crop
    pixels directly."""
    K = cam.K.copy()
    K[0, 2] -= x0
    K[1, 2] -= y0
    return g.CameraModel(K=K, dist=cam.dist, image_size=cam.image_size)


def crop_G(G, x0: float, y0: float):
    """The registration G in crop coordinates: T G T^-1 with T = translation by (-x0, -y0) (undistorted pixels of
    the full frame -> of the crop, on both sides)."""
    if G is None:
        return None
    T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]])
    return T @ G @ np.linalg.inv(T)


def open_writer(path: Path, fps: float, size) -> cv2.VideoWriter:
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not w.isOpened():
        raise SystemExit(f"cannot open a video writer for {path}")
    return w


# ------------------------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir", type=Path, help="pipeline run folder outputs/<session>/<recording>/")
    ap.add_argument("--shot", type=int, required=True, help="shot number in shots.csv (must be scored)")
    ap.add_argument("--method", default="state", choices=["state", "strike", "both"],
                    help="state = method B, strike = method A, both = one video each")
    ap.add_argument("--freeze-at", type=int, default=None, metavar="N",
                    help="show only the forecast made after N frames, from frame N on")
    ap.add_argument("--video", type=Path, default=None, help="the raw video (default: from data/sessions.csv)")
    ap.add_argument("--pose", type=Path, default=None,
                    help="table pose (default: data/calib/<session>_<recording>_pose.json)")
    ap.add_argument("--camera", type=Path, default=pl.DEFAULT_CAMERA, help="camera model of the video mode")
    ap.add_argument("--stills", default="8,32,96,192", help="N values of the still images ('' = none)")
    ap.add_argument("--before", type=float, default=1.0, help="s of video before the strike")
    ap.add_argument("--after", type=float, default=1.0, help="s of video after the last ball stops")
    ap.add_argument("--height", type=int, default=1080, help="output height (px), 16:9")
    ap.add_argument("--fps-out", type=float, default=60.0, help="60 = every frame, 30 = every other frame")
    ap.add_argument("--workers", type=int, default=2, help="processes for the forecasts")
    ap.add_argument("--side-by-side", action="store_true",
                    help="camera view | top-view diagram (the tracked balls on the warped empty table)")
    ap.add_argument("--ppm", type=float, default=600.0, help="top-view diagram: pixels per metre")
    ap.add_argument("--dest", type=Path, default=None, help="output folder (default <run folder>/overlay)")
    ap.add_argument("--force", action="store_true", help="recompute the cached forecasts")
    a = ap.parse_args(argv)

    out_dir = a.out_dir.resolve()
    video = (a.video or default_video(out_dir)).resolve()
    pose_path = a.pose or ROOT / "data" / "calib" / f"{out_dir.parent.name}_{out_dir.name}_pose.json"
    for p, what in ((video, "video"), (pose_path, "pose"), (a.camera, "camera model")):
        if not Path(p).exists():
            raise SystemExit(f"{what} not found: {p}")
    dest = a.dest.resolve() if a.dest else out_dir / "overlay"
    cfg = load_config()
    cam, pose = g.CameraModel.load(str(a.camera)), g.TablePose.load(str(pose_path))

    shots = run_shots(out_dir)
    if not 0 <= a.shot < len(shots):
        raise SystemExit(f"no shot {a.shot}: shots.csv has {len(shots)} shots")
    seg, rec = shots[a.shot]
    if not pl.scored(rec):
        raise SystemExit(f"shot {a.shot} is not scored (incomplete or too short)")
    dest.mkdir(parents=True, exist_ok=True)
    f_strike = int(rec.tracks.loc[(rec.tracks.t - rec.t_strike).abs().idxmin(), "frame"])
    methods = ["state", "strike"] if a.method == "both" else [a.method]
    stills = [int(s) for s in a.stills.split(",") if s.strip()]
    finals = sorted(set(stills) | ({a.freeze_at} if a.freeze_at else set()))
    ns = sorted(set(pl.FORECAST_FRAMES) | set(finals))
    print(f"shot {a.shot}: strike t = {rec.t_strike:.3f} s (frame {f_strike}), at rest t = {rec.t_rest:.3f} s; "
          f"video {video}")

    forecasts = {m: load_forecasts(dest / f"shot{a.shot}_{m}_forecasts.json", rec, m, ns, a.workers, a.force)
                 for m in methods}
    for m in methods:
        # balls left on the table only (overlay module docstring); above 1 mm would be a real inconsistency
        worst = max(f.resim_check_m for f in forecasts[m].values())
        gone = sorted({(n, b) for n, f in forecasts[m].items() for b in f.absent})
        print(f"  {m}: re-simulated rest positions vs the forecast's own: max {worst:.1e} m"
              + ("  <-- INCONSISTENT" if worst > 1e-3 else ""))
        if gone:
            print(f"  {m}: not drawn (track ended before N, not in a pocket): "
                  + ", ".join(f"N={n} ball {b}" for n, b in gone))

    first = max(0, f_strike - int(round(a.before * FPS)))
    last = f_strike + int(round((rec.t_rest - rec.t_strike + a.after) * FPS))
    step = max(1, int(round(FPS / a.fps_out)))
    tau_rest = rec.t_rest - rec.t_strike
    size = (int(round(a.height * 16 / 9)), a.height)

    # camera-motion registration G of every frame (cached)
    g_path = dest / f"shot{a.shot}_G.npz"
    G_cache = {}
    if g_path.exists():
        z = np.load(g_path)
        G_cache = {int(f): (None if np.isnan(G).any() else G) for f, G in zip(z["frames"], z["G"])}
    ref = None
    register = None

    top = None                              # (background, virtual camera, its pose) of the top-view diagram
    suffix = f"_N{a.freeze_at}" if a.freeze_at else ""
    video_size = size
    if a.side_by_side:
        ref = pose_reference(pose_path, video)
        top_cam, top_pose, _ = ov.topview_camera(pose.length, pose.width, a.ppm)
        top = (ov.topview_background(ref, cam, pose, a.ppm), top_cam, top_pose)
        suffix += "_sbs"
        video_size = (2 * size[0] + 8, size[1])
    writers = {m: open_writer(dest / f"shot{a.shot}_{m}{suffix}.mp4", FPS / step, video_size) for m in methods}

    def compose(pic, f, tau, fc, m, over, flash=True):
        """The camera picture, with the top-view diagram next to it with --side-by-side."""
        if top is None:
            return pic
        return ov.side_by_side(pic, topview_panel(top[0], f, tau, fc, m, rec, top[1], top[2], cfg, f_strike, over,
                                                  flash))

    # projection check: the tracked detections of the shot, and the detector's (u, v) they came from
    xy_det = pl.read_table_xy(out_dir, pl._span(int(seg.start), int(seg.stop)))
    det_by_frame = {f: d for f, d in xy_det[xy_det.frame.between(first, last)].groupby("frame")}
    trk_by_frame = {f: d for f, d in rec.tracks[rec.tracks.detected].groupby("frame")}
    checks = []

    t0 = time.time()
    box, shown, last_img, n_read = None, set(), None, 0
    for f, t, img in pl.frames_by_time(video, first, last + 1, *pl.run_frame_times(out_dir)):
        n_read += 1
        tau = t - rec.t_strike
        if f in G_cache:
            G = G_cache[f]
        else:
            if register is None:
                ref = ref if ref is not None else pose_reference(pose_path, video)
                register = registrar(ref, cam, pose)
            G, _ = register(img)
            G_cache[f] = G
        if f in trk_by_frame and f in det_by_frame:
            dets = det_by_frame[f]
            for _, r in trk_by_frame[f].iterrows():
                cls = str(r.cls)
                z = ov.ball_height(cls, cfg["R_obj"], cfg["R_cue"])
                cand = dets[np.hypot(dets.x - r.x_det, dets.y - r.y_det) < 1e-6]
                if not len(cand):
                    continue
                uv = cand[["u", "v"]].to_numpy(float)[0]
                xy = np.array([[r.x_det, r.y_det]])
                checks.append(dict(frame=f, track=r.track, cls=cls,
                                   static_px=float(np.linalg.norm(ov.project(xy, cam, pose, z) - uv)),
                                   registered_px=float(np.linalg.norm(ov.project(xy, cam, pose, z, G) - uv))))
        box = box or table_crop(cam, pose, img.shape, size[0] / size[1])
        x0, y0, x1, y1 = box
        scale = size[0] / (x1 - x0)
        small = cv2.resize(img[y0:y1, x0:x1], size, interpolation=cv2.INTER_AREA)
        cam_c, G_c = crop_camera(cam, x0, y0), crop_G(G, x0, y0)
        over = tau >= tau_rest
        for m in methods:
            if (f - first) % step == 0:
                fc = active(forecasts[m], tau, a.freeze_at)
                pic = render(small, scale, f, tau, fc, m, rec, cam_c, pose, cfg, G_c, f_strike, over)
                writers[m].write(compose(pic, f, tau, fc, m, over))
            for n in stills:
                if (m, n) not in shown and tau >= n / FPS - 1e-6:
                    shown.add((m, n))
                    fc = forecasts[m][n]
                    pic = render(small, scale, f, tau, fc, m, rec, cam_c, pose, cfg, G_c, f_strike, False,
                                 flash=False)
                    cv2.imwrite(str(dest / f"shot{a.shot}_{m}_N{n}.jpg"),
                                compose(pic, f, tau, fc, m, False, flash=False), [cv2.IMWRITE_JPEG_QUALITY, 92])
        last_img = (f, tau, small, scale, cam_c, G_c)
        if n_read % 120 == 0:
            print(f"  frame {f} ({f - first + 1}/{last - first + 1}), {time.time() - t0:.0f} s", flush=True)
    for w in writers.values():
        w.release()
    if last_img is None:
        raise SystemExit(f"no frame read from {video}")
    seconds = time.time() - t0

    # final stills: the last frame, the forecast after n frames against the truth
    f, tau, small, scale, cam_c, G_c = last_img
    for m in methods:
        for n in finals:
            fc = forecasts[m][n]
            pic = render(small, scale, f, tau, fc, m, rec, cam_c, pose, cfg, G_c, f_strike, True, flash=False)
            cv2.imwrite(str(dest / f"shot{a.shot}_{m}_final_N{n}.jpg"),
                        compose(pic, f, tau, fc, m, True, flash=False), [cv2.IMWRITE_JPEG_QUALITY, 92])

    frames = sorted(G_cache)
    np.savez(g_path, frames=np.array(frames),
             G=np.array([np.full((3, 3), np.nan) if G_cache[k] is None else G_cache[k] for k in frames]))
    chk = pd.DataFrame(checks, columns=["frame", "track", "cls", "static_px", "registered_px"])
    chk.to_csv(dest / f"shot{a.shot}_projection_check.csv", index=False)
    if len(chk):
        print(f"projection check, raw 4K pixels, mean / max over {len(chk)} tracked detections: static pose "
              f"{chk.static_px.mean():.2f} / {chk.static_px.max():.2f}, with G "
              f"{chk.registered_px.mean():.2f} / {chk.registered_px.max():.2f}")

    # the errors drawn on the final stills, per ball that moved (as in forecast_vs_frames.csv)
    print("final-position errors (cm) of the balls that moved:")
    for m in methods:
        for n in finals:
            fc = forecasts[m][n]
            parts = []
            for b in sorted(fc.errors, key=lambda b: (len(b), b)):
                if int(b) in rec.final and pl.moved(rec, int(b)):
                    parts.append(f"{b} ({fc.cls.get(b, '?')}) {100 * fc.errors[b]:.1f}")
            print(f"  {m:6s} N = {n:3d}: " + ", ".join(parts))
    print(f"{n_read} frames in {seconds:.0f} s ({seconds / max(1, n_read):.2f} s per frame) -> {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
