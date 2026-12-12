# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 3 · Simulation and forecast: where will the balls stop?
#
# From the shot record of notebook 2 (the balls at rest before the strike, and the tracked trajectories), we
# forecast every ball's final position after seeing only the first N frames after the strike, and compare with
# where they really stopped:
#
# 1. the physics engine (pooltool) set up with our table, and where its friction values come from;
# 2. **method A**, from the strike: estimate the cue stroke from the first frames, simulate the whole shot;
# 3. **method B**, from the tracked state: simulate from the positions and velocities tracked at frame N;
# 4. the evaluation on all scored shots of the validation video and of the held-out match: error against the
#    number of frames seen, and error after each event;
# 5. a forecast drawn on frames of the video.
#
# **Course methods.** Least-squares line fits and derivative-free optimisation (Nelder–Mead) of a model
# against measurements; the Kalman state of notebook 2 as the initial condition of a simulation; evaluation on
# a held-out set split by session (lecture on evaluation, weeks 5-6).
#
# **Data.** The shipped detections of the validation video (`data/demo/validation_run/`) for the example shot,
# and the result tables of the two full runs (`data/demo/results/`), made by `scripts/run_pipeline.py` with the
# command written in `data/demo/README.txt`.

# %%
# %matplotlib inline
# %config InlineBackend.figure_formats = ["jpeg"]
from dataclasses import asdict

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pool import geometry as g
from pool import overlay as ov
from pool import pipeline as pl
from pool import simulation as sim
from pool import tracking as tk
from pool.display import show, show_source
from pool.io import ROOT, load_config

pd.set_option("display.precision", 3)
pd.set_option("display.width", 160)
plt.rcParams["figure.dpi"] = 80

# %% [markdown]
# ## Inputs

# %%
DEMO = ROOT / "data" / "demo"
DETECTIONS = DEMO / "validation_run" / "shot_f78-18529_table_xy.csv.gz"
WINDOW, T_STRIKE = (1800, 2600), 35.60          # the shot of notebook 2 (shot 0 of the validation video)
RESULTS = {"validation": DEMO / "results" / "validation", "match": DEMO / "results" / "match"}
FIGURES = ROOT / "outputs" / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)
FPS = 60.0

cfg = load_config()
L, W, h_nose, R_obj, R_cue = cfg["L"], cfg["W"], cfg["h_nose"], cfg["R_obj"], cfg["R_cue"]
pockets = cfg["pocket_geometry"]

# the shot record, exactly as in notebook 2 (tracker with the clutter guards, repair, ball tracks, events)
dets = pd.read_csv(DETECTIONS)
window = dets[dets.frame.between(*WINDOW)].reset_index(drop=True)
tracks, _ = tk.track_detections(window, pl.tracker_params(cfg))
tracks, _ = tk.stitch_tracks(tracks, L, W, R_obj, pockets=pockets)
balls = tracks[tracks.track.isin(pl.ball_track_ids(tracks, window))]
events = tk.find_events(balls, L, W, R_obj, pockets=pockets)
records = tk.split_shots(balls, events, strict=True, strict_params=pl.shot_params())
rec = min(records, key=lambda r: abs(r.t_strike - T_STRIKE))
cls_of = {str(k): v for k, v in balls.groupby("track").cls.first().items()}
print(f"shot at {rec.t_strike:.2f} s: struck ball {cls_of[str(rec.struck)]}, first hit after {rec.first_hit:.2f} s, "
      f"at rest after {rec.t_rest - rec.t_strike:.2f} s")

# %% [markdown]
# ## 1 · The physics engine
# pooltool simulates the balls as rigid spheres with events: a struck ball first **slides** on the cloth
# (friction $\mu_s$) until its spin matches its speed ($v = \omega R$), then **rolls** and slows down at the
# constant rate $\mu_r g$; ball–ball collisions use a restitution $e_b$, cushion bounces a restitution $e_c$
# and a friction $f_c$. The values (`simulation.Physics`) come from tracked shots of an earlier session
# (2026-11-10): the deceleration of rolling balls gives $\mu_r$ (checked below on the validation video), and
# $e_c, f_c$ come from a grid search of pooltool's cushion model against tracked bounces; $\mu_s$ and $e_b$ are
# pooltool's values. The table is ours: 2.15 × 1.02 m, 35 mm cushion noses, the simulator's standard pockets
# placed on our playing area; one radius and one mass for all balls (the radius is the mean of the cue ball's
# and the object balls').

# %%
physics = sim.Physics()
table = sim.make_table(L, W, h_nose, pockets=pockets)
R = (R_obj + R_cue) / 2
print("physics:", {k: round(v, 4) for k, v in asdict(physics).items()})
print(f"one rolling ball stops after v^2 / (2 u_r g): 1 m/s -> {1 / (2 * physics.u_r * 9.81):.1f} m")

# %% [markdown]
# ### Where the rolling friction comes from
# A ball that rolls without slipping slows down at a constant rate, $\dot v = -\mu_r g$, so its speed is a
# straight line in time and $\mu_r = a / g$ with $a$ the slope. `free_rolls` cuts every ball track into the
# stretches between its events (from 0.3 s after an event, when the ball has stopped sliding, to the next event
# or to the moment it stops) and fits a least-squares line to the Kalman speed of each stretch. A second
# estimate uses the stopping distance $d$ of the stretches that end at rest: $v_0^2 = 2 \mu_r g d$. Here on every
# segment of the shipped validation run (about 30 s: tracking 107 000 detections).

# %%
show_source(sim.free_rolls)

# %%
rolls = []
for path in sorted((DEMO / "validation_run").glob("shot_f*_table_xy.csv.gz")):
    seg = pd.read_csv(path)
    if len(seg) < 100:                                   # a segment with almost nothing on the table
        continue
    tr, _ = tk.track_detections(seg, pl.tracker_params(cfg))
    tr, _ = tk.stitch_tracks(tr, L, W, R_obj, pockets=pockets)
    tr = tr[tr.track.isin(pl.ball_track_ids(tr, seg))]
    rolls.append(sim.free_rolls(tr, tk.find_events(tr, L, W, R_obj, pockets=pockets)))
rolls = pd.concat(rolls, ignore_index=True)
stopped = rolls[rolls.stops]
print(f"{len(rolls)} free rolls: u_r = a / g, median {rolls.u_r_decel.median():.4f} "
      f"(quartiles {rolls.u_r_decel.quantile(0.25):.4f}-{rolls.u_r_decel.quantile(0.75):.4f}); "
      f"from the stopping distance ({len(stopped)} rolls to rest): median {stopped.u_r_distance.median():.4f}; "
      f"value used: {physics.u_r}")
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.hist(rolls.u_r_decel.clip(-0.01, 0.03), bins=np.arange(-0.01, 0.0301, 0.001), color="0.6",
        label="deceleration a / g, every free roll")
ax.hist(stopped.u_r_distance, bins=np.arange(-0.01, 0.0301, 0.001), histtype="step", lw=2, color="tab:blue",
        label="stopping distance, rolls to rest")
ax.axvline(physics.u_r, color="k", ls="--", label=f"u_r used = {physics.u_r}")
ax.set_xlabel("rolling friction u_r"); ax.set_ylabel("rolls"); ax.legend(fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# Reading: on the validation video, a session filmed after the value was set, both estimates have a median of
# 0.0095-0.0096, the value the simulation uses: a ball rolling at 1 m/s stops after 5.3 m. The cushion values were
# found the same way, by a grid search over $(e_c, f_c)$ of the RMS difference between pooltool's bounce and the
# tracked velocities just after and 0.3 s after each bounce (`measured_bounces`, `cushion_grid`).

# %% [markdown]
# ## 2 · Method A: estimate the stroke, simulate the shot
# Before its first collision the cue ball moves straight: a least-squares line fit $x(\tau), y(\tau)$ to its
# first N tracked positions gives its speed and direction. Once a collision is in the data, the spin starts to
# matter (it decides where the cue ball goes after the hit): **Nelder–Mead** (derivative-free, because a small
# change of direction can make the cue ball miss a ball, so the cost is not smooth) then adjusts speed,
# direction, top/back spin and side spin so that the simulated trajectories match the tracked ones, over a
# horizon that grows in 4 steps. The estimated shot is simulated to the end.

# %%
show_source(sim.estimate_shot)

# %% [markdown]
# ## 3 · Method B: simulate from the tracked state
# After the first collision, the Kalman filter of notebook 2 already knows every ball's position and velocity.
# Method B simulates from that state (each moving ball assumed rolling), without estimating the stroke. Before
# the first collision it uses method A's estimate. Both methods make the same forecast as the pipeline
# (`simulation.forecast_paths` calls the pipeline's functions with the same arguments).

# %%
N_SHOWN = (8, 32, 96)
forecasts = {(m, n): sim.forecast_paths(rec, n, m, physics, table, R, FPS) for m in ("strike", "state") for n in N_SHOWN}
shipped = pd.read_csv(RESULTS["validation"] / "forecast_vs_frames.csv").query("shot == 0 and moved")
rows = []
for (m, n), fp in forecasts.items():
    for tid, err in fp.errors.items():
        if not pl.moved(rec, int(tid)):
            continue
        ref = shipped[(shipped.method == m) & (shipped.n_frames == n) & (shipped.cls == cls_of[tid])].error_m
        rows.append(dict(method=pl.METHOD_NAMES[m], N=n, seconds_seen=n / FPS, ball=cls_of[tid],
                         error_cm=100 * err, pipeline_cm=100 * ref.iloc[0] if len(ref) else np.nan))
errors = pd.DataFrame(rows)
errors

# %% [markdown]
# Reading: the errors equal those of the pipeline's run (last column). At N = 8 (0.13 s, before the first
# collision) both methods already put the two balls within 4-8 cm of where they stop: this shot is simple
# (one collision, one cushion). At N = 32 the error is higher, which shows how sensitive the outcome is to the
# estimate; at N = 96, after the collision, method B is within 1.5 cm.

# %%
PLOT = {"cue": "0.5", "red": "tab:red", "yellow": "gold", "black": "k"}
fig, axes = plt.subplots(2, len(N_SHOWN), figsize=(15, 6.4), sharex=True, sharey=True)
for i, m in enumerate(("strike", "state")):
    for j, n in enumerate(N_SHOWN):
        ax, fp = axes[i, j], forecasts[(m, n)]
        ax.add_patch(plt.Rectangle((0, 0), L, W, fc="#2b5aa0", alpha=0.2))
        for p in pockets:
            ax.add_patch(plt.Circle(p.centre, 0.05, fc="k", alpha=0.6))
        for tid, d in rec.tracks.groupby("track"):
            c = PLOT[cls_of[str(tid)]]
            ax.plot(d.x, d.y, "-", color=c, lw=2, alpha=0.6)
            seen = d[d.t <= rec.t_strike + n / FPS]
            ax.plot(seen.x, seen.y, "-", color="tab:green", lw=3)
            if rec.final[tid] is not None:
                ax.add_patch(plt.Circle(rec.final[tid], R_obj, fc=c, ec="k"))
        for tid, path in fp.paths.items():
            c = PLOT[cls_of[tid]]
            ax.plot(path[:, 0], path[:, 1], "--", color=c, lw=1.2)
            ax.add_patch(plt.Circle(fp.final[tid], R_obj, fc="none", ec=c, lw=2, ls="--"))
        moved_err = [100 * e for t, e in fp.errors.items() if pl.moved(rec, int(t))]
        ax.set_title(f"{pl.METHOD_NAMES[m]}, N = {n} ({n / FPS:.2f} s): {np.mean(moved_err):.1f} cm", fontsize=10)
        ax.set_xlim(-0.05, L + 0.05); ax.set_ylim(-0.05, W + 0.05); ax.set_aspect("equal")
fig.suptitle("solid: real path and rest position (green: the part seen); dashed: forecast path and rest position")
plt.tight_layout()
fig.savefig(FIGURES / "shot0_forecast.png", dpi=120)
plt.show()

# %% [markdown]
# ## 4 · Evaluation on every scored shot
# The pipeline made these forecasts for every scored shot of two videos, at N = 2 … 192 frames (0.03-3.2 s):
#
# - the **validation video** (20 scored shots, simple shots with few balls);
# - the **match** (40 scored shots, a full game with up to 16 balls), filmed on another day: the held-out test.
#
# The score of one shot is the mean final-position error of the balls that moved; the figure gives the median
# over shots. The baseline "nothing moves" is the mean distance the moving balls travelled (the error of a
# forecast that leaves every ball where it was), over all the balls of all the shots: 66.0 cm on the validation
# video and 61.0 cm on the match. The report takes the median over shots instead, as for the two methods, which
# gives 61.2 and 58.6 cm.

# %%
summary = {k: pd.read_csv(p / "forecast_vs_frames_summary.csv").set_index("frames seen") for k, p in RESULTS.items()}
shots = {k: pd.read_csv(p / "shots.csv") for k, p in RESULTS.items()}
for k in RESULTS:
    s = shots[k]
    print(f"{k}: {len(s)} strikes, {int(s.scored.sum())} scored, {int(s.pocketed.sum())} balls pocketed")
table_n = pd.concat({k: s.loc[[8, 32, 96, 192], ["A: from the strike", "B: from the tracked state",
                                                  "baseline nothing moves"]] for k, s in summary.items()}, axis=1)
table_n.round(1)

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), sharey=True)
for ax, (k, s) in zip(axes, summary.items()):
    n = s.index.to_numpy()
    ax.plot(n, s["A: from the strike"], "o-", label="A: from the strike")
    ax.plot(n, s["B: from the tracked state"], "s-", label="B: from the tracked state")
    ax.axhline(s["baseline nothing moves"].iloc[0], color="k", ls=":", label="baseline: nothing moves")
    ax.set_xscale("log"); ax.set_xticks(n); ax.set_xticklabels(n)
    ax.set_xlabel("frames seen after the strike (60 fps)")
    ax.set_title(f"{k}: {int(s.shots.iloc[0])} scored shots"); ax.grid(alpha=0.3)
axes[0].set_ylabel("final-position error, median over shots (cm)"); axes[0].legend()
fig.suptitle("Forecast error against the number of frames seen: validation video (simple shots) | match (held out)")
plt.tight_layout()
fig.savefig(FIGURES / "forecast_vs_frames.png", dpi=120)
plt.show()

# %% [markdown]
# Reading: both methods beat the baseline from the first frames, and the error falls as more of the shot is
# seen. On the simple shots of the validation video, method A reaches 22 cm after 32 frames (0.5 s); on the
# match it is 37 cm at 0.5 s and still 23 cm at 3.2 s. Method B profits from every collision it has seen and
# ends within 3-5 cm on both videos at N = 192. The bump at N = 12 on the match is not explained.

# %% [markdown]
# ### Error after each event
# A pool shot is chaotic: a direction error of 0.1° moves the final positions by tens of centimetres once a
# ball has had a collision and two or three cushions. A fairer measure of the forecast is its error **shortly
# after each event** of a ball (0.1-0.2 s after its k-th collision or cushion), compared at equal time.

# %%
ev_sum = {k: pd.read_csv(p / "forecast_vs_events_summary.csv") for k, p in RESULTS.items()}
fig, ax = plt.subplots(figsize=(8, 4.2))
for k, style in (("validation", "o--"), ("match", "s-")):
    for m, colour in (("strike", "tab:blue"), ("state", "tab:orange")):
        d = ev_sum[k].query("n_frames == 8 and method == @m and k != '0'")
        ax.plot(d.k, d.median_cm, style, color=colour, label=f"{k}, {pl.METHOD_NAMES[m]}")
ax.set_xlabel("k-th event of the ball (collision or cushion)"); ax.set_ylabel("error 0.1-0.2 s after it (cm)")
ax.set_title("Forecast made after 8 frames (0.13 s): error after each event, median over balls"); ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
fig.savefig(FIGURES / "forecast_vs_events.png", dpi=120)
plt.show()
pd.concat({k: e.query("n_frames == 8 and k != '0'").pivot(index="k", columns="method", values=["median_cm", "n"])
           for k, e in ev_sum.items()}, axis=1).round(1)

# %% [markdown]
# Reading: from 8 frames, the first event of each ball is forecast within about 6 cm on both videos; on the
# match the error then grows with every event (method A: 6 → 18 → 32 → 44 cm). This is the chaos of the game,
# not a failure of one step: the forecast is good until the shot branches, and needs to see each collision to
# stay good. On the validation video few balls have 3 or more events (n column), and after 8 frames most shots
# have not reached their first collision yet, so A and B coincide there.

# %% [markdown]
# ## 5 · The forecast drawn on the video
# To draw a forecast on the video, every table point is projected into the raw frame at the height $z$ of the
# ball centre: raw pixel $=$ distort$(H_z\,(x, y, 1)^\top)$ with $H_z = K\,[r_1\;\, r_2\;\, z\,r_3 + t]$ (notebook 1).
# `scripts/overlay_forecast.py` does this on every frame of a shot, with the camera-motion homography $G$ of each
# frame in front of $H_z$; here the static pose ($G$ = identity) on two frames of the demo pack. The forecast is
# dashed (the path still to come, a ring at the predicted rest position), reality is solid (the path followed
# since the strike; on the last frame the true rest positions and the error per ball). Shot 0, method B,
# forecast made after N = 32 frames (0.53 s).

# %%
show_source(ov.project)

# %%
cam = g.CameraModel.load(str(pl.DEFAULT_CAMERA))
pose = g.TablePose.load(str(ROOT / "data" / "calib" / "2026-12-02_redyellow_tripod_shot_002_pose.json"))
fc = ov.forecast_paths(rec, 32, "state", physics, table, R, FPS)
f_strike = int(rec.tracks.loc[(rec.tracks.t - rec.t_strike).abs().idxmin(), "frame"])
time_of = window.groupby("frame").t.first()          # video timestamp of each frame (the phone drops frames)
for frame, over in ((2184, False), (2330, True)):
    img = cv2.imread(str(DEMO / "frames" / f"validation_shot_002_f{frame}.jpg"))
    tau = time_of[frame] - rec.t_strike
    out = ov.draw_tracks(img, rec.tracks, frame, cam, pose, R_obj, R_cue, frame_from=f_strike)
    out = ov.draw_forecast(out, fc, cam, pose, R_obj, R_cue, tau_now=tau, pockets=pockets)
    if over:
        out = ov.draw_truth(out, fc, rec.final, cam, pose, R_obj, R_cue, real_pocketed=rec.pocketed)
    out = ov.draw_caption(out, [f"FORECAST after N = 32 frames ({fc.tau_made:.2f} s), {pl.METHOD_NAMES['state']}",
                                f"frame {frame}: t = {tau:+.2f} s after the strike"])
    show(ov.draw_legend(out, truth=over), f"frame {frame}")
print("errors of the balls that moved (cm):",
      {cls_of[b]: round(100 * e, 1) for b, e in fc.errors.items() if pl.moved(rec, int(b))})

# %% [markdown]
# Reading: this is the forecast of section 3 (method B, N = 32) seen through the camera. One second after the
# strike the dashed paths still run ahead of the balls; on the last frame the forecast rings are 16 cm (cue ball)
# and 11 cm (yellow) from where the balls stopped, the errors of the table above. The solid rings sit on the
# balls in the picture because every point is projected at the height of the ball centre, not on the cloth.

# %% [markdown]
# ## Conclusions
# - The full chain works on a real phone video: from 0.13 s after the strike the forecast beats the "nothing
#   moves" baseline, and once the balls' collisions are seen (method B, 3.2 s) it is within 3-5 cm of where
#   they stop.
# - Early forecasts are limited by chaos: errors after the first event are a few centimetres, but each further
#   collision or cushion multiplies them. At 0.5 s, simple shots are forecast markedly better than match
#   shots (method A: 22 against 37 cm).
#
# **Limits.** The physics is a rigid-ball model with one radius and one mass for all balls; the pockets are
# the simulator's standard pockets on our playing area; the table is not perfectly level and the cloth is
# worn, neither of which is modelled.
