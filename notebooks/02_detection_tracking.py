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
# # 2 · Detection and tracking: from video frames to the shot record
#
# The forecast starts from **where every ball is, frame by frame**, and from the **events** of the shot
# (the strike, collisions, cushion bounces, stops). This notebook goes through both steps on one shot of the
# validation video:
#
# 1. the colour detector on three frames of the shot (before the strike, during it, at rest): cloth removal,
#    nearest-shade classification, circle fit, and the expected ball radius from the table pose;
# 2. the optional CNN check (only if torch is installed);
# 3. image → table at the height of the ball centres;
# 4. the Kalman tracker (constant velocity, gate, jumps) on the shipped detections of the same shot;
# 5. track repair, ball tracks and events;
# 6. the shot record that the forecast of notebook 3 starts from.
#
# **Course methods.** Colour spaces (Lab), k-means and nearest-neighbour classification, connected components
# and morphology, Hough voting for circles and least-squares circle fits (weeks 2-3); projective geometry with a
# calibrated camera (week 4); the Kalman filter, data association with a Mahalanobis gate (week 6).
#
# **Data.** `data/demo/frames/validation_shot_002_f*.jpg`: three JPEG copies of 4K frames of the validation
# video (everything outside the table blacked out), and `data/demo/validation_run/`: the detections of the
# whole video (as written by the pipeline's detect stage), from which we take a 13 s window around the shot.

# %%
# %matplotlib inline
# %config InlineBackend.figure_formats = ["jpeg"]
import importlib.util
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pool import detection as det
from pool import geometry as g
from pool import pipeline as pl
from pool import tracking as tk
from pool.display import crop, show, show_source
from pool.io import ROOT, load_config

pd.set_option("display.precision", 3)
pd.set_option("display.width", 160)
plt.rcParams["figure.dpi"] = 80

# %% [markdown]
# ## Inputs

# %%
DEMO = ROOT / "data" / "demo"
FRAMES = {2084: "before the strike", 2184: "during the shot", 2330: "all balls at rest"}   # frame -> moment
CAMERA = ROOT / "data/calib/2026-11-06_redyellow_handheld_camera.json"
POSE = ROOT / "data/calib/2026-12-02_redyellow_tripod_shot_002_pose.json"     # table pose of this video
SAMPLES = ROOT / "data/samples"                                               # colour samples of the detector
DETECTIONS = DEMO / "validation_run" / "shot_f78-18529_table_xy.csv.gz"       # detections, first part of the video
WINDOW = (1800, 2600)                                                         # frames tracked in section 4
T_STRIKE = 35.60                                                              # s: the shot followed here

cfg = load_config()
L, W, R_obj, R_cue = cfg["L"], cfg["W"], cfg["R_obj"], cfg["R_cue"]
cam, pose = g.CameraModel.load(str(CAMERA)), g.TablePose.load(str(POSE))
frames = {f: cv2.imread(str(DEMO / "frames" / f"validation_shot_002_f{f}.jpg")) for f in FRAMES}
dets_all = pd.read_csv(DETECTIONS)
print(f"table {L} x {W} m; frames {next(iter(frames.values())).shape[1::-1]}; "
      f"{len(dets_all):,} detections in {dets_all.frame.nunique():,} frames")
show(np.hstack([frames[f] for f in FRAMES]), " | ".join(f"frame {f}: {m}" for f, m in FRAMES.items()))

# %% [markdown]
# ## 1 · Colour detector
# **Colour model.** For each class (cloth, red, yellow, black, white) a few reference shades are learnt by
# k-means on the Lab pixels of sample images. Lab is used because Euclidean distance there follows perceived
# colour; lightness is down-weighted so that shading and highlights count less than hue. Every pixel gets the
# class of its nearest reference shade. The cloth shades are refitted on each frame (k-means on its own blue
# pixels), so a change of light does not break the cloth removal.
#
# **Balls.** Per class, connected components of the non-cloth pixels; around each component, circle
# candidates by Hough voting on its boundary and Canny edges, for radii 0.8-1.22 × the **expected radius**;
# candidates are kept greedily without overlap, then the centre is refined by a robust least-squares circle
# fit on the class boundary. Touching balls share a component but not a circle, which is how they are split.

# %%
show_source(det.classify_lab)

# %%
model = det.train_colours(SAMPLES)
results = {}
for f, img in frames.items():
    t0 = time.time()
    dets, rows, debug = det.detect(img, cam, pose, model, R_obj, R_cue, frame=f)
    results[f] = (dets, pd.DataFrame(rows), debug)
    print(f"frame {f} ({FRAMES[f]}): {len(dets)} balls in {time.time() - t0:.1f} s:",
          ", ".join(sorted(d.cls for d in dets)))

# %%
COLOURS_BGR = {"cue": (255, 255, 255), "red": (0, 0, 255), "yellow": (0, 230, 255), "black": (60, 60, 60)}
f0 = next(iter(FRAMES))
dets, rows, debug = results[f0]
x0, y0, x1, y1 = debug["box"]
palette = np.array([[40, 60, 150], [220, 40, 40], [240, 210, 40], [20, 20, 20], [245, 245, 245]], np.uint8)  # RGB
labels = palette[debug["labels"]]
labels[~debug["valid"]] = 0
drawn = frames[f0].copy()
for d in dets:
    cv2.circle(drawn, (round(d.u), round(d.v)), round(d.r_px), COLOURS_BGR[d.cls], 3)
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
axes[0].imshow(labels); axes[0].set_title("nearest-shade class of each pixel (cloth = blue, outside = black)")
axes[1].imshow(drawn[y0:y1, x0:x1, ::-1]); axes[1].set_title(f"frame {f0}: fitted circles")
for a in axes:
    a.axis("off")
plt.tight_layout(); plt.show()
rows[["cls", "u", "v", "r_px", "expected_r_px", "arc_support", "visible_fraction", "review_reason"]]

# %% [markdown]
# Reading: the cloth and its shadows fall into the cloth class; what is left are the balls and the player's
# hand. The six balls are found with radii within a few percent of the expected ones and an arc support of
# 0.53-0.67; the hand holding the cue gives four more "balls" (rows 6-9), partial outlines with an arc support
# of 0.33-0.42.
#
# **Expected radius.** A ball of radius $R$ whose centre is at distance $d$ from the camera images as a disc of
# radius $\approx f R / d$. With the pose, every pixel is back-projected onto the plane $z = R$ of the ball
# centres, which gives $d$ and the expected radius everywhere in the frame (`geometry.ball_radius_px`). The
# detector only accepts circles near that size, which removes most of the clutter.

# %%
uu, vv = np.meshgrid(np.linspace(x0, x1, 60), np.linspace(y0, y1, 30))
r_map = g.ball_radius_px(np.column_stack([uu.ravel(), vv.ravel()]), cam, pose, R_obj).reshape(uu.shape)
fig, ax = plt.subplots(figsize=(9, 3.6))
c = ax.contourf(uu, vv, r_map, levels=12, cmap="viridis")
ax.scatter(rows.u, rows.v, c="w", s=12)
ax.invert_yaxis(); ax.set_aspect("equal"); fig.colorbar(c, label="expected radius of an object ball (px)")
ax.set_title("expected ball radius over the table (dots: detections)"); plt.show()
print(f"expected radius from {r_map.min():.1f} px (far cushion) to {r_map.max():.1f} px (near cushion)")

# %%
crops = []
for f, img in frames.items():
    drawn = img.copy()
    for d in results[f][0]:
        cv2.circle(drawn, (round(d.u), round(d.v)), round(d.r_px), COLOURS_BGR[d.cls], 3)
    crops.append(drawn[y0:y1, x0:x1])
show(np.vstack(crops), "the three frames, detections drawn (white = cue ball)", width=10)

# %% [markdown]
# Reading: on all three frames every ball is found with its class, the rolling cue ball included; the only
# errors are the detections on the hand before the strike, which are left to the tracker (section 4).

# %% [markdown]
# ## 2 · CNN check (optional)
# A Faster R-CNN with one class "ball" (fine-tuned for this project) can confirm that a colour
# detection is a ball. In the pipeline it only scores detections and says where the colour detector searches;
# the class and the centre always come from the colour detector. The weights are in `data/models/`
# (training: `training/README.txt`); this step runs only if torch is installed (`requirements-cnn.txt`). The
# shipped detections already carry the CNN score (`ball_score`), which the tracker uses in section 5.

# %%
if importlib.util.find_spec("torch") is not None and pl.DEFAULT_CNN.exists():
    from pool import cnn
    net = cnn.BallCNN(pl.DEFAULT_CNN, scale=cnn.crop_scale(cam, pose, R_obj))
    boxes = net(frames[f0], debug["box"])
    uv = np.array([[d.u, d.v] for d in dets])
    print(f"{len(boxes)} CNN boxes; CNN score of each colour detection (0 = in no box: the detections on the hand):")
    print(pd.DataFrame({"cls": [d.cls for d in dets], "arc_support": [round(d.score, 2) for d in dets],
                        "cnn_score": cnn.score_at(uv, boxes).round(2)}).to_string(index=False))
else:
    print("CNN step skipped (torch is not installed); its scores are in the shipped detections:")
    print(dets_all[dets_all.frame == f0][["cls", "score", "ball_score"]].to_string(index=False))

# %% [markdown]
# ## 3 · Image → table, at the height of the ball centres
# Notebook 1 showed that ball centres must be mapped with the homography of their own plane, $z = R$ (the cue
# ball is smaller: $z = R_{cue}$). The pipeline also compensates for small camera motions by registering every
# frame to the empty-table frame; here we map with the session pose alone and compare with the pipeline's
# positions for the same frame.

# %%
uv = rows[["u", "v"]].to_numpy()
z = np.where(rows.cls == "cue", R_cue, R_obj)
xy = np.array([g.pixel_to_table(p[None], cam, pose, zi)[0] for p, zi in zip(uv, z)])
ours = rows[["cls"]].assign(x=xy[:, 0], y=xy[:, 1])
ref = dets_all[dets_all.frame == f0]
ours["arc_support"] = rows.arc_support
ours["to_pipeline_mm"] = [1000 * np.hypot(ref.x[ref.cls == c] - x, ref.y[ref.cls == c] - y).min()
                          for c, x, y in zip(ours.cls, ours.x, ours.y)]       # nearest pipeline ball of the class
ours.round(3)

# %% [markdown]
# Reading: the six balls agree with the pipeline's positions to about a millimetre (the camera barely moved
# during this video, and the JPEG copy changes the circle fit only slightly). The four detections on the hand
# have no counterpart in the pipeline's detections of this frame (it searches windows around known balls),
# and the tracker's guards would keep them out anyway (section 4).

# %% [markdown]
# ## 4 · Kalman tracking
# One constant-velocity Kalman filter per ball, in table metres (where "constant velocity" is physical): state
# $s = (x, y, v_x, v_y)$, prediction $s' = F s$ with $F = \begin{pmatrix} I & \Delta t\,I\\ 0 & I\end{pmatrix}$,
# $P' = F P F^\top + Q$, and $Q$ the noise of an unknown acceleration $\sigma_a = 0.3$ m/s² (friction).
# A detection $z$ is compared with the prediction through the innovation $\nu = z - H s'$ and its covariance
# $S = H P' H^\top + R$; the squared Mahalanobis distance $d^2 = \nu^\top S^{-1} \nu$ follows a $\chi^2_2$ law
# for the right ball, so the **gate** $d^2 < 13.8$ keeps 99.9 % of the true matches. Pairs inside the gate are
# accepted greedily by $d^2$. A strike, a collision or a cushion changes the velocity within one frame: the
# detection leaves the gate but stays within physical reach ($v_{max}\,\Delta t$). That pair is a **jump**:
# the filter restarts there with an unknown velocity, and the jump is kept for the event detection.

# %%
show_source(tk.KalmanCV)

# %%
window = dets_all[dets_all.frame.between(*WINDOW)].reset_index(drop=True)
prm = pl.tracker_params(cfg)                    # the pipeline's tracker settings (clutter guards on)
t0 = time.time()
tracks, jumps = tk.track_detections(window, prm)
print(f"frames {WINDOW[0]}-{WINDOW[1]} ({window.t.min():.1f}-{window.t.max():.1f} s): {len(window):,} detections "
      f"-> {tracks.track.nunique()} confirmed tracks, {len(jumps)} jumps, in {time.time() - t0:.1f} s")
tk.summarise_tracks(tracks)[["cls", "t0", "t1", "duration", "detected_frac", "jumps", "path_m"]]

# %% [markdown]
# The tracker runs with the **clutter guards** used for all reported results: detections with a weak arc
# support are kept only where a confident track expects its ball, there is one cue ball per frame, a track
# only takes compatible classes, a restarted track only takes detections within physical reach, and a resting
# ball keeps its place. They matter on this video because the player's hand under warm light is often
# detected as a "cue" or "red" ball.
#
# Reading: no track is started on the hand: the six confirmed tracks are the six balls, each detected on
# 99-100 % of the frames, and the four jumps are the cue ball's strike and collision and the yellow's collision
# and cushion bounce.

# %% [markdown]
# ## 5 · Track repair, ball tracks and events
# **Repair** undoes two tracker errors: a resting ball whose track jumped onto a wrong circle and came back at
# once, and a ball hidden longer than the tracker waits (its new track is joined to the old one if a straight
# path, unfolded at the cushions, links them). **Ball tracks** are those that live long, are detected on at
# least half of their frames, and that the CNN sees as a ball. **Events**: around each jump, a straight line
# is fitted to the detections before and after; the event is placed where the two lines meet (sub-frame time)
# and named from its place and the other tracks: *start* (a ball at rest starts moving), *collision* (another
# ball within reach), *cushion* (at the nose line), *pocket*, *stop*.

# %%
tracks, stitches = tk.stitch_tracks(tracks, L, W, R_obj, pockets=cfg["pocket_geometry"])
ball_ids = pl.ball_track_ids(tracks, window)
balls = tracks[tracks.track.isin(ball_ids)]
events = tk.find_events(balls, L, W, R_obj, pockets=cfg["pocket_geometry"])
print(f"{len(stitches)} repairs; ball tracks: {ball_ids}")
events[["track", "cls", "kind", "detail", "t", "x", "y", "speed_before", "speed_after"]]

# %% [markdown]
# ## 6 · The shot record
# A shot starts at a *start* event of a ball that was **at rest** before it and moves away after it (hand and
# cue tracks never rest, so they cannot start a shot). It ends when every ball is at rest for 0.5 s. The record
# holds each ball's start and final position (median of its detections at rest), the struck ball, and the time
# of its first collision or cushion: this is what the forecast must predict, and what it is scored against.

# %%
records = tk.split_shots(balls, events, strict=True, strict_params=pl.shot_params())
rec = min(records, key=lambda r: abs(r.t_strike - T_STRIKE))
cls_of = balls.groupby("track").cls.first()
print(f"strike at {rec.t_strike:.3f} s, struck ball = track {rec.struck} ({cls_of[rec.struck]}), "
      f"first hit {rec.first_hit:.3f} s later, all at rest at {rec.t_rest:.3f} s, scored: {pl.scored(rec)}")
pd.DataFrame([dict(track=k, cls=cls_of[k], x0=rec.start[k][0], y0=rec.start[k][1],
                   x1=rec.final[k][0] if rec.final[k] is not None else np.nan,
                   y1=rec.final[k][1] if rec.final[k] is not None else np.nan,
                   moved_cm=100 * np.linalg.norm(rec.final[k] - rec.start[k]) if rec.final[k] is not None else np.nan)
              for k in rec.start])

# %%
PLOT = {"cue": "0.55", "red": "tab:red", "yellow": "gold", "black": "k"}
MARK = {"start": "*", "collision": "X", "cushion": "s", "stop": "o", "pocket": "v", "turn": "d"}
shot_ev = events[events.t.between(rec.t_strike - 0.01, rec.t_rest + 0.01)]
fig, axes = plt.subplots(1, 2, figsize=(15, 4.6), gridspec_kw=dict(width_ratios=[1.25, 1]))
ax = axes[0]
ax.add_patch(plt.Rectangle((0, 0), L, W, fc="#2b5aa0", ec="k", alpha=0.25))
for p in cfg["pocket_geometry"]:
    ax.add_patch(plt.Circle(p.centre, 0.05, fc="k", alpha=0.6))                 # 10 cm pocket
for tid, d in rec.tracks.groupby("track"):
    det_rows = d[d.detected]
    ax.plot(det_rows.x_det, det_rows.y_det, ".", ms=2, color=PLOT[cls_of[tid]])
    ax.plot(d.x, d.y, "-", lw=1, color=PLOT[cls_of[tid]], label=f"track {tid} ({cls_of[tid]})")
    ax.add_patch(plt.Circle(rec.start[tid], R_obj, fc="none", ec=PLOT[cls_of[tid]], ls="--"))
for _, e in shot_ev.iterrows():
    ax.plot(e.x, e.y, MARK.get(e.kind, "+"), ms=9, mfc="none", mec="k")
ax.set_xlim(-0.08, L + 0.08); ax.set_ylim(-0.08, W + 0.08); ax.set_aspect("equal")
ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.legend(loc="upper right", fontsize=8)
ax.set_title("tracks on the table (dots: detections, dashed: start, markers: events)")
ax = axes[1]
for tid, d in rec.tracks.groupby("track"):
    ax.plot(d.t - rec.t_strike, d.speed, color=PLOT[cls_of[tid]], label=f"track {tid}")
for kind, group in shot_ev.groupby("kind"):
    for t in group.t:
        ax.axvline(t - rec.t_strike, color="k", lw=0.6, ls=":")
    ax.plot(group.t - rec.t_strike, group.speed_after, MARK.get(kind, "+"), mfc="none", mec="k", ms=8, label=kind)
ax.set_xlabel("time after the strike (s)"); ax.set_ylabel("filtered speed (m/s)")
ax.set_title("speed against time, with the events"); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()

# %% [markdown]
# Reading: the struck cue ball hits the yellow 0.41 s after the strike; the yellow bounces off the near cushion
# and both roll to rest. Each velocity change is an event. Right after the strike and after the collision the
# speed drops fast (the ball slides on the cloth), then decreases slowly and almost linearly (rolling): the two
# friction regimes that the simulation of notebook 3 models.

# %% [markdown]
# ## Conclusions
# - The colour detector finds every ball on still frames and gives sub-pixel centres; the expected radius from
#   the pose removes most of the clutter. Its weak points are blurred moving balls and the player's hand.
# - The tracker turns noisy, incomplete detections into one trajectory per ball, in metres, and its jumps give
#   the events of the shot with sub-frame times.
# - The shot record (start and final positions, struck ball, first hit) is the input and the ground truth of
#   the forecast (notebook 3).
#
# **Limits.** The detector's thresholds were set on our table, balls and light; a new room needs new colour
# samples. On the match (notebook 3) some tracks still fragment when hands and the cue are over the table.
