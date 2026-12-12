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
# # 1 · Geometry: from image pixels to table metres
#
# The forecast needs every ball's position in **metres on the table**, measured in a frame of a phone video.
# This notebook builds that mapping and measures how accurate it is:
#
# 1. the camera model (intrinsics K and lens distortion) from a checkerboard calibration;
# 2. the four cushion-nose lines, found from image edges with RANSAC, and the table corners they meet at;
# 3. the table pose (R, t) from the corners (solvePnP);
# 4. why a single plane homography is wrong for ball centres, and the height-aware mapping
#    $H_z = K\,[r_1\;\; r_2\;\; z\,r_3 + t]$;
# 5. the accuracy against tape-measured ball positions: naive homography against $H_z$;
# 6. our from-scratch DLT homography checked against OpenCV.
#
# **Course methods.** Pinhole camera, radial distortion and calibration from a reference object (week 4);
# edges, resampling and bilinear interpolation (week 2); RANSAC line fits, homography DLT with normalisation
# (week 3); pose from a known planar object, plane homographies (week 4).
#
# **Data.** Everything is read from `data/demo/` and `data/calib/`: an empty-table frame and a frame of a
# still layout of 7 balls whose positions were measured with a tape (tripod session 2026-11-10). The frames
# are JPEG copies of the raw 4K video frames, so numbers can differ slightly from the raw frames.

# %%
# %matplotlib inline
# %config InlineBackend.figure_formats = ["jpeg"]
import json

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pool import detection as det
from pool import evaluation as ev
from pool import geometry as g
from pool import table_fit as tf
from pool.display import draw_fit, show, show_source
from pool.io import ROOT, load_config

pd.set_option("display.precision", 2)
plt.rcParams["figure.dpi"] = 80

# %% [markdown]
# ## Inputs

# %%
DEMO = ROOT / "data" / "demo"
EMPTY = DEMO / "frames" / "tripod_2026-11-10_empty_f0.jpg"          # empty table, same camera position
LAYOUT = DEMO / "frames" / "tripod_2026-11-10_layout_f520.jpg"      # 7 balls, positions measured with a tape
TAPE = ROOT / "data/labels/2026-11-10_redyellow_tripod_20261110_124557_2_tape.json"
CAMERA = ROOT / "data/calib/2026-11-06_redyellow_handheld_camera.json"
SESSION_POSE = ROOT / "data/calib/2026-11-10_redyellow_tripod_20261110_124557_4_pose.json"   # from 43 frames
SAMPLES = ROOT / "data/samples"                                   # colour samples of the ball detector

cfg = load_config()
L, W, h_nose, R_obj, R_cue = cfg["L"], cfg["W"], cfg["h_nose"], cfg["R_obj"], cfg["R_cue"]
empty, layout = cv2.imread(str(EMPTY)), cv2.imread(str(LAYOUT))
print(f"playing area {L} x {W} m, cushion nose at {1000 * h_nose:.0f} mm, ball radius {1000 * R_obj:.1f} mm "
      f"(cue ball {1000 * R_cue:.1f} mm); frames {empty.shape[1]} x {empty.shape[0]}")
show(np.hstack([empty, layout]), "empty table | still layout (tape-measured)")

# %% [markdown]
# ## 1 · Camera model
# A pinhole camera maps a point $X_c$ in camera coordinates to the pixel $u = K\,X_c / Z_c$ with
# $K = \begin{pmatrix} f_x & 0 & c_x\\ 0 & f_y & c_y\\ 0 & 0 & 1\end{pmatrix}$; the lens bends rays radially,
# $x_d = x\,(1 + k_1 r^2)$ in normalised coordinates. K and $k_1$ were estimated once for the phone's
# ultra-wide lens in its 4K video mode (`scripts/calibrate_camera.py`): a checkerboard of known square size is
# filmed from many angles, its corners are detected, and `cv2.calibrateCamera` (Zhang's method: a closed-form
# start from the plane homographies, then non-linear minimisation of the reprojection error) returns K and the
# distortion. Only $k_1$ is kept: higher terms did not improve held-out frames (the phone already corrects the
# lens in software).

# %%
cam = g.CameraModel.load(str(CAMERA))
print("K =\n", cam.K.round(1), "\ndistortion (k1, k2, p1, p2, k3) =", np.ravel(cam.dist).round(4))
uu, vv = np.meshgrid(np.linspace(0, 3839, 33), np.linspace(0, 2159, 19))
grid = np.column_stack([uu.ravel(), vv.ravel()])
shift = np.linalg.norm(g.undistort_px(grid, cam) - grid, axis=1).reshape(uu.shape)
fig, ax = plt.subplots(figsize=(8, 4.5))
c = ax.contourf(uu, vv, shift, levels=12)
ax.invert_yaxis(); ax.set_aspect("equal"); fig.colorbar(c, label="px")
ax.set_title("distortion: how far undistortion moves each pixel"); plt.show()
print(f"undistortion shift: {shift[9, 16]:.1f} px at the centre, {shift.max():.1f} px at most (corners)")

# %% [markdown]
# Reading: no correction at the centre, growing towards the corners of the 4K frame: it bends the
# cushions near the image edges, so lines are fitted on undistorted points.
#
# ## 2 · Cushion-nose lines by edges + RANSAC, and the corners
# The playing area ends at the **cushion noses**. The blue cloth is segmented by colour (its outline is the
# back of the cushions); along each side, intensity profiles across the cushion are searched for the step at
# the nose (`snap_to_edge`, bilinear sampling). The edge points still contain outliers (pocket jaws, the
# diamonds on the rail), so each line is fitted by **RANSAC**: draw 2 points, count the points within 3 px of
# their line, keep the largest consensus set, refit it by total least squares. The number of draws for a
# success probability $p$ with inlier ratio $w$ is $N = \log(1-p) / \log(1-w^2)$. Lines are fitted on
# undistorted points (straight lines stay straight only without distortion). A corner is the intersection of
# two lines, in homogeneous coordinates the cross product $c = l_1 \times l_2$.

# %%
show_source(g.fit_line_ransac)

# %%
fit = tf.fit_table(empty, cam, L, W, h_nose, tf.SNAP_PROFILES["high"])   # "high": camera high above the near cushion
print("line fit RMS (px):", {k: round(v, 2) for k, v in fit["rms"].items()})
print("inliers:", {k: f"{int(v.sum())}/{len(v)}" for k, v in fit["inl"].items()})
show(draw_fit(empty, fit, cam, L, W), "nose lines, edge points (black = RANSAC outliers), corners, 25 cm grid")

# %% [markdown]
# Reading: each side gives a line with a sub-pixel to ~1 px residual; the 25 cm grid drawn back with the pose
# of the next section lies on the cloth.
#
# ## 3 · Table pose by solvePnP
# The four corners are known in table coordinates, $(0,0)$, $(L,0)$, $(L,W)$, $(0,W)$, at the height of the
# nose, $z = h$. With K known, the pose $(R, t)$ that maps them to the observed (undistorted) corners is the
# perspective-n-point problem; for 4 coplanar points `cv2.solvePnP` with the IPPE method solves it from the
# plane homography and refines it. The camera centre in table coordinates is $C = -R^\top t$.

# %%
show_source(g.pose_from_corners)

# %%
pose = fit["pose"]
session = g.TablePose.load(str(SESSION_POSE))
corners = g.table_corners(L, W)
moved = np.linalg.norm(g.table_to_pixel(corners, cam, pose, h_nose) - g.table_to_pixel(corners, cam, session, h_nose), axis=1)
print("camera centre (m, table frame): this frame", g.camera_centre(pose).round(3),
      "| session pose (median of 43 frames)", g.camera_centre(session).round(3))
print("corners, this frame vs the session pose (px):", moved.round(2))

# %% [markdown]
# Reading: one frame gives the same pose as the median over 43 frames to about a pixel at the corners. The
# camera is about 1.3 m above the cloth, behind the near cushion. The rest of the notebook uses this
# single-frame pose.
#
# ## 4 · Why one plane homography is wrong for the balls
# A homography maps one plane to the image exactly. With the pose, the plane at height $z$ maps as
# $\tilde u \sim K\,[r_1\;\; r_2\;\; z\,r_3 + t]\,(x, y, 1)^\top = H_z\,(x, y, 1)^\top$
# (the third column of $[R\,|\,t]$ multiplied by $z$ is folded into the translation). A homography fitted on
# the cloth, or on the four nose corners, is $H_0$ or $H_h$; a ball centre is at $z = R$, so mapping its pixel
# with the wrong plane shifts it along the viewing ray, away from (or towards) the point under the camera. With
# the camera at height $Z$ the shift is about $d \cdot \Delta z / (Z - \Delta z)$ for a point at distance $d$
# from the foot of the camera. Below: the error of mapping ball centres with the nose-plane homography.

# %%
show_source(g.homography_at_height, g.pixel_to_table)

# %%
xs, ys = np.meshgrid(np.linspace(0.1, L - 0.1, 12), np.linspace(0.1, W - 0.1, 6))
truth_grid = np.column_stack([xs.ravel(), ys.ravel()])
uv = g.table_to_pixel(truth_grid, cam, pose, R_obj)                            # where ball centres appear
wrong = g.apply_homography(np.linalg.inv(g.homography_at_height(cam, pose, h_nose)), g.undistort_px(uv, cam))
err = wrong - truth_grid
fig, ax = plt.subplots(figsize=(10, 5))
ax.add_patch(plt.Rectangle((0, 0), L, W, fill=False))
q = ax.quiver(truth_grid[:, 0], truth_grid[:, 1], err[:, 0], err[:, 1], 100 * np.linalg.norm(err, axis=1),
              angles="xy", scale_units="xy", scale=0.1)
fig.colorbar(q, label="error (cm)")
Cc = g.camera_centre(pose)
ax.plot(Cc[0], Cc[1], "kv", ms=10, label="foot of the camera")
ax.set(xlim=(-0.1, L + 0.1), ylim=(Cc[1] - 0.1, W + 0.1), aspect="equal", xlabel="x (m)", ylabel="y (m)",
       title="ball centres mapped with the nose-plane homography (arrows x 10)")
ax.legend(loc="upper right"); plt.show()
print(f"error with the nose plane: median {100 * np.median(np.linalg.norm(err, axis=1)):.2f} cm, "
      f"max {100 * np.linalg.norm(err, axis=1).max():.2f} cm")

# %% [markdown]
# Reading: the ball centres are 9.6 mm below the nose plane, and the camera is only 1.27 m high and looks at
# the table obliquely, so the nose-plane mapping pushes every ball 1–2 cm away from the camera, more at the
# far cushion. Mapping at $z = R$ removes this bias by construction.
#
# ## 5 · Accuracy against the tape
# Seven balls of the still layout were measured with a tape from the corner C0. The balls are found with the
# project's colour detector (notebook 2 explains it), each detection is matched to the tape ball of the same
# colour nearest to where the pose projects it, and its centre is mapped three ways (`evaluation.ablation`):
# the **naive homography** of the 4 raw corners (week-1 method: nose plane, distorted pixels), the same after
# **undistortion**, and the calibrated, height-aware $H_z$ at $z = R$ (cue ball: $R_{cue}$). The black ball is
# not found by colour here (it sits in the shadow of a pocket), and the red touching the cue ball is merged
# with it on this frame: 5 of the 7 balls are scored.

# %%
tape = json.loads(TAPE.read_text())
truth = {k: np.array(v) / 100 for k, v in tape["tape_cm"].items()}
model = det.train_colours(SAMPLES)
dets, _, _ = det.detect(layout, cam, pose, model, R_obj, R_cue)
rows, used = [], set()
for d in dets:
    z = R_cue if d.cls == "cue" else R_obj
    same = {b: xy for b, xy in truth.items() if b.split("_")[0] == d.cls and b not in used}
    if not same:
        continue
    near = min(same, key=lambda b: np.linalg.norm(g.table_to_pixel(same[b][None], cam, pose, z)[0] - (d.u, d.v)))
    if np.linalg.norm(g.table_to_pixel(truth[near][None], cam, pose, z)[0] - (d.u, d.v)) > 60:
        continue
    used.add(near)
    rows += [{"ball": near, "method": m, "x": xy[0], "y": xy[1]}
             for m, xy in ev.ablation((d.u, d.v), fit, cam, z, L, W).items()]
summary = ev.summarise(pd.DataFrame(rows), truth)
print(f"{len(used)} of {len(truth)} tape balls detected")
print(ev.pivot_errors(summary).round(2))
print("\nH_z, per ball (cm):")
print(summary[summary.method == "H_z (z = R)"].set_index("ball")[["err_cm", "dx_cm", "dy_cm"]].round(2))

# %%
rms = summary[summary.ball == "RMS"].set_index("method").loc[ev.METHODS, "err_cm"]
fig, ax = plt.subplots(figsize=(6, 3))
ax.barh(rms.index[::-1], rms.values[::-1], color=["tab:green", "tab:orange", "tab:red"])
for y, v in enumerate(rms.values[::-1]):
    ax.text(v + 0.03, y, f"{v:.2f} cm", va="center")
ax.set(xlabel="RMS error against the tape (cm)", title="geometry ablation, one frame"); plt.show()

# %% [markdown]
# Reading: the naive homography is wrong by about 1.4 cm RMS; undistortion alone changes little; the
# height-aware mapping brings the error to about 0.6 cm, the level of the tape itself (two touching balls were
# measured 3 mm too close) and of the detector (1 px is about 1–3 mm on the table). On this frame and these
# five balls; over the whole clip and all seven balls the height-aware error is about 1 cm, with a shift of
# the mid-table balls towards the camera that remains unexplained.
#
# ## 6 · Our DLT against OpenCV
# The direct linear transform writes $\tilde u \sim H \tilde x$ as two linear equations per correspondence in
# the 9 entries of H and takes the right singular vector of the smallest singular value; points are first
# normalised (centroid at 0, mean distance $\sqrt2$) so that the system is well conditioned. The naive
# homography of the four raw corners is computed with our implementation and with `cv2.findHomography`, and
# used to warp the frame to a top view (inverse warp with bilinear interpolation, also our own).

# %%
show_source(g.homography_dlt)

# %%
H_ours = g.homography_dlt(corners, fit["c_raw"])
H_cv, _ = cv2.findHomography(corners, fit["c_raw"])
test = np.column_stack([np.random.default_rng(0).uniform(0, L, 200), np.random.default_rng(1).uniform(0, W, 200)])
print(f"max difference of the mapped points, ours vs OpenCV: "
      f"{np.abs(g.apply_homography(H_ours, test) - g.apply_homography(H_cv, test)).max():.1e} px")
top = g.warp_top_view(layout, H_ours, L, W, px_per_m=400)
show(top, "naive top view of the layout (nose plane): balls are stretched along the viewing direction", width=10)

# %% [markdown]
# Reading: the two homographies agree to far below a pixel. The top view also shows why balls are never
# detected in it: a sphere above the mapped plane is smeared along the viewing direction, so detection works
# on the raw frame and only the centre is mapped, with $H_z$.
#
# ## Conclusions
# * Edges + RANSAC give the four cushion-nose lines on a single frame, and solvePnP on their corners gives the
#   pose to about a pixel of the 43-frame session pose.
# * Ball centres are one radius above the cloth: mapping them with the height-aware homography $H_z$ instead of
#   the naive homography divides the error against the tape by more than two (1.4 cm to 0.6 cm RMS here).
# * Limits: one frame, one layout and five balls; the tape itself is good to a few millimetres; a systematic
#   shift of the mid-table balls seen on the whole clip remains unexplained.
