Pool Shot Forecaster
CSC_51073 Image Analysis and Computer Vision, Ecole Polytechnique

Authors: Nicolas El Bourji, Jean Paul Aldawaliby


START HERE
----------
  report/main.pdf   the report
  teaser.mp4        the teaser video (14 s), in the shared folder:
                    https://drive.google.com/drive/folders/1SnVgHX-z-bm5dx2yb_FidPB_Ni5N1ufb?usp=sharing
  notebooks/        three notebooks that run from the demo data, about a minute each
                    (section 4.1): 01_geometry, 02_detection_tracking, 03_simulation_forecast

Use Python 3.12 (section 2): it is the set-up everything was tested with.


1. WHAT IT DOES
---------------
A phone on a tripod films a real pool table. The program works on the recorded video: it
identifies the shots, estimates each shot from the first few frames after the detected
strike, simulates it with a physics engine, and predicts where every ball will roll and
stop; scripts/overlay_forecast.py draws that forecast on the recording (section 4.3). The
main result is the error (cm) between the forecast and the tracked final ball positions, as
a function of the number of frames used after the strike.

Pipeline: camera calibration (checkerboard) -> table pose from the cushion lines (RANSAC
line fits, solvePnP) -> height-aware image <-> table mapping -> colour-based ball detection
(optionally guided by a small CNN) -> Kalman tracking and event detection -> shot
segmentation -> shot estimation (line fit, Nelder-Mead) and simulation (pooltool) ->
forecast errors against the tracked final positions.


2. REQUIREMENTS AND INSTALLATION
--------------------------------
Python 3.12 is recommended: everything was tested with it, on Windows 11, and
requirements.txt pins the versions of that set-up. The package itself asks for Python 3.10
or later; other versions were not tested. From the repository root:

    python -m venv .venv
    .venv\Scripts\activate                  (Linux / macOS: source .venv/bin/activate)
    pip install -r requirements.txt
    pip install -e .

requirements.txt pins the tested versions. It contains an extra package index
(archive.panda3d.org): pooltool needs a development build of panda3d.
"pip install -e ." installs the package `pool` (src/pool) so that the scripts and tests
can import it.

Optional, the ball CNN (pool.cnn; CPU is enough):

    pip install -r requirements-cnn.txt

The CNN weights are in the repository (data/models/cnn_finetuned_data5.pt, 3.8 MB).
Without torch, run the pipeline with --no-cnn.


3. DATA
-------
In the repository:
  config/table.yaml       measured table: playing area 2.15 x 1.02 m (cushion nose to cushion
                          nose), cushion nose height, ball diameters, pockets, checkerboard
  data/sessions.csv       one row per filming session (camera position, video rotation,
                          cushion-edge profile, raw folder name)
  data/calib/             camera calibration (2026-11-06_redyellow_handheld_camera.json,
                          ultra-wide lens, 3840 x 2160 at 60 fps), the table pose of each
                          tripod video (*_pose.json), and the checkerboard image shown full
                          screen on a laptop for the calibration (24 mm squares)
  data/labels/            tape-measured ball positions of the 2026-11-10 still layout
                          (geometry ground truth, notebook 01)
  data/samples/           colour samples of the detector (cloth and ball shades)
  data/demo/              demo data pack: a few frames, the validation video's detections and
                          the final result tables (section 4.1, data/demo/README.txt)
  data/models/            weights of the ball CNN (cnn_finetuned_data5.pt); how it was trained:
                          training/README.txt

The physics of the simulation (rolling and sliding friction, cushion restitution and
friction, ball-ball restitution) is simulation.Physics() in src/pool/simulation.py;
notebook 03 shows where the values come from.

Not in the repository (too large):
  data/raw/               the raw 4K videos, laid out as data/raw/<raw folder>/<recording>.mp4
                          (the raw folder of each session is in data/sessions.csv)
  outputs/                everything the scripts and notebooks write: pipeline runs in
                          outputs/<session>/<recording>/ (cached detections
                          shot_f<a>-<b>_table_xy.csv, tracks, events, shots.csv, forecast
                          errors), figures in outputs/figures/

Teaser and validation video:
  https://drive.google.com/drive/folders/1SnVgHX-z-bm5dx2yb_FidPB_Ni5N1ufb?usp=sharing
  The shared folder holds two files:
  teaser.mp4      the teaser video (14 s)
  shot_002.mp4    the validation video (2.3 GB); save it as data/raw/2-12-2026/shot_002.mp4

Without the video the tests, the notebooks and the quick start of section 4.1 run as
written. The detection stages of 4.2 and the overlay of 4.3 need a video: the validation
video is enough for both. The calibration of 4.4 needs a checkerboard video.

Sessions:
  2026-11-06_redyellow_handheld   checker_002: the camera calibration used by every session
  2026-11-10_redyellow_tripod     still layout with tape-measured balls and its empty table
                                  (geometry, notebook 01)
  2026-12-02_redyellow_tripod     shot_002: validation video (simple shots, 6 balls)
  2026-11-27_redyellow_tripod     one full match (recording 20261127_135716): the test set,
                                  kept apart for the forecast


4. HOW TO RUN
-------------
All commands are run from the repository root.

4.1 Quick start without the videos

The demo data pack data/demo/ (about 10 MB; see data/demo/README.txt) holds a few video
frames, the cached detections of the validation video and the result tables of the two
final runs. After the installation of section 2:

  a) Tests (synthetic data only, under a minute):

    python -m pytest tests -q

  b) The three notebooks (each runs in about a minute and writes nothing outside outputs/):

    jupyter nbconvert --to notebook --execute --inplace notebooks/01_geometry.ipynb
    jupyter nbconvert --to notebook --execute --inplace notebooks/02_detection_tracking.ipynb
    jupyter nbconvert --to notebook --execute --inplace notebooks/03_simulation_forecast.ipynb

     01_geometry              camera model, cushion lines (edges + RANSAC), table pose
                              (solvePnP), height-aware mapping, accuracy against tape-measured
                              balls, our DLT against OpenCV
     02_detection_tracking    colour detector on frames of a shot, image -> table, Kalman
                              tracking, events and the shot record
     03_simulation_forecast   pooltool with our table and physics (and where the rolling
                              friction comes from), methods A and B on that shot, the
                              evaluation figures (written to outputs/figures/), and a
                              forecast drawn on two frames of the video

     Or open them in Jupyter (jupyter lab). The .py files are jupytext twins of the
     notebooks (same cells, easier to read and diff).

  c) The last three pipeline stages on the validation video, from its shipped detections
     (1-3 minutes): copy them where the pipeline expects the run folder, then run
     track, shots and forecast (the video file is not needed for these stages):

    python -c "import shutil; shutil.copytree('data/demo/validation_run', 'outputs/2026-12-02_redyellow_tripod/shot_002', dirs_exist_ok=True)"
    python scripts/run_pipeline.py data/raw/2-12-2026/shot_002.mp4 ^
        --pose data/calib/2026-12-02_redyellow_tripod_shot_002_pose.json ^
        --stages track,shots,forecast --frames 32

     Expected: 22 strikes, 20 scored; after N = 32 frames, final-position error (median over
     the 20 scored shots) 21.7 cm for method A and 25.5 cm for method B, against 66.0 cm for
     the baseline "nothing moves". That baseline is the mean distance travelled by all the
     balls that moved; the report takes the median over shots, as for the two methods, which
     gives 61.2 cm. shots.csv is identical to data/demo/results/validation/
     shots.csv. Without --frames 32 all twelve N = 2 ... 192 are computed (about 10 minutes),
     and forecast_vs_frames_summary.csv then equals the shipped one.
     A stage whose output already exists is skipped: add --force when running again with
     other options.

4.2 The pipeline: video -> forecast errors

    python scripts/run_pipeline.py <video> --pose <pose.json> [options]

Stages, in order (each one skipped when its output exists; rerun the same command to
resume, --force to redo; --stages chooses them):
  activity   time segments where something moves on the table (frame differencing)
  detect     ball detection on every frame of the segments (colour detector run in windows
             around the predicted balls, CNN-guided searches) + camera-motion compensation,
             positions mapped to the table at the ball-centre height
  track      Kalman tracking (with guards against hand and cue detections), track repair,
             events (strike, collisions, cushions, pockets, stops)
  shots      one row per strike in shots.csv (complete / scored), shots start from balls
             at rest
  forecast   forecasts after N = 2 ... 192 frames with method A (shot estimated from the
             strike) and method B (simulation from the tracked state), errors against the
             tracked final positions

The two final runs (all stages, with the ball CNN):

    validation video:
    python scripts/run_pipeline.py data/raw/2-12-2026/shot_002.mp4 ^
        --pose data/calib/2026-12-02_redyellow_tripod_shot_002_pose.json ^
        --camera data/calib/2026-11-06_redyellow_handheld_camera.json

    match (test set, kept apart for the forecast; --hybrid finds the black ball, which the
    colour detector misses in the match's daylight (report, section 3.2); it was added
    after a first detection pass of this video):
    python scripts/run_pipeline.py data/raw/2026-11-27_full_match_tripod/20261127_135716.mp4 ^
        --pose data/calib/2026-11-27_redyellow_tripod_20261127_135716_pose.json ^
        --camera data/calib/2026-11-06_redyellow_handheld_camera.json --hybrid

(^ continues a line in the Windows command prompt; use \ in bash.) Results go to
outputs/<session>/<recording>/ (--out-root changes outputs/). The detection of the match
takes several hours on a laptop.

Options:
  --pose FILE        table pose of the video (fitted from --empty and saved there if the
                     file does not exist)
  --camera FILE      camera model of the video mode (default: the ultra-wide 4K60
                     calibration of data/calib/)
  --empty VIDEO      empty-table video of the session, to fit the pose
  --stages LIST      stages to run (default: all five)
  --frames LIST      forecast after these N only, e.g. 8,32,96
  --methods LIST     strike (method A) and / or state (method B)
  --workers N        processes for the activity scan and the detection (default 6)
  --ranges LIST      only these frames, e.g. 420-2820,6790-7330
  --out-root DIR     output root (default outputs/)
  --force            redo the stages even if their outputs exist
  --no-cnn           colour detector only (torch not needed)
  --hybrid           detector: add the black ball found by background subtraction against
                     the empty table, and balls in CNN boxes the colour detector missed
  --in-order         no seeking (variable-frame-rate videos)

4.3 The forecast drawn on the video

    python scripts/overlay_forecast.py <run folder> --shot K [options]

Needs a pipeline run folder (outputs/<session>/<recording>/ with shots.csv, from section
4.1 c) or 4.2), the raw video and the table pose of that video. For one scored shot of
shots.csv it recomputes the forecasts with their simulated paths (a few seconds each) and
draws them on every frame of the shot: forecast dashed (the path still to come, a ring at
the predicted rest position), reality solid (the path followed so far, and once every ball
has stopped its true rest position and the error in cm). The forecast shown is the one
made after the last N of 2, 4, 8, ... 192 frames already seen, so it updates as the shot
goes on. Table points are drawn at the height of the ball centres, through the camera
model, the table pose and the camera-motion homography of each frame.

    validation video, shot 0, camera view next to a top-view diagram:
    python scripts/overlay_forecast.py outputs/2026-12-02_redyellow_tripod/shot_002 ^
        --shot 0 --side-by-side

Written to <run folder>/overlay/: shot<K>_<method>.mp4 (1080p; _sbs.mp4 with
--side-by-side), stills shot<K>_<method>_N<n>.jpg (the frame n frames after the strike) and
shot<K>_<method>_final_N<n>.jpg (the last frame, forecast against truth), and the per-ball
errors printed at the end. On a laptop: 0.5-3 minutes for the forecasts, then about half
a second per video frame (a 5 s shot is 300 frames).

Options:
  --method M         state (method B, default), strike (method A) or both
  --freeze-at N      show only the forecast made after N frames
  --video FILE       raw video (default: data/raw/<raw folder>/<recording>.mp4)
  --pose FILE        table pose (default: data/calib/<session>_<recording>_pose.json)
  --camera FILE      camera model (default: the ultra-wide 4K60 calibration)
  --stills LIST      N values of the stills (default 8,32,96,192)
  --before S         seconds of video before the strike (default 1)
  --after S          seconds of video after the last ball stops (default 1)
  --height PX        output height (default 1080)
  --fps-out F        output frame rate (default 60, every frame)
  --workers N        processes for the forecasts (default 2)
  --side-by-side     camera view | top-view diagram (the balls on the warped empty table)
  --ppm P            pixels per metre of the top-view diagram (default 600)
  --dest DIR         output folder (default <run folder>/overlay)
  --force            recompute the forecasts saved by an earlier run

4.4 Camera calibration for a new video mode

    python scripts/calibrate_camera.py data/raw/<session>/checker_001.mp4

Film the checkerboard of data/calib/ (shown full screen, size in config/table.yaml) with
the board still and the phone moving, sweeping it into the corners of the frame. The camera
model is written to data/calib/<session>_<video>_camera.json (--out changes it), with the
detected corners cached next to it (--rescan redoes the scan); --model chooses the
distortion model (default k1), --step and --n-views the frames scanned and used. The table
pose of a new session comes from run_pipeline.py --empty <empty-table video>.


5. FOLDER MAP
-------------
config/                 measured table and balls (table.yaml)
data/                   calibration, labels, colour samples, session list, demo data pack
                        (see section 3)
notebooks/              three notebooks that run from data/demo/ (jupytext pairs .py / .ipynb)
report/                 the report: main.pdf, its LaTeX sources (main.tex, sections/,
                        references.bib) and figures/
scripts/               run_pipeline.py (the whole chain), overlay_forecast.py (the forecast
                        drawn on the video) and calibrate_camera.py
src/pool/               the library
tests/                  unit tests (pytest), synthetic data only
training/               training of the ball CNN: six notebooks (base training on three public
                        datasets, rendered overlapping balls, labelling tool, fine-tuning on our
                        table, detection on a video) and README.txt (how to run them, datasets and
                        their licences, recorded scores)

src/pool/
  activity.py      moving segments of a long video (frame differencing with hysteresis)
  calibration.py   camera calibration from a checkerboard video (Zhang's method)
  cnn.py           ball CNN (Faster R-CNN, one class) as a ball score and a search guide
  detection.py     colour-based ball detector and classifier (red / yellow / cue / black)
  display.py       notebook helpers: show source code and images, draw fitted lines
  evaluation.py    geometry accuracy against tape-measured positions (ablation)
  fusion.py        per-frame fusion of the hybrid detector
  geometry.py      camera model, table pose, image <-> table mapping at any height
  hybrid.py        ball inside a box: circle fit on edges (RANSAC) + colour class
  io.py            project root, config loader, sessions (data/sessions.csv), output
                   folders, frame readers (session rotation)
  overlay.py       the forecast drawn on a video frame (projection at the ball-centre height,
                   camera-motion homography) and the top-view diagram
  pipeline.py      fast detector and the whole chain in stages; reading a run back
  pockets.py       black ball by background subtraction against the empty table
  simulation.py    pooltool set-up with our table and physics, shot estimation, forecasts,
                   rolling and cushion fits
  stabilise.py     camera-motion compensation (plane homography from ORB + RANSAC)
  table.py         pocket geometry from config/table.yaml
  table_fit.py     automatic table fit: cloth mask, cushion edges, RANSAC lines, pose
  tracking.py      Kalman tracker, association, track repair, events, shot segmentation
  types.py         the Detection record shared by detection and geometry


6. COORDINATE FRAMES AND UNITS
------------------------------
Image: pixel (u, v) of the RAW (distorted) frame, u to the right, v down, as read by
  pool.io.read_frame / iter_frames: upright landscape 3840 x 2160 (videos stored in
  portrait are turned back with the session's `rotation` in data/sessions.csv).
Table: metres. Origin C0 = the corner pocket nearest the camera, at the point where the
  two cushion-nose lines meet; x along the long cushion (0..L), y along the short cushion
  (0..W), z up, z = 0 on the cloth. The playing area is [0, L] x [0, W], L = 2.15 m,
  W = 1.02 m. Pockets: C0 (0, 0), C1 (L, 0), C2 (L, W), C3 (0, W), S-near (y = 0),
  S-far (y = W).
Ball centres are at z = R (R = 25.4 mm for the object balls, 23.8 mm for the cue ball),
  not on the cloth: the image -> table mapping uses the homography of that plane,
      H_z = K [r1  r2  z r3 + t],
  with K from the calibration and (R, t) the table pose.
Time: seconds from the start of the video; frames are 60 fps frame indices.
pooltool's frame: (x_pt, y_pt) = (W - y, x) (simulation.to_pooltool / from_pooltool).

7. THIRD-PARTY DATA AND SOFTWARE
--------------------------------
Physics engine: pooltool 0.6.0 (https://github.com/ekiefl/pooltool).
The ball CNN was first trained on three public datasets from Roboflow Universe, all under
the Creative Commons Attribution 4.0 licence (https://creativecommons.org/licenses/by/4.0/):
  Billiard Pool (ipool), version 6
      https://universe.roboflow.com/ipool/billiard-pool
  Pool Ball V4 (Leonardo Wijaya), version 4
      https://universe.roboflow.com/leonardo-wijaya-bdcih/pool-ball-v4/dataset/4
  billiard balls 2 (Ball Vision), version 1
      https://universe.roboflow.com/ball-vision/billiard-balls-2/dataset/1
Their images are not in this repository; training/README.txt says how to download them and
how many images of each were used. All other data (videos, labels, colour samples) are ours.
