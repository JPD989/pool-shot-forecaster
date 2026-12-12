Demo data pack
==============
A small extract of the project's data, so that the notebooks and the last three pipeline
stages run without the raw videos (which are not in the repository). About 10 MB.

Frame numbers are those of the frame readers pool.io.read_frame / iter_frames (frame 0 =
the first frame of the video, rotation of the session applied). Videos are named as in
data/sessions.csv: data/raw/<raw folder>/<recording>.mp4.

frames/  (JPEG, quality 95, 3840 x 2160, upright)
  The JPEG files are RECOMPRESSED copies of raw 4K video frames: numbers measured on them
  can differ slightly from those measured on the raw frames.

  tripod_2026-11-10_empty_f0.jpg
      session 2026-11-10_redyellow_tripod, recording 20261110_124557_4, frame 0: the empty
      table (notebook 1: cushion lines and pose).
  tripod_2026-11-10_layout_f520.jpg
      same session, recording 20261110_124557_2, frame 520: a still layout of 7 balls whose
      positions were measured with a tape (data/labels/
      2026-11-10_redyellow_tripod_20261110_124557_2_tape.json; notebook 1: accuracy).
  validation_shot_002_f2084.jpg, _f2184.jpg, _f2330.jpg
      session 2026-12-02_redyellow_tripod, recording shot_002 (the validation video),
      frames 2084, 2184 and 2330 (t = 34.93, 36.60 and 39.03 s): just before the strike of
      shot 0 (35.60 s), during it, and with every ball at rest (notebook 2: detection).
      Everything outside the table and its rails is blacked out (a person stands next to
      the table in the original frames).

validation_run/
  The cached detections of the validation video, as written by the pipeline's detect
  stage, gzip-compressed (pool.pipeline reads shot_<span>_table_xy.csv.gz when the plain
  .csv is absent), and the activity segments. Made by

      python scripts/run_pipeline.py data/raw/2-12-2026/shot_002.mp4 ^
          --pose data/calib/2026-12-02_redyellow_tripod_shot_002_pose.json ^
          --camera data/calib/2026-11-06_redyellow_handheld_camera.json

  (all stages, CNN weights in place, so every detection carries a ball_score), files
  copied unchanged apart from the compression:
    activity_segments.csv              4 segments of the video where something moves
    shot_f78-18529_table_xy.csv.gz     detections of frames 78-18529 (one row per ball and
    shot_f18606-22951_table_xy.csv.gz  frame: frame, t, cls, u, v, r_px, score, x, y,
    shot_f23088-24799_table_xy.csv.gz  G_inliers, ball_score; x, y in table metres at the
    shot_f25182-25294_table_xy.csv.gz  ball-centre height)
  Copied to outputs/2026-12-02_redyellow_tripod/shot_002/, they let
  run_pipeline.py --stages track,shots,forecast rerun the validation without the video
  (README.txt, section 4.1).

results/<validation | match>/
  The result tables of the two final runs (validation video and the held-out match):
    shots.csv                          one row per strike (complete / scored)
    forecast_vs_frames.csv             one row per method, shot, N and ball: final-position
                                       error
    forecast_vs_frames_summary.csv     per N: median over scored shots of the mean error of
                                       the balls that moved (cm), and the baseline "nothing
                                       moves": the mean distance travelled by all the balls
                                       that moved (66.0 cm on the validation video, 61.0 cm
                                       on the match; the report takes the median over shots
                                       instead, 61.2 and 58.6 cm)
    forecast_vs_events.csv             error 0.1-0.2 s after each ball's k-th event
    forecast_vs_events_summary.csv     its median per method, N and k
  Made by the pipeline's last three stages on the cached detections (the detect stage had
  been run before, with all stages):

    validation:
      python scripts/run_pipeline.py data/raw/2-12-2026/shot_002.mp4 ^
          --pose data/calib/2026-12-02_redyellow_tripod_shot_002_pose.json ^
          --camera data/calib/2026-11-06_redyellow_handheld_camera.json ^
          --stages track,shots,forecast

    match:
      python scripts/run_pipeline.py data/raw/2026-11-27_full_match_tripod/20261127_135716.mp4 ^
          --pose data/calib/2026-11-27_redyellow_tripod_20261127_135716_pose.json ^
          --camera data/calib/2026-11-06_redyellow_handheld_camera.json ^
          --stages track,shots,forecast

  The match's detections were made by the same command with all stages and --hybrid.
  With the code of this repository these commands reproduce the shipped tables: shots.csv
  byte for byte, the forecast tables identical apart from the `seconds` column (the
  computing time of each forecast).
