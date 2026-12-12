"""scripts/overlay_forecast.py and the pieces it relies on: the shot list checked against shots.csv, the forecast
cache, frame labels from timestamps after a seek (pipeline.frames_by_time), the top-view balls kept at rest after
their tracks end. Synthetic data only (a tiny generated video for the seek)."""
import importlib
import sys
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from pool import overlay as ov
from pool import pipeline as pl
from pool import simulation as sim

from test_overlay import R_CUE, R_OBJ, expected_px, overhead

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
of = importlib.import_module("overlay_forecast")


# ---- shot list vs shots.csv ---------------------------------------------------------------------

def test_compare_shot_lists():
    run = pd.DataFrame({"t_strike": [10.0, 20.0, 30.0], "struck": ["cue", "cue", "red"],
                        "scored": [True, False, True]})
    assert of.compare_shot_lists(run.copy(), run) == []
    shifted = run.copy()
    shifted.loc[1, "t_strike"] = 20.5
    assert "shot 1: strike" in of.compare_shot_lists(shifted, run)[0]
    other = run.copy()
    other.loc[2, "struck"] = "yellow"
    assert "struck" in of.compare_shot_lists(other, run)[0]
    unknown = run.copy()
    unknown.loc[2, "struck"] = "?"                       # shots.csv's fallback for a shot without tracks
    assert of.compare_shot_lists(unknown, run) == []
    assert "2 shots rebuilt, 3 in shots.csv" in of.compare_shot_lists(run.iloc[:2], run)[0]
    sc = run.copy()
    sc.loc[0, "scored"] = False
    assert "scored" in of.compare_shot_lists(sc, run)[0]


def test_a_cache_is_reused_only_with_the_same_physics_and_strike():
    d = {"version": of.CACHE_VERSION, "t_strike": 102.4, "physics": asdict(sim.Physics())}
    assert of.cache_matches(d, 102.4)
    assert not of.cache_matches(d, 103.0)
    assert not of.cache_matches({**d, "physics": {**d["physics"], "u_r": 0.02}}, 102.4)
    assert not of.cache_matches({**d, "version": of.CACHE_VERSION + 1}, 102.4)


def test_active_forecast_is_the_latest_available():
    fs = {8: "N8", 32: "N32", 96: "N96"}
    assert of.active(fs, 0.1, None) is None                    # before 8 frames
    assert of.active(fs, 8 / 60, None) == "N8"
    assert of.active(fs, 1.0, None) == "N32"
    assert of.active(fs, 1.0, 8) == "N8" and of.active(fs, 0.1, 8) is None


# ---- frame labels from timestamps ---------------------------------------------------------------

def test_label_of_time():
    frames = np.array([10, 11, 13, 14])                  # 12 was never labelled
    times = np.array([0.1000, 0.1167, 0.1500, 0.1667])
    assert pl.label_of_time(0.1167, frames, times) == 11
    assert pl.label_of_time(0.1505, frames, times) == 13
    assert pl.label_of_time(0.1333, frames, times) is None
    assert pl.label_of_time(5.0, frames, times) is None
    assert pl.label_of_time(0.1, np.array([], int), np.array([])) is None


def _make_video(path: Path, n: int = 240, fps: float = 60.0) -> None:
    """A small landscape video whose frame i shows the number i in its pixel values (i % 256, i // 256)."""
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 48))
    for i in range(n):
        img = np.zeros((48, 64, 3), np.uint8)
        img[:, :, 0] = i % 256
        img[:, :, 1] = (i // 256) * 40
        img[:, :, 2] = 128
        w.write(img)
    w.release()


def _decoded(path: Path):
    """(timestamp, image) of every frame, read in order."""
    cap = cv2.VideoCapture(str(path))
    out = []
    while cap.grab():
        out.append((cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0, cap.retrieve()[1]))
    return out


def test_frames_by_time_labels_follow_the_run_not_the_count(tmp_path):
    video = tmp_path / "clip.mp4"
    _make_video(video)
    dec = _decoded(video)
    if len(dec) < 200:
        pytest.skip("no mp4v encoder/decoder here")
    # the run's labels: in-order count, but with 3 labels skipped after frame 100 (as when the in-order reader
    # counts frames it cannot decode): image i has label i for i <= 100 and i + 3 after
    labels = np.array([i if i <= 100 else i + 3 for i in range(len(dec))])
    times = np.array([t for t, _ in dec])
    got = list(pl.frames_by_time(video, 150, 160, labels, times, back=30))
    assert [f for f, _, _ in got] == list(range(150, 160))
    for f, t, img in got:
        i = int(np.flatnonzero(labels == f)[0])
        assert abs(t - times[i]) < 1e-6
        assert np.array_equal(img, dec[i][1])         # the very image the run labelled f
    # a start before the gap, read across it: labels jump 100 -> 104, no frame is invented or lost
    got = [f for f, _, _ in pl.frames_by_time(video, 98, 106, labels, times, back=30)]
    assert got == [98, 99, 100, 104, 105]
    # step: every other label from the start
    got = [f for f, _, _ in pl.frames_by_time(video, 120, 130, labels, times, step=2, back=30)]
    assert got == [120, 122, 124, 126, 128]


def test_run_frame_times_reads_tracks_and_compressed_detections(tmp_path):
    pd.DataFrame({"frame": [5, 6, 6], "t": [0.10, 0.12, 0.12], "track": [1, 1, 2]}).to_csv(
        tmp_path / "shot_f0-10_tracks.csv", index=False)
    pd.DataFrame({"frame": [7], "t": [0.13], "x": [1.0]}).to_csv(tmp_path / "shot_f0-10_table_xy.csv.gz", index=False)
    (tmp_path / "shot_f20-30_tracks.csv").write_text("\n")             # empty segment
    frames, times = pl.run_frame_times(tmp_path)
    assert list(frames) == [5, 6, 7] and np.allclose(times, [0.10, 0.12, 0.13])


# ---- top-view balls stay at rest after their tracks end -----------------------------------------

def test_draw_balls_keeps_resting_balls_after_the_tracks_end():
    cam, pose, f = overhead()
    img = np.zeros((1080, 1920, 3), np.uint8)
    tracks = pd.DataFrame({"track": [1] * 10 + [2] * 10, "frame": list(range(10)) * 2,
                           "x": [1.0] * 10 + [0.5] * 10, "y": [0.5] * 10 + [0.3] * 10,
                           "cls": ["red"] * 10 + ["yellow"] * 10})
    late = 9 + 31                                        # more than max_age = 30 frames after the last rows
    assert not ov.draw_balls(img, tracks, late, cam, pose, R_OBJ, R_CUE).any()        # without `rest`: gone
    out = ov.draw_balls(img, tracks, late, cam, pose, R_OBJ, R_CUE, rest={1: (1.0, 0.5), 2: None})
    u, v = np.round(expected_px((1.0, 0.5), R_OBJ, f)[0]).astype(int)
    assert out[v, u, 2] > 200                            # the red ball is still drawn at its rest position
    u2, v2 = np.round(expected_px((0.5, 0.3), R_OBJ, f)[0]).astype(int)
    assert not out[v2 - 3:v2 + 4, u2 - 3:u2 + 4].any()   # the pocketed one (None) stays gone
    # while the tracks are alive, `rest` changes nothing
    assert np.array_equal(ov.draw_balls(img, tracks, 5, cam, pose, R_OBJ, R_CUE, rest={1: (2.0, 0.9)}),
                          ov.draw_balls(img, tracks, 5, cam, pose, R_OBJ, R_CUE))


# ---- cropping -----------------------------------------------------------------------------------

def test_crop_camera_and_crop_G_draw_at_the_same_place_in_the_crop():
    cam, pose, _ = overhead()
    G = np.array([[1.001, 0.002, 4.0], [-0.001, 0.999, -2.0], [1e-7, 0, 1]])
    xy = np.array([[0.4, 0.3], [1.7, 0.8]])
    x0, y0 = 300, 120
    full = ov.project(xy, cam, pose, R_OBJ, G)
    crop = ov.project(xy, of.crop_camera(cam, x0, y0), pose, R_OBJ, of.crop_G(G, x0, y0))
    assert np.allclose(crop, full - [x0, y0], atol=1e-9)
    box = of.table_crop(cam, pose, (1080, 1920), 16 / 9)
    assert box[0] >= 0 and box[1] >= 0 and box[2] <= 1920 and box[3] <= 1080
    assert (box[2] - box[0]) / (box[3] - box[1]) == pytest.approx(16 / 9, abs=0.01)
