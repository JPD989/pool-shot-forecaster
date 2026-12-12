"""pool.pipeline on synthetic data: the window logic of FastDetector (with a stand-in for the colour detector),
the window helpers of pool.detection, and the bookkeeping of the pipeline (detection table, shots, inputs)."""
import cv2
import numpy as np
import pandas as pd
import pytest

from pool import detection as det
from pool import pipeline as pl
from pool.types import Detection

W, H, R = 480, 320, 8                       # synthetic frame size and ball radius (px)


class World:
    """Balls (u, v) per frame, drawn as bright discs on a dark cloth; `hidden` = (frame, index) pairs the stand-in
    detector does not report (a ball the real detector misses, the image being unchanged)."""

    def __init__(self, paths, hidden=(), hand=None):
        self.paths, self.hidden, self.hand = paths, set(hidden), hand     # hand(f) -> box drawn, colour flickering

    def balls(self, f):
        return [(i, p(f)) for i, p in enumerate(self.paths) if p(f) is not None]

    def image(self, f):
        img = np.full((H, W, 3), (120, 60, 20), np.uint8)
        if self.hand is not None and self.hand(f) is not None:
            a, b, c, d = self.hand(f)
            cv2.rectangle(img, (a, b), (c, d), (90, 140, 200) if f % 2 else (40, 80, 120), -1)
        for _, (u, v) in self.balls(f):
            cv2.circle(img, (int(round(u)), int(round(v))), R, (60, 60, 230), -1)
        return img


@pytest.fixture
def fake_detector(monkeypatch):
    """Replace the colour detector by the truth of a World: a full search returns every ball; a window search the
    balls whose centre is inside a window. Counts the calls."""
    state = dict(world=None, calls=[])

    def detect(img, cam, pose, model, R_obj, R_cue, frame=0, t=float("nan"), empty=None, G=None, region=None,
               windows=None, cloth=None, lut=None):
        world = state["world"]
        state["calls"].append("window" if windows is not None else "full")
        out = []
        for i, (u, v) in world.balls(frame):
            if (frame, i) in world.hidden:
                continue
            if windows is not None and not any(a <= u < c and b <= v < d for a, b, c, d in windows):
                continue
            out.append(Detection(frame, t, "red", u, v, R, 1.0))
        return out, [], {"cloth": np.zeros((8, 3))}

    full = np.ones((H, W), bool)
    monkeypatch.setattr(det, "detect", detect)
    monkeypatch.setattr(det, "search_region", lambda cam, pose, R_obj, shape: det.SearchRegion(
        np.array([[0, 0], [W, 0], [W, H], [0, H]], float), (0, 0, W, H), full, full))
    monkeypatch.setattr(det, "cloth_shades", lambda img, region: np.zeros((8, 3)))
    monkeypatch.setattr(det, "expected_radius", lambda uv, cam, pose, r: np.full(len(uv), float(R)))
    return state


def run(state, world, frames, **params):
    state["world"] = world
    fd = pl.FastDetector(None, None, None, 0.025, 0.024, (H, W, 3), pl.FastParams(**params))
    found = {}
    for f in frames:
        found[f] = sorted((round(d.u, 6), round(d.v, 6)) for d in fd(world.image(f), f, f / 60))
    return fd, found


def searches(fd) -> dict:
    """Number of window and full searches (fd.stats also counts the window pixels)."""
    return {k: v for k, v in fd.stats.items() if k == "window" or k.startswith("full")}


def truth(world, frames):
    return {f: sorted((round(u, 6), round(v, 6)) for i, (u, v) in world.balls(f) if (f, i) not in world.hidden)
            for f in frames}


def test_rolling_and_resting_balls_are_followed_by_windows_only(fake_detector):
    world = World([lambda f: (60 + 3.0 * f, 100 + 1.0 * f), lambda f: (300.0, 200.0)])
    fd, found = run(fake_detector, world, range(45))
    assert found == truth(world, range(45))
    assert searches(fd) == {"full: warm-up": 5, "full: periodic": 1, "window": 39}   # frames 0-4 and 34


def test_struck_ball_is_found_on_the_frame_it_leaves_its_window(fake_detector):
    """At rest until frame 10, then 40 px per frame (~4.5 m/s at 4K scale): never a frame without it."""
    world = World([lambda f: (100.0 + 40 * max(0, f - 10), 160.0)])
    fd, found = run(fake_detector, world, range(18))
    assert found == truth(world, range(18))


def test_missed_resting_ball_does_not_trigger_full_searches(fake_detector):
    """A ball at rest that the detector misses on every other frame (touching balls) and an unchanged image."""
    world = World([lambda f: (200.0, 150.0), lambda f: (200.0 + 2 * R, 150.0)],
                  hidden={(f, 1) for f in range(1, 29, 2)})
    fd, found = run(fake_detector, world, range(29))
    assert found == truth(world, range(29))
    assert fd.stats["full: warm-up"] == 5 and fd.stats["window"] == 24


def test_new_ball_is_found_through_the_change_windows(fake_detector):
    """A ball rolled in from outside every window at frame 12 (e.g. reappearing after the detector lost it)."""
    world = World([lambda f: (80.0, 80.0), lambda f: None if f < 12 else (400.0 - 5 * (f - 12), 260.0)])
    fd, found = run(fake_detector, world, range(25))
    assert found == truth(world, range(25))
    assert sum(searches(fd).values()) == 25 and fd.stats["full: periodic"] == 0


def test_ball_struck_next_to_the_cue_after_being_hidden(fake_detector):
    """The player's cue (a large changing blob: no change window) hides a resting ball from the detector on frames
    6-11, then the ball is struck at frame 12 and rolls away at 15 px per frame next to the cue."""
    world = World([lambda f: (240.0 + 15 * max(0, f - 12), 160.0), lambda f: (60.0, 280.0)],
                  hidden={(f, 0) for f in range(6, 12)}, hand=lambda f: (120, 100, 226, 220) if f >= 5 else None)
    fd, found = run(fake_detector, world, range(25))
    assert found == truth(world, range(25))


def test_exact_mode_is_a_full_search_on_every_frame(fake_detector):
    world = World([lambda f: (60 + 3.0 * f, 100.0)])
    fd, found = run(fake_detector, world, range(10), full_every=1)
    assert found == truth(world, range(10)) and fake_detector["calls"] == ["full"] * 10


def test_merge_boxes_gives_disjoint_tiles():
    tiles = det.merge_boxes([(0, 0, 10, 10), (5, 5, 20, 20), (30, 30, 40, 40), (18, 0, 32, 4)])
    assert sorted(tiles) == [(0, 0, 32, 20), (30, 30, 40, 40)]
    for i, a in enumerate(tiles):
        for b in tiles[i + 1:]:
            assert not (a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3])


def test_detections_table_keeps_a_frame_decoded_twice_once():
    rows = [dict(frame=9, t=0.15, cls="red", u=1.0, v=2.0, r_px=8.0, score=0.9, x=0.1, y=0.2, G_inliers=50),
            dict(frame=10, t=0.15, cls="red", u=1.0, v=2.0, r_px=8.0, score=0.9, x=0.1, y=0.2, G_inliers=50),
            dict(frame=10, t=0.1667, cls="cue", u=5.0, v=6.0, r_px=8.0, score=0.7, x=0.3, y=0.4, G_inliers=50)]
    table = pl.detections_table(rows)
    assert list(table.frame) == [9, 10] and list(table.cls) == ["red", "cue"]


def test_unknown_session_fails_clearly(tmp_path):
    video = tmp_path / "not_a_session" / "shot_001.mp4"
    with pytest.raises(pl.PipelineError, match="sessions.csv"):
        pl.require_session(video)


def test_missing_pose_without_empty_video_fails_clearly(tmp_path):
    with pytest.raises(pl.PipelineError, match="--empty"):
        pl.ensure_pose(tmp_path / "pose.json", None, tmp_path / "camera.json", empty=None)


def test_forecast_summary_rule():
    class Rec:
        def __init__(self, start, final):
            self.start, self.final = start, final
    recs = {0: Rec({1: np.array([0.0, 0.0]), 2: np.array([1.0, 0.0])}, {1: np.array([0.5, 0.0]), 2: np.array([1.0, 0.0])}),
            3: Rec({1: np.array([0.0, 0.0])}, {1: np.array([0.0, 0.3])})}
    fc = pd.DataFrame([dict(method="strike", shot=0, n_frames=8, track=1, moved=True, error_m=0.10),
                       dict(method="strike", shot=0, n_frames=8, track=2, moved=False, error_m=0.50),
                       dict(method="strike", shot=3, n_frames=8, track=1, moved=True, error_m=0.30)])
    s = pl.forecast_summary(fc, recs)
    assert s.loc[8, "A: from the strike"] == pytest.approx(20.0)            # median of 10 and 30 cm
    assert s.loc[8, "shots"] == 2
    assert s.loc[8, "baseline nothing moves"] == pytest.approx(40.0)        # mean of 50 and 30 cm


def test_scored_when_the_struck_track_has_no_start_position():
    """A struck track without detections before the strike is not in rec.final: not scored, and no KeyError."""
    import pandas as pd
    from pool.tracking import ShotRecord
    rec = ShotRecord(t_strike=1.0, struck=7, t_rest=4.0, start={1: np.zeros(2)}, final={1: np.zeros(2)},
                     first_hit=np.nan, tracks=pd.DataFrame())
    assert not pl.scored(rec)


def test_shade_lut_gives_exactly_the_kd_tree_distances():
    """detection.ShadeLUT (exact lookup of the nearest shade per class) against classify_lab's KD-trees, on random
    shades and random Lab pixels, including pixels outside the table's grid."""
    rng = np.random.default_rng(0)
    centres = np.column_stack([rng.uniform(10, 90, 120), rng.uniform(-60, 60, 120), rng.uniform(-60, 60, 120)])
    model = det.ColourModel(centres, np.repeat(np.arange(5), 24), [])
    lab = np.column_stack([rng.uniform(-5, 105, 200000), rng.uniform(-140, 140, 200000),
                           rng.uniform(-140, 140, 200000)]).astype(np.float32)
    expected = det.classify_lab(lab.reshape(-1, 1, 3), model)[1].reshape(-1, 5)
    assert np.array_equal(det.class_distances(lab, model, det.shade_lut(model)), expected)


def test_last_boxes_only_on_frames_where_the_cnn_saw_the_whole_crop(fake_detector):
    """FastDetector.last_boxes (read by pool.fusion): the CNN boxes of the whole search crop on the frames where
    the CNN ran on it (start, warm-up, periodic), None on every other frame (window searches)."""
    world = World([lambda f: (60 + 3.0 * f, 100.0), lambda f: (300.0, 200.0)])
    fake_detector["world"] = world
    crops = []

    def cnn(img, box):
        crops.append(tuple(box))
        return np.array([[u - R, v - R, u + R, v + R, 0.9] for _, (u, v) in world.balls(len(crops))])

    fd = pl.FastDetector(None, None, None, 0.025, 0.024, (H, W, 3), pl.FastParams(), cnn=cnn)
    seen = []
    for f in range(40):
        crops.clear()
        fd(world.image(f), f, f / 60)
        whole = (0, 0, W, H) in crops
        assert (fd.last_boxes is not None) == whole, f
        if whole:
            assert fd.last_boxes.shape == (2, 5)
        seen.append(whole)
    assert seen[:5] == [True] * 5 and 5 < sum(seen) < 40          # start + warm-up, then periodic
