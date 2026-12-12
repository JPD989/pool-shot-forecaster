"""Pocket events in the tracker and the shot outcome (src/pool/tracking.py). Synthetic detections only."""
import numpy as np
import pandas as pd

from pool import tracking as tk
from pool.table import make_pockets

L, W, R = 2.15, 1.02, 0.0254
FPS = 60.0
POCKETS = make_pockets(L, W, 0.1287, 0.1510)      # pooltool's standard pockets


def detections(balls, t_end, noise=0.001, seed=0):
    """Detection table of balls moving at constant velocity. balls = list of (cls, xy0, v, t_strike, t_vanish):
    at rest at xy0 until t_strike, then moving at v; not detected after t_vanish."""
    rng = np.random.default_rng(seed)
    rows = []
    for frame in range(int(t_end * FPS)):
        t = frame / FPS
        for cls, xy0, v, t_strike, t_vanish in balls:
            if t > t_vanish:
                continue
            xy = np.asarray(xy0, float) + np.asarray(v, float) * max(0.0, t - t_strike)
            x, y = xy + rng.normal(0, noise, 2)
            rows.append(dict(frame=frame, t=t, cls=cls, x=x, y=y, score=1.0))
    return pd.DataFrame(rows)


def run(dets, pockets=POCKETS):
    tracks, _ = tk.track_detections(dets)
    ball_tracks = tracks[tracks.track.isin(tk.select_ball_tracks(tracks, min_duration=1.0))]
    events = tk.find_events(ball_tracks, L, W, R, pockets=pockets)
    return ball_tracks, events


def into_corner_c2(t_vanish):
    """A red rolled from mid-table straight into C2 at 1.5 m/s; it reaches the mouth (~6 cm before the corner)
    after about (dist - 0.06) / 1.5 s."""
    start = np.array([1.2, 0.5])
    d = np.array([L, W]) - start
    v = 1.5 * d / np.linalg.norm(d)
    return ("red", start, v, 1.0, 1.0 + (np.linalg.norm(d) - 0.08) / 1.5)


def test_ball_into_a_corner_is_a_pocket_event_and_the_shot_is_complete():
    resting = ("yellow", (0.5, 0.3), (0, 0), np.inf, np.inf)
    dets = detections([into_corner_c2(None), resting], t_end=3.5)
    ball_tracks, events = run(dets)
    pots = events[events.kind == "pocket"]
    assert len(pots) == 1 and pots.detail.iloc[0] == "C2" and pots.cls.iloc[0] == "red"
    assert pots.speed_before.iloc[0] > 1.0
    shots = tk.split_shots(ball_tracks, events)
    assert len(shots) == 1
    s = shots[0]
    red = int(pots.track.iloc[0])
    assert s.complete and s.scorable
    assert s.pocketed == {red: "C2"} and s.lost == []
    assert s.final[red] is None


def test_ball_vanishing_mid_table_is_lost_not_pocketed():
    vanishes = ("red", (0.6, 0.5), (1.2, 0.1), 1.0, 1.6)        # disappears near (1.32, 0.56)
    resting = ("yellow", (0.5, 0.3), (0, 0), np.inf, np.inf)
    ball_tracks, events = run(detections([vanishes, resting], t_end=3.5))
    assert not (events.kind == "pocket").any()
    s = tk.split_shots(ball_tracks, events)[0]
    assert s.pocketed == {} and len(s.lost) == 1 and not s.scorable


def test_track_ending_with_the_data_is_not_a_pocket():
    """The ball reaches the C2 mouth exactly when the data stop: we do not know what happened."""
    ball = into_corner_c2(None)
    t_end = ball[4] + 0.5 / FPS
    ball_tracks, events = run(detections([ball, ("yellow", (0.5, 0.3), (0, 0), np.inf, np.inf)], t_end=t_end))
    assert not (events.kind == "pocket").any()


def test_ball_found_again_is_not_a_pocket():
    """Lost at the C2 mouth for longer than the tracker waits, then seen again just outside it: same ball."""
    ball = into_corner_c2(None)
    again = ("red", np.array([L - 0.15, W - 0.12]), (0, 0), np.inf, np.inf)
    dets = detections([ball, ("yellow", (0.5, 0.3), (0, 0), np.inf, np.inf)], t_end=5.0)
    later = detections([again], t_end=5.0)
    later = later[later.t > ball[4] + 1.5]
    ball_tracks, events = run(pd.concat([dets, later]).sort_values(["frame"]).reset_index(drop=True))
    assert not (events.kind == "pocket").any()


def test_without_pockets_nothing_changes():
    dets = detections([into_corner_c2(None), ("yellow", (0.5, 0.3), (0, 0), np.inf, np.inf)], t_end=3.5)
    tracks, _ = tk.track_detections(dets)
    ball_tracks = tracks[tracks.track.isin(tk.select_ball_tracks(tracks, min_duration=1.0))]
    plain = tk.find_events(ball_tracks, L, W, R)
    with_pockets = tk.find_events(ball_tracks, L, W, R, pockets=POCKETS)
    assert not (plain.kind == "pocket").any()
    pd.testing.assert_frame_equal(plain, with_pockets[with_pockets.kind != "pocket"].reset_index(drop=True))
    s = tk.split_shots(ball_tracks, plain)[0]
    assert s.complete and s.pocketed == {} and len(s.lost) == 1     # without pockets the potted ball is "lost"
