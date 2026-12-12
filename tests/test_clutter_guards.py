"""Clutter guards of the tracker (tracking module docstring, section 5): score_floor, one_cue, class_gate,
guard_uncertain, rest_priority. Synthetic detections only; each test reproduces a case of shot_002
(validation video of session 2026-12-02_redyellow_tripod)."""
import numpy as np
import pandas as pd

from pool import tracking as tk
from pool.table import make_pockets

L, W, R = 2.15, 1.02, 0.0254
FPS = 60.0
POCKETS = make_pockets(L, W, 0.1287, 0.1510)      # pooltool's standard pockets
CENTRES = tuple(tuple(map(float, p.centre)) for p in POCKETS)


def row(f, cls, x, y, score=0.6):
    return dict(frame=f, t=f / FPS, cls=cls, x=x, y=y, score=score)


def anchor(n):
    """A black at rest far away on every frame: the video goes on when the other balls have no detection."""
    return [row(f, "black", 1.8, 0.2) for f in range(n)]


def cue_rows(tracks):
    return tracks[tracks.cls == "cue"]


# ---------------------------------------------------------------- one cue ball per frame (+ score floor)

def test_one_cue_ignores_a_higher_scoring_distractor_far_from_the_track():
    """The cue ball rests at (0.5, 0.5) (score 0.5); from frame 30 a 'cue' that looks better (score 0.7) sits
    30 cm away (a hand). One cue ball: the distractor is never kept, the real ball keeps every detection."""
    rows = anchor(120) + [row(f, "cue", 0.5, 0.5, 0.5) for f in range(120)]
    rows += [row(f, "cue", 0.8, 0.5, 0.7) for f in range(30, 120)]
    dets = pd.DataFrame(rows)
    off, _ = tk.track_detections(dets)
    assert cue_rows(off).track.nunique() == 2                          # without: a second cue track
    on, jumps = tk.track_detections(dets, tk.TrackerParams(one_cue=True))
    cue = cue_rows(on)
    assert cue.track.nunique() == 1 and cue.detected.all() and len(jumps) == 0
    assert np.hypot(cue.x - 0.5, cue.y - 0.5).max() < 1e-6


def test_one_cue_still_follows_a_real_strike():
    """Struck at 2 m/s while the distractor stays: the moving ball is kept (inside the reach, near the
    prediction once moving), the distractor is not."""
    rows = anchor(120) + [row(f, "cue", 0.5, 0.5, 0.5) for f in range(60)]
    rows += [row(f, "cue", 0.5 + 2.0 * (f - 59) / FPS, 0.5, 0.5) for f in range(60, 120)]
    rows += [row(f, "cue", 0.5, 0.8, 0.7) for f in range(30, 120)]
    on, _ = tk.track_detections(pd.DataFrame(rows), tk.TrackerParams(one_cue=True))
    cue = cue_rows(on)
    assert cue.track.nunique() == 1
    last = cue[cue.frame == 119].iloc[0]
    assert abs(last.x - (0.5 + 2.0 * 60 / FPS)) < 0.01 and abs(last.y - 0.5) < 0.01


def test_one_cue_jump_onto_the_struck_ball_read_yellow():
    """shot_002, 302.37 s: struck at 2.8 m/s, the white ball is read 'yellow' on its first two (blurred) frames.
    Without the option the moving ball starts a new track; with one_cue the cue track jumps onto it and goes on.
    A real yellow ball elsewhere keeps its own track."""
    rows = anchor(120) + [row(f, "yellow", 0.6, 0.13) for f in range(120)]
    rows += [row(f, "cue", 1.58, 0.85) for f in range(60)]
    for f in range(60, 120):
        x = 1.58 - 2.8 * (f - 59) / FPS
        rows.append(row(f, "yellow" if f < 62 else "cue", x, 0.85))
    dets = pd.DataFrame(rows)
    off, _ = tk.track_detections(dets)
    on, _ = tk.track_detections(dets, tk.TrackerParams(one_cue=True))
    first = lambda tr: tr[(tr.frame == 0) & (np.abs(tr.x - 1.58) < 1e-6)].track.iloc[0]
    assert off[off.track == first(off)].frame.max() < 70                 # the resting track loses the ball
    cue = on[on.track == first(on)]
    assert cue.frame.max() == 119 and abs(cue[cue.frame == 119].x.iloc[0] - (1.58 - 2.8 * 60 / FPS)) < 0.01
    yel = on[(on.cls == "yellow")]
    assert np.hypot(yel.x - 0.6, yel.y - 0.13).max() < 1e-3


def test_hand_only_frames_while_the_ball_is_hidden():
    """The ball at rest is hidden by the hand for 5 frames, while the hand is a low-score 'cue' 15 cm away
    (score 0.36, the typical hand). Without guards the track jumps onto the hand; with the score floor the hand
    is not a detection at all and the ball stays where it is."""
    rows = anchor(120) + [row(f, "cue", 0.5, 0.5, 0.55) for f in range(120) if not 60 <= f < 65]
    rows += [row(f, "cue", 0.65, 0.5, 0.36) for f in range(60, 65)]
    dets = pd.DataFrame(rows)
    _, j_off = tk.track_detections(dets)
    assert len(j_off) > 0
    on, j_on = tk.track_detections(dets, tk.TrackerParams(score_floor=dict(tk.SCORE_FLOORS), one_cue=True))
    cue = cue_rows(on)
    assert len(j_on) == 0 and cue.track.nunique() == 1
    assert np.hypot(cue.x - 0.5, cue.y - 0.5).max() < 1e-6


def test_floor_supported_keeps_a_resting_ball_at_the_cushion_and_drops_the_hand():
    """clip `_3`, 7.43 s: a yellow rests against the near cushion, its outline partly hidden (scores 0.36-0.50,
    half below the 0.42 floor). From frame 40 the hand is a weak 'yellow' 12 cm away. Plain floor: the ball loses
    half its detections. floor_supported: the ball keeps all of them (its own confident track supports them), the
    hand's are dropped (nothing supports them: no track is born there)."""
    rng = np.random.default_rng(0)
    rows = anchor(120) + [row(f, "yellow", 0.32, R + 0.002, s) for f, s in enumerate(rng.uniform(0.36, 0.50, 120))]
    rows += [row(f, "yellow", 0.44, 0.06, 0.37) for f in range(40, 120)]
    dets = pd.DataFrame(rows)
    floors = dict(tk.SCORE_FLOORS)
    plain, _ = tk.track_detections(dets, tk.TrackerParams(score_floor=floors))
    sup, _ = tk.track_detections(dets, tk.TrackerParams(score_floor=floors, floor_supported=True))
    ball = lambda tr: tr[(tr.cls == "yellow") & (np.abs(tr.x - 0.32) < 0.01)]
    assert ball(plain).detected.mean() < 0.8
    b = ball(sup)
    assert b.track.nunique() == 1 and b[b.frame >= 10].detected.all()
    assert not (np.hypot(sup.x_det - 0.44, sup.y_det - 0.06) < 0.01).any()
    assert sup[sup.cls == "yellow"].track.nunique() == 1


# ---------------------------------------------------------------- a restarted track does not steal a red

def stolen_red():
    """shot_002 frame 8167: the cue track jumps onto one lonely detection (restart: unknown velocity, gate
    ~0.5 m two frames later) next to a resting red whose circle fit flips by +-4 mm (its own d^2 ~ 4-8)."""
    rows = anchor(100)
    rows += [row(f, "red", 0.85 + (0.004 if f % 2 else -0.004), 0.5) for f in range(100)]
    rows += [row(f, "cue", 0.40, 0.5) for f in range(50)]
    rows += [row(52, "cue", 0.75, 0.5)]                                # the lonely detection: a jump
    return pd.DataFrame(rows)


def cue_took_red(tracks):
    c = cue_rows(tracks)
    c = c[c.detected]
    return int((np.hypot(c.x_det - 0.85, c.y_det - 0.5) < 0.01).sum())


def test_restarted_cue_track_steals_the_red_without_guards():
    off, _ = tk.track_detections(stolen_red())
    assert cue_took_red(off) > 0


def test_class_gate_keeps_the_red_with_the_red():
    on, _ = tk.track_detections(stolen_red(), tk.TrackerParams(class_gate=True))
    assert cue_took_red(on) == 0
    red = on[on.cls == "red"]
    assert red.track.nunique() == 1 and red.detected.all()


def test_guard_uncertain_lets_the_confident_red_choose_first():
    on, _ = tk.track_detections(stolen_red(), tk.TrackerParams(guard_uncertain=True))
    assert cue_took_red(on) == 0
    assert on[on.cls == "red"].detected.all()


def test_class_gate_still_takes_the_cue_ball_read_as_yellow():
    """The white ball is read 'yellow' on one frame in five (warm light): the cue track keeps it."""
    rows = anchor(100) + [row(f, "yellow" if f % 5 == 0 and f > 20 else "cue", 0.5, 0.5) for f in range(100)]
    rows += [row(f, "yellow", 0.56, 0.5) for f in range(100)]           # a real yellow 6 cm away
    on, _ = tk.track_detections(pd.DataFrame(rows), tk.TrackerParams(class_gate=True))
    cue = cue_rows(on)
    assert cue.track.nunique() == 1 and cue.detected.all()
    yel = on[on.cls == "yellow"]
    assert yel.track.nunique() == 1 and yel.detected.all() and np.hypot(yel.x - 0.56, yel.y - 0.5).max() < 1e-3


# ---------------------------------------------------------------- coasting stops at the cushions

def test_coasting_track_stops_at_the_cushion():
    """A ball rolling at 1 m/s towards the far cushion, hidden from y = 0.9 (0.5 s), seen again at rest against
    the cushion: without the guard the prediction runs through the cushion; with it, it stops at W - R."""
    v = 1.0
    rows = anchor(150)
    rows += [row(f, "cue", 0.6, 0.5 + v * f / FPS) for f in range(int(0.4 * FPS) + 1)]
    rows += [row(f, "cue", 0.6, W - R) for f in range(int(0.9 * FPS), 150)]
    dets = pd.DataFrame(rows)
    p = tk.TrackerParams(guard_uncertain=True, table=(L, W, R), pocket_centres=CENTRES)
    off, _ = tk.track_detections(dets)
    on, _ = tk.track_detections(dets, p)
    assert cue_rows(off).y.max() > W + 0.05
    assert cue_rows(on).y.max() <= W - R + 1e-9


def test_pocket_event_unchanged_by_the_cushion_stop():
    """A red rolled into C2 (as tests/test_tracking_pockets.py): the coast goes on in the pocket's mouth, the
    pocket event is the same with and without the guard."""
    start = np.array([1.2, 0.5])
    d = np.array([L, W]) - start
    vel = 1.5 * d / np.linalg.norm(d)
    t_vanish = 1.0 + (np.linalg.norm(d) - 0.08) / 1.5
    rows = []
    for f in range(int(3.5 * FPS)):
        t = f / FPS
        rows.append(row(f, "yellow", 0.5, 0.3, 1.0))
        if t <= t_vanish:
            x, y = start + vel * max(0.0, t - 1.0)
            rows.append(row(f, "red", x, y, 1.0))
    dets = pd.DataFrame(rows)
    out = []
    for prm in (tk.TrackerParams(), tk.TrackerParams(guard_uncertain=True, table=(L, W, R), pocket_centres=CENTRES)):
        tracks, _ = tk.track_detections(dets, prm)
        balls = tracks[tracks.track.isin(tk.select_ball_tracks(tracks, min_duration=1.0))]
        ev = tk.find_events(balls, L, W, R, pockets=POCKETS)
        out.append(ev[ev.kind == "pocket"].reset_index(drop=True))
    assert len(out[0]) == 1 and out[0].detail.iloc[0] == "C2"
    pd.testing.assert_frame_equal(out[0], out[1])


# ---------------------------------------------------------------- a resting ball keeps its place

def flipping_ball_and_hand(n=150, seed=1):
    """shot_002 frames 21530-21590: a cue ball at rest whose circle fit flips between two solutions 6.3 mm
    apart, and a hand-born cue track hopping 10-20 cm away (it jumps on most frames: bloated covariance)."""
    rng = np.random.default_rng(seed)
    rows = anchor(n)
    a, b = np.array([1.795, 0.604]), np.array([1.789, 0.602])
    for f in range(n):
        x, y = a if rng.random() < 0.7 else b
        rows.append(row(f, "cue", x, y, 0.5))
        if f >= 20:
            hx, hy = np.array([1.95, 0.65]) + rng.uniform(-0.06, 0.06, 2)
            rows.append(row(f, "cue", hx, hy, 0.4))
    return pd.DataFrame(rows)


def ball_track(tracks):
    c = cue_rows(tracks)
    first = c[c.frame == 0].track.iloc[0]
    return c[c.track == first]


def test_resting_ball_with_flipping_centre_keeps_its_detections():
    on, _ = tk.track_detections(flipping_ball_and_hand(), tk.TrackerParams(rest_priority=True))
    ball = ball_track(on)
    assert ball.frame.max() == 149 and ball[ball.frame >= 20].detected.all() and not ball.jumped.any()
    assert np.hypot(ball.x - 1.792, ball.y - 0.603).max() < 0.006
    assert ball[ball.frame >= 20].speed.max() < 0.05


def test_rest_priority_does_not_hold_a_struck_ball():
    """Struck at 3 m/s after 1 s at rest: the first moving detections leave the 1.5 cm radius at once and the
    track follows the ball as without the option."""
    rows = anchor(120) + [row(f, "cue", 0.5, 0.5) for f in range(60)]
    rows += [row(f, "cue", 0.5 + 3.0 * (f - 59) / FPS, 0.5) for f in range(60, 120)]
    dets = pd.DataFrame(rows)
    off, j_off = tk.track_detections(dets)
    on, j_on = tk.track_detections(dets, tk.TrackerParams(rest_priority=True))
    assert len(j_on) == len(j_off) == 1
    pd.testing.assert_frame_equal(cue_rows(on).reset_index(drop=True), cue_rows(off).reset_index(drop=True))


def test_flipping_ball_is_at_rest_with_flip_modes_and_a_hand_is_not():
    """split_shots' rest test (resting_before): a ball flipping between two places 12 mm apart fails the 8 mm
    spread test, passes with flip_modes; a hand wandering over 3 cm fails both."""
    rng = np.random.default_rng(3)
    n = 30
    t = np.arange(n) / FPS
    places = np.where(rng.random(n)[:, None] < 0.5, [1.947, 0.643], [1.959, 0.647]) + rng.normal(0, 0.0008, (n, 2))
    ball = pd.DataFrame(dict(t=t, detected=True, x_det=places[:, 0], y_det=places[:, 1]))
    hand_xy = np.array([1.9, 0.6]) + rng.uniform(-0.015, 0.015, (n, 2))
    hand = pd.DataFrame(dict(t=t, detected=True, x_det=hand_xy[:, 0], y_det=hand_xy[:, 1]))
    off, on = tk.StrictShotParams(), tk.StrictShotParams(flip_modes=True)
    assert not tk.resting_before(ball, t, 0, t[-1], off)[0]
    assert tk.resting_before(ball, t, 0, t[-1], on)[0]
    assert not tk.resting_before(hand, t, 0, t[-1], on)[0]
