"""Track repair (tracking.stitch_tracks, tracking.repair_rest_returns): false jumps of resting balls, balls hidden
longer than the tracker waits, and one-frame wrong detections between resting balls. Synthetic detections only: balls roll with a constant rolling deceleration and bounce off the cushions."""
import numpy as np
import pandas as pd

from pool import tracking as tk
from pool.table import make_pockets

L, W, R = 2.15, 1.02, 0.0254
FPS = 60.0
POCKETS = make_pockets(L, W, 0.1287, 0.1510)      # pooltool's standard pockets
DECEL = 0.1                   # m/s^2, rolling (measured: 0.07-0.12)
E_CUSHION = 0.7               # normal restitution of the cushions


def trajectory(xy0, v0, t_strike, t_end):
    """Positions at every frame of a ball at rest at xy0 until t_strike, then rolling from v0 (decelerating,
    reflected by the cushions at x = R, L - R, y = R, W - R, normal speed * E_CUSHION)."""
    p, v, dt = np.array(xy0, float), np.array(v0, float), 1 / FPS
    out = []
    for frame in range(int(t_end * FPS)):
        t = frame / FPS
        out.append(p.copy())
        if t < t_strike:
            continue
        speed = np.linalg.norm(v)
        if speed > 0:
            v = v * max(0.0, speed - DECEL * dt) / speed
        p = p + v * dt
        for ax, hi in ((0, L - R), (1, W - R)):
            if p[ax] > hi:
                p[ax], v[ax] = 2 * hi - p[ax], -E_CUSHION * v[ax]
            if p[ax] < R:
                p[ax], v[ax] = 2 * R - p[ax], -E_CUSHION * v[ax]
    return np.array(out)


def detections(balls, t_end, noise=0.001, seed=0):
    """balls = list of (cls, xy0, v0, t_strike, hidden) with hidden = list of (t_from, t_to) without detections."""
    rng = np.random.default_rng(seed)
    rows = []
    paths = [trajectory(xy0, v0, ts, t_end) for _, xy0, v0, ts, _ in balls]
    for frame in range(int(t_end * FPS)):
        t = frame / FPS
        for (cls, _, _, _, hidden), path in zip(balls, paths):
            if any(a <= t <= b for a, b in hidden):
                continue
            x, y = path[frame] + rng.normal(0, noise, 2)
            rows.append(dict(frame=frame, t=t, cls=cls, x=x, y=y, score=1.0))
    return pd.DataFrame(rows), paths


def ball_tracks(tracks):
    return tracks[tracks.track.isin(tk.select_ball_tracks(tracks, min_duration=1.0))]


def owner(tracks, tid, paths, t):
    """Which true ball is closest to track tid's detection nearest to time t."""
    d = tracks[(tracks.track == tid) & tracks.detected]
    r = d.iloc[int(np.argmin(np.abs(d.t - t)))]
    return int(np.argmin([np.hypot(*(p[int(r.frame)] - (r.x_det, r.y_det))) for p in paths]))


RESTING = ("yellow", (0.4, 0.25), (0, 0), np.inf, [])


def test_ball_hidden_while_rolling_is_joined():
    """A red rolls at 1.2 m/s and is hidden for 1.5 s (90 frames, longer than max_lost_s = 1 s)."""
    red = ("red", (0.3, 0.5), (1.2, 0.1), 1.0, [(1.5, 3.0)])
    dets, paths = detections([red, RESTING], t_end=14.0)
    tracks, _ = tk.track_detections(dets)
    assert tracks[tracks.cls == "red"].track.nunique() == 2              # the tracker alone breaks it
    fixed, log = tk.stitch_tracks(tracks, L, W, R, pockets=POCKETS)
    assert fixed[fixed.cls == "red"].track.nunique() == 1
    assert list(log.kind) == ["moving"] and 1.4 < log.gap_s.iloc[0] < 1.6
    balls = ball_tracks(fixed)
    events = tk.find_events(balls, L, W, R, pockets=POCKETS)
    shot, = tk.split_shots(balls, events)
    assert shot.complete and shot.scorable and shot.lost == []
    red_id = fixed[fixed.cls == "red"].track.iloc[0]
    assert np.linalg.norm(shot.final[red_id] - paths[0][-1]) < 0.005


def test_ball_hidden_across_a_cushion_bounce_is_joined():
    """Hidden for 1.2 s while it bounces off the far cushion (y = W - R): the prediction must be reflected."""
    red = ("red", (1.0, 0.3), (0.3, 1.0), 1.0, [(1.3, 2.5)])
    dets, paths = detections([red, RESTING], t_end=14.0)
    hidden = paths[0][int(1.3 * FPS):int(2.5 * FPS)]
    assert hidden[:, 1].max() > W - R - 0.01                             # it really bounced while hidden
    tracks, _ = tk.track_detections(dets)
    assert tracks[tracks.cls == "red"].track.nunique() == 2
    fixed, log = tk.stitch_tracks(tracks, L, W, R, pockets=POCKETS)
    assert fixed[fixed.cls == "red"].track.nunique() == 1
    assert log.cushions.iloc[0] == 1
    balls = ball_tracks(fixed)
    events = tk.find_events(balls, L, W, R, pockets=POCKETS)
    assert ((events.kind == "cushion") & (events.detail == "yW")).any()
    shot, = tk.split_shots(balls, events)
    assert shot.scorable


def test_two_balls_of_one_colour_hidden_together_are_never_swapped():
    """Two reds hidden over the same 1.5 s; their paths cross (0.5 s apart). Taking the nearest new track to
    where each was last seen would swap them; every join made must keep each true ball on its own track."""
    a = ("red", (0.5, 0.45), (0.4, 0.0), 0.5, [(1.5, 3.0)])
    b = ("red", (1.4, 0.05 + R), (0.0, 0.4), 0.5, [(1.5, 3.0)])
    dets, paths = detections([a, b, RESTING], t_end=6.0)
    tracks, _ = tk.track_detections(dets)
    fixed, log = tk.stitch_tracks(tracks, L, W, R, pockets=POCKETS)
    for tid in fixed[fixed.cls == "red"].track.unique():
        d = fixed[(fixed.track == tid) & fixed.detected]
        assert owner(fixed, tid, paths, d.t.iloc[0]) == owner(fixed, tid, paths, d.t.iloc[-1])


def test_two_balls_side_by_side_are_ambiguous_and_left_apart():
    """Two reds rolling side by side 6 cm apart, hidden together for 1.5 s: each new track is inside both
    predictions (lateral tolerance 3 cm + 5 deg * s), so nothing is joined."""
    a = ("red", (0.4, 0.40), (0.5, 0.0), 0.5, [(1.5, 3.0)])
    b = ("red", (0.4, 0.46), (0.5, 0.0), 0.5, [(1.5, 3.0)])
    dets, _ = detections([a, b, RESTING], t_end=6.0)
    tracks, _ = tk.track_detections(dets)
    fixed, log = tk.stitch_tracks(tracks, L, W, R, pockets=POCKETS)
    assert not len(log) and fixed[fixed.cls == "red"].track.nunique() == 4


def test_pocketed_ball_is_not_joined_to_another_ball():
    """A red rolls into C2. 1 s later another red is put on the table further along the line the potted ball
    would have followed if the corner were a cushion (the unfolded path). Without the pockets the gate would
    accept it; with them the ball is gone: no join, and the pocket event stays."""
    start = np.array([1.2, 0.5])
    d = np.array([L, W]) - start
    v = 1.5 * d / np.linalg.norm(d)
    t_in = 1.0 + (np.linalg.norm(d) - 0.08) / 1.5
    potted = ("red", start, v, 1.0, [(t_in, np.inf)])
    dets, _ = detections([potted, RESTING], t_end=6.0)
    other = detections([("red", (1.75, 0.80), (0, 0), np.inf, [])], t_end=6.0)[0]
    dets = pd.concat([dets, other[other.t > t_in + 1.0]]).sort_values(["frame"]).reset_index(drop=True)
    tracks, _ = tk.track_detections(dets)
    reds = tracks[tracks.cls == "red"].groupby("track")
    assert len(reds) == 2
    (e, de), (s, ds) = sorted(reds, key=lambda g: g[1].t.iloc[0])
    last, first = de[de.detected].iloc[-1], ds[ds.detected].iloc[0]
    end = dict(t=last.t, p=np.array([last.x_det, last.y_det]), v=tk.fit_motion(de, last.t - 0.08, last.t, last.t)[1])
    beg = dict(t=first.t, p=np.array([first.x_det, first.y_det]), v=np.zeros(2))
    sp = tk.StitchParams()
    assert tk.stitch_gate(end, beg, L, W, R, sp) is not None             # the geometry alone would join them
    assert tk.stitch_gate(end, beg, L, W, R, sp, pockets=POCKETS) is None
    fixed, log = tk.stitch_tracks(tracks, L, W, R, pockets=POCKETS)
    assert fixed[fixed.cls == "red"].track.nunique() == 2 and not len(log)
    events = tk.find_events(ball_tracks(fixed), L, W, R, pockets=POCKETS)
    pots = events[events.kind == "pocket"]
    assert len(pots) == 1 and pots.detail.iloc[0] == "C2"


def test_resting_ball_hidden_by_a_hand_is_joined():
    """A yellow at rest is hidden for 2 s (a hand over it) while the red rolls: same place, same ball."""
    red = ("red", (0.3, 0.5), (1.0, 0.1), 1.0, [])
    yellow = ("yellow", (1.6, 0.3), (0, 0), np.inf, [(2.0, 4.0)])
    dets, _ = detections([red, yellow], t_end=14.0)
    tracks, _ = tk.track_detections(dets)
    assert tracks[tracks.cls == "yellow"].track.nunique() == 2
    fixed, log = tk.stitch_tracks(tracks, L, W, R, pockets=POCKETS)
    assert fixed[fixed.cls == "yellow"].track.nunique() == 1 and list(log.kind) == ["rest"]


def false_jump_detections(outlier_frame=200):
    """The frame-2355 pattern of clip `_3` (2026-11-10_redyellow_tripod): a red at rest 6 cm from a yellow; on
    ONE frame its detection is replaced by a blob 2.6 cm away, between the two balls. The cue ball is struck later
    and stops far away."""
    red = ("red", (1.354, 0.915), (0, 0), np.inf, [])
    yellow = ("yellow", (1.294, 0.882), (0, 0), np.inf, [])
    cue = ("cue", (0.3, 0.3), (1.0, 0.2), 6.0, [])
    dets, paths = detections([red, yellow, cue], t_end=16.0)
    k = dets.index[(dets.frame == outlier_frame) & (dets.cls == "red")]
    dets.loc[k, ["x", "y"]] = [1.342, 0.892]
    return dets, paths


def test_false_jump_of_a_resting_ball_is_undone():
    dets, _ = false_jump_detections()
    tracks, _ = tk.track_detections(dets)
    red_ids = tracks[tracks.cls == "red"].track.unique()
    assert len(red_ids) >= 2                                             # the tracker alone breaks the red
    fixed, log = tk.stitch_tracks(tracks, L, W, R)
    assert list(log.kind) == ["false_jump"]
    red = fixed[fixed.track == log.track.iloc[0]]
    assert red.t.iloc[0] < 1.0 and red.t.iloc[-1] > 15.0                 # one track over the whole clip
    det = red[red.detected]
    assert np.hypot(det.x_det - 1.354, det.y_det - 0.915).max() < 0.01   # and it never left its place
    balls = ball_tracks(fixed)
    events = tk.find_events(balls, L, W, R, pockets=POCKETS)
    shot, = tk.split_shots(balls, events, strict=True)
    assert shot.scorable


def test_false_jump_of_a_rolling_ball_is_undone():
    """The frame-7864 pattern of clip `_3`: a yellow rolling past a red 6 cm to its side; one yellow detection
    between the two balls makes the yellow's track jump and take the red; the yellow goes on as a new track."""
    yel = ("yellow", (1.0, 0.95), (0.0, -0.3), 2.0, [])
    red = ("red", (0.94, 0.70), (0.0, 0.2), 2.0, [])
    dets, paths = detections([yel, red, ("cue", (0.3, 0.3), (0, 0), np.inf, [])], t_end=8.0)
    k = dets.index[(dets.frame == 150) & (dets.cls == "yellow")]
    dets.loc[k, ["x", "y"]] = (paths[0][150] + paths[1][150]) / 2
    tracks, _ = tk.track_detections(dets)
    assert tracks[tracks.cls == "yellow"].track.nunique() == 2
    fixed, log = tk.stitch_tracks(tracks, L, W, R)
    assert list(log.kind) == ["false_jump_moving"]
    yellow = fixed[(fixed.track == log.track.iloc[0]) & fixed.detected]
    assert yellow.t.iloc[0] < 0.1 and yellow.t.iloc[-1] > 7.9
    assert all(owner(fixed, log.track.iloc[0], paths, t) == 0 for t in yellow.t.iloc[::20])


def test_ball_struck_while_its_track_is_on_the_cue_is_found():
    """The 27.39 s pattern of clip `_3`: the cue tip hides a resting red for 4 frames, red-classed detections of
    the cue stick pull the red's track away, and the struck red comes back as a new track already moving. The
    strike must be found (struck = the resting red's track). Without the repair the only 'shot' is the track
    following the stick, which ends lost."""
    red = ("red", (0.5, 0.5), (1.6, 0.2), 5.04, [(5.0, 5.06)])
    dets, _ = detections([red, RESTING, ("cue", (1.8, 0.3), (0, 0), np.inf, [])], t_end=20.0)
    stick = pd.DataFrame([dict(frame=f, t=f / FPS, cls="red", x=0.38 - 0.03 * (f - 300), y=0.49, score=0.5)
                          for f in range(300, 312)])
    dets = pd.concat([dets, stick]).sort_values("frame").reset_index(drop=True)
    tracks, _ = tk.track_detections(dets)
    plain = ball_tracks(tracks)
    assert not any(s.scorable for s in tk.split_shots(plain, tk.find_events(plain, L, W, R, pockets=POCKETS),
                                                       strict=True))
    fixed, log = tk.stitch_tracks(tracks, L, W, R, pockets=POCKETS)
    assert list(log.kind) == ["struck_reid"]
    balls = ball_tracks(fixed)
    shot, = tk.split_shots(balls, tk.find_events(balls, L, W, R, pockets=POCKETS), strict=True)
    assert shot.struck == log.track.iloc[0] and abs(shot.t_strike - 5.04) < 0.03
    assert np.linalg.norm(shot.start[shot.struck] - (0.5, 0.5)) < 0.003
    assert shot.scorable


def test_a_real_strike_is_not_undone():
    """The struck ball leaves its place: no new track starts there, nothing is repaired."""
    dets, _ = false_jump_detections(outlier_frame=-1)
    tracks, _ = tk.track_detections(dets)
    fixed, log = tk.stitch_tracks(tracks, L, W, R)
    assert not len(log)
    pd.testing.assert_frame_equal(fixed, tracks.sort_values(["track", "frame"]).reset_index(drop=True))


# --- tracking.repair_rest_returns: a one-frame wrong detection between resting balls must not move them ---
REST_A, REST_B = np.array([0.826, 0.320]), np.array([0.857, 0.396])       # two reds at rest, 8 cm apart (match, frame 57939)


def resting_detections(bad_frames, wrong, seed=0):
    """120 frames of the two resting reds (noise 0.3 mm); on bad_frames, A's detection is replaced by `wrong`."""
    rng = np.random.default_rng(seed)
    rows = []
    for f in range(120):
        for name, p in (("A", REST_A), ("B", REST_B)):
            q = wrong if (name == "A" and f in bad_frames) else p
            x, y = q + rng.normal(0, 0.0003, 2)
            rows.append(dict(frame=f, t=f / FPS, cls="red", x=x, y=y, score=0.6))
    return pd.DataFrame(rows)


def rest_spans(tracks):
    """Largest distance of each track's positions to its median (m)."""
    return [float(np.hypot(g.x - g.x.median(), g.y - g.y.median()).max()) for _, g in tracks.groupby("track")]


def test_wrong_detection_between_two_resting_balls():
    for wrong in (np.array([0.851, 0.349]), np.array([0.710, 0.322])):       # towards B (swap) / away (return)
        tracks, _ = tk.track_detections(resting_detections({60}, wrong))
        assert max(rest_spans(tracks)) > 0.02                                     # the tracker alone: a false path
        fixed, log = tk.repair_rest_returns(tracks)
        assert len(log) >= 1 and {r["kind"] for r in log} <= {"rest_return", "rest_swap"}
        assert max(rest_spans(fixed)) < 0.005 and not fixed.jumped.any()
        assert len(fixed) == len(tracks) and fixed.track.nunique() == 2


def test_real_strike_is_kept():
    """A resting ball that really leaves (and does not come back) keeps its jump."""
    d = resting_detections(set(), REST_A)
    away = (d.cls == "red") & (d.frame >= 60) & (np.hypot(d.x - REST_A[0], d.y - REST_A[1]) < 0.01)
    d.loc[away, "x"] += 0.03 * (d.loc[away, "frame"] - 59)                   # 1.8 m/s along x
    tracks, _ = tk.track_detections(d)
    fixed, log = tk.repair_rest_returns(tracks)
    assert log == []
    pd.testing.assert_frame_equal(fixed, tracks.sort_values(["track", "frame"]).reset_index(drop=True))
