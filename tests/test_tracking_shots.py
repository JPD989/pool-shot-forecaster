"""Shot segmentation, split_shots(strict=True) vs the default (src/pool/tracking.py). Synthetic tracks and
events only (no files): each ball track is written down directly, one row per frame, as the tracker makes it."""
import numpy as np
import pandas as pd

from pool import tracking as tk

FPS = 60.0
T_END = 6.0


def track(tid, cls, path, t_from=0.0, t_to=T_END, detected=1.0, noise=0.001, seed=0):
    """Rows of one track. path(t) -> (x, y) true centre; `detected` = probability of a detection per frame."""
    rng = np.random.default_rng(seed + 100 * tid)
    t = np.arange(round(t_from * FPS), round(t_to * FPS) + 1) / FPS
    xy = np.array([path(s) for s in t])
    v = np.gradient(xy, t, axis=0)
    det = rng.random(len(t)) < detected
    det[0] = det[-1] = True                                   # a track starts and ends on a detection
    meas = xy + rng.normal(0, noise, xy.shape)
    return pd.DataFrame(dict(track=tid, frame=np.round(t * FPS).astype(int), t=t, x=xy[:, 0], y=xy[:, 1],
                             vx=v[:, 0], vy=v[:, 1], speed=np.hypot(v[:, 0], v[:, 1]), detected=det,
                             jumped=False, x_det=np.where(det, meas[:, 0], np.nan),
                             y_det=np.where(det, meas[:, 1], np.nan), cls=cls))


def rolled(p0, v, t_strike, t_stop):
    """At rest at p0, then rolls at constant velocity v from t_strike to t_stop, then at rest again."""
    p0, v = np.asarray(p0, float), np.asarray(v, float)
    return lambda t: p0 + v * np.clip(t - t_strike, 0.0, t_stop - t_strike)


def still(p):
    return lambda t: np.asarray(p, float)


def hand(p0, seed=1):
    """A hand over the table: wanders by centimetres (sum of slow sines), never at rest."""
    rng = np.random.default_rng(seed)
    a, w, ph = rng.uniform(0.03, 0.08, (3, 2)), rng.uniform(2, 6, 3), rng.uniform(0, 6, (3, 2))
    return lambda t: np.asarray(p0, float) + sum(a[k] * np.sin(w[k] * t + ph[k]) for k in range(3))


def event(tid, cls, kind, t, speed_after, detail="", speed_before=0.0):
    e = {c: 0.0 for c in tk.EVENT_COLUMNS}
    e.update(track=tid, cls=cls, kind=kind, detail=detail, frame=int(round(t * FPS)), t=t,
             speed_after=speed_after, speed_before=speed_before)
    return e


def events_table(rows):
    return pd.DataFrame(rows, columns=tk.EVENT_COLUMNS).sort_values(["t", "track"]).reset_index(drop=True)


def clean_clip():
    """Cue ball struck at t = 2 s at 1 m/s, stops at 2.6 s; a red resting all along."""
    tracks = pd.concat([track(0, "cue", rolled((0.5, 0.5), (1.0, 0.0), 2.0, 2.6)),
                        track(1, "red", still((1.5, 0.3)))], ignore_index=True)
    events = [event(0, "cue", "start", 2.0, 1.0), event(0, "cue", "stop", 2.6, 0.0)]
    return tracks, events


def summary(shots):
    r = lambda p: None if p is None else tuple(np.round(p, 9))
    return [(round(s.t_strike, 9), s.struck, s.complete, s.t_rest if s.complete else None,
             sorted((k, r(v)) for k, v in s.start.items()), sorted((k, r(v)) for k, v in s.final.items()),
             sorted(s.lost), s.pocketed) for s in shots]


def test_clean_shot_is_the_same_with_strict():
    tracks, ev = clean_clip()
    plain = tk.split_shots(tracks, events_table(ev))
    strict = tk.split_shots(tracks, events_table(ev), strict=True)
    assert len(plain) == 1 and plain[0].complete and plain[0].struck == 0
    assert summary(plain) == summary(strict)
    assert strict[0].ignored == []
    np.testing.assert_allclose(strict[0].final[0], (1.1, 0.5), atol=0.002)


def test_wandering_hand_with_a_start_is_neither_struck_nor_a_ball():
    """A hand track classed 'cue', alive 1-3 s, detected on ~54 % of its frames, with a 'start' event 20 ms
    BEFORE the real strike (the case of clip `_3` of 2026-11-10_redyellow_tripod at 27.36 s)."""
    tracks, ev = clean_clip()
    tracks = pd.concat([tracks, track(2, "cue", hand((0.2, 0.55)), 1.0, 3.0, detected=0.54)], ignore_index=True)
    ev = events_table(ev + [event(2, "cue", "start", 1.98, 2.5)])
    plain = tk.split_shots(tracks, ev)
    assert plain[0].struck == 2                              # strict=False: the hand is the struck ball
    shots = tk.split_shots(tracks, ev, strict=True)
    assert len(shots) == 1
    s = shots[0]
    assert s.struck == 0 and abs(s.t_strike - 2.0) < 1e-9 and s.complete
    assert 2 not in s.start and 2 not in s.final and 2 in s.ignored
    assert set(s.tracks.track.unique()) == {0, 1}


def test_two_starts_50_ms_apart_are_one_shot_struck_by_the_earlier():
    """Cue struck at 2.00 s; the red next to it is called 'start' at 2.05 s (the collision, no other track
    near enough at t*). Both rest before and roll away straight."""
    tracks = pd.concat([track(0, "cue", rolled((0.5, 0.5), (1.0, 0.0), 2.0, 2.05)),
                        track(1, "red", rolled((0.56, 0.5), (1.0, 0.0), 2.05, 2.6))], ignore_index=True)
    ev = events_table([event(0, "cue", "start", 2.0, 1.0), event(1, "red", "start", 2.05, 1.0)])
    assert len(tk.split_shots(tracks, ev)) == 2              # default: two "shots", the first incomplete
    shots = tk.split_shots(tracks, ev, strict=True)
    assert len(shots) == 1 and shots[0].struck == 0 and abs(shots[0].t_strike - 2.0) < 1e-9
    assert shots[0].complete and set(shots[0].start) == {0, 1}


def test_simultaneous_starts_take_the_faster_as_struck():
    tracks = pd.concat([track(0, "cue", rolled((0.5, 0.5), (0.6, 0.0), 2.0, 2.3)),
                        track(1, "red", rolled((1.5, 0.5), (2.0, 0.0), 2.0, 2.2))], ignore_index=True)
    ev = events_table([event(0, "cue", "start", 2.0, 0.6), event(1, "red", "start", 2.002, 2.0)])
    shots = tk.split_shots(tracks, ev, strict=True)
    assert len(shots) == 1 and shots[0].struck == 1


def test_moving_clutter_does_not_block_completion():
    """A hand moves over the table during the whole shot and after it: the default never finds every 'ball'
    at rest; strict leaves the hand out (it did not rest before the strike)."""
    tracks, ev = clean_clip()
    tracks = pd.concat([tracks, track(2, "yellow", hand((1.0, 0.8), seed=3), 0.5, T_END, detected=0.9)],
                       ignore_index=True)
    ev = events_table(ev)
    assert not tk.split_shots(tracks, ev)[0].complete
    s = tk.split_shots(tracks, ev, strict=True)[0]
    assert s.complete and s.struck == 0 and s.ignored == [2]
    assert 2.6 <= s.t_rest <= 2.7 and set(s.final) == {0, 1}


def test_false_start_of_a_resting_ball_that_jumps_onto_the_cue_and_back():
    """A resting cue ball's track is pulled onto the passing cue stick for a few frames and comes back (practice
    strokes, clip `_3` at 17.97 s): find_events calls it 'start', strict does not, so the real strike at 4 s
    is the only shot."""
    def back_and_forth(t):
        p = np.array([0.5, 0.5])
        if 1.5 < t < 1.6:
            return p + np.array([-0.15 * np.sin(np.pi * (t - 1.5) / 0.1), 0.0])
        return p + np.array([1.0, 0.0]) * np.clip(t - 4.0, 0.0, 0.5)
    tracks = pd.concat([track(0, "cue", back_and_forth), track(1, "red", still((1.5, 0.3)))], ignore_index=True)
    ev = events_table([event(0, "cue", "start", 1.5, 1.2), event(0, "cue", "start", 4.0, 1.0)])
    assert [round(s.t_strike, 3) for s in tk.split_shots(tracks, ev)] == [1.5, 4.0]
    shots = tk.split_shots(tracks, ev, strict=True)
    assert [round(s.t_strike, 3) for s in shots] == [4.0] and shots[0].complete


def test_default_is_untouched_by_the_new_keywords():
    tracks, ev = clean_clip()
    tracks = pd.concat([tracks, track(2, "cue", hand((0.2, 0.55)), 1.0, 3.0, detected=0.54)], ignore_index=True)
    ev = events_table(ev + [event(2, "cue", "start", 1.98, 2.5)])
    a = tk.split_shots(tracks, ev)
    b = tk.split_shots(tracks, ev, strict=False, strict_params=tk.StrictShotParams(rest_spread=1.0))
    assert summary(a) == summary(b)
    assert all(s.ignored == [] for s in a)
    # the hand's start comes first and is followed by the real one before rest: incomplete
    assert [s.struck for s in a] == [2, 0] and not a[0].complete and a[1].complete
