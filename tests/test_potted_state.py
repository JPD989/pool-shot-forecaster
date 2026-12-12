"""Method B (simulation.forecast_from_state) and balls already potted at frame N.
A synthetic shot: cue ball at rest, a yellow rolling into C2 whose track ends there at t_p = 0.4 s, a red at rest
with a detection gap, a black lost (track ended, not in a pocket). Synthetic data only."""
import numpy as np
import pandas as pd
import pytest

from pool import simulation as sim
from pool.tracking import ShotRecord

L, W, H, R = 2.15, 1.02, 0.035, 0.0246
FPS = 60.0
T_P = 0.4                                      # s: the yellow's track ends in C2


def rows(track, cls, t, x, y, vx, vy, detected=True):
    n = len(t)
    return pd.DataFrame({"track": track, "cls": cls, "t": t, "frame": np.round(np.asarray(t) * FPS).astype(int),
                         "x": x, "y": y, "vx": vx, "vy": vy, "x_det": x, "y_det": y, "speed": np.hypot(vx, vy),
                         "detected": detected, "jumped": False, "d2": 0.0}, index=range(n))


def shot() -> ShotRecord:
    t = np.arange(0, 3.0, 1 / FPS)
    cue = rows(1, "cue", t, 1.0, 0.5, 0.0, 0.0)
    # yellow rolling at 1 m/s towards the C2 corner (L, W), from 0.4 m before it, track ends at T_P
    ty = t[t <= T_P + 1e-9]
    d = np.array([L, W]) - np.array([L - 0.3, W - 0.3])
    u = d / np.linalg.norm(d)
    p0 = np.array([L, W]) - u * 0.42
    yellow = rows(2, "yellow", ty, p0[0] + u[0] * ty, p0[1] + u[1] * ty, u[0], u[1])
    # red at rest, not detected between 0.5 and 1.5 s (the filter coasts: rows go on)
    red = rows(3, "red", t, 0.5, 0.3, 0.0, 0.0, detected=~((t > 0.5) & (t < 1.5)))
    # black lost at 0.6 s mid-table (not a pocket)
    tb = t[t <= 0.6 + 1e-9]
    black = rows(4, "black", tb, 1.5, 0.4, 0.0, 0.0)
    tracks = pd.concat([cue, yellow, red, black], ignore_index=True)
    return ShotRecord(t_strike=0.0, struck=1, t_rest=2.5,
                      start={1: np.array([0.3, 0.5]), 2: np.array([1.5, 0.6]), 3: np.array([0.5, 0.3]),
                             4: np.array([1.5, 0.4])},
                      final={1: np.array([1.0, 0.5]), 2: None, 3: np.array([0.5, 0.3]), 4: None},
                      first_hit=0.1, tracks=tracks, pocketed={2: "C2"}, lost=[4])


def test_ended_and_potted_tracks():
    rec = shot()
    assert sim.ended_tracks(rec.tracks, 0.3) == []
    assert sim.ended_tracks(rec.tracks, 1.0) == ["2", "4"]          # the red's detection gap does not end it
    assert sim.potted_before(rec, 0.3) == {}
    assert sim.potted_before(rec, 1.0) == {"2": "C2"}               # the lost black is not potted
    assert sim.potted_before(rec, 10.0) == {"2": "C2"}              # after the end of the shot's tracks too


def test_state_drops_a_ball_only_once_it_is_potted():
    rec = shot()
    assert "2" in sim.tracked_state(rec, 0.2)                         # before t_p: on the table, simulated
    after = sim.tracked_state(rec, 1.0)
    assert "2" not in after
    assert {"1", "3", "4"} <= set(after)                              # gap and lost balls are kept
    assert "2" in sim.tracked_state(rec, 1.0, drop_potted=False)      # kept on request


def test_forecast_from_state_before_and_after_the_pot():
    rec = shot()
    table = sim.make_table(L, W, H)
    before = sim.forecast_from_state(rec, int(0.2 * FPS), sim.Physics(), table, R)
    assert "2" in before["final"]                                     # simulated (it rolls into C2)
    assert 2 in before["pocket_ok"] and before["pocket_seen"] == {}
    after = sim.forecast_from_state(rec, int(1.0 * FPS), sim.Physics(), table, R)
    assert "2" not in after["final"] and "2" not in after["pocketed"]
    assert "3" in after["final"]                                      # the ball with a detection gap is simulated
    assert after["pocket_seen"] == {2: "C2"}
    assert 2 not in after["pocket_ok"] and 2 not in after["errors"]   # no pocket call, no position error
    assert not any(v is False for v in after["pocket_ok"].values())  # no wrong call left for it


def test_score_forecast_default_is_unchanged():
    rec = shot()
    final = {"1": np.array([1.0, 0.5]), "3": np.array([0.5, 0.3]), "2": np.array([2.0, 0.5])}
    old = sim.score_forecast(rec, final, {})
    assert old["pocket_ok"] == {2: False} and old["pocket_seen"] == {}
    new = sim.score_forecast(rec, final, {}, seen_potted={"2": "C2"})
    assert new["pocket_ok"] == {} and new["pocket_seen"] == {2: "C2"}
    assert new["errors"] == pytest.approx(old["errors"])


def test_a_state_at_rest_stays_at_rest():
    """pooltool strikes the cue ball at t = 0 when nothing moves, unless the stick's V0 is 0."""
    table = sim.make_table(L, W, H)
    state = {"1": (1.0, 0.5, 0.0, 0.0, True), "3": (0.5, 0.3, 0.0, 0.0, True)}
    s = sim.simulate_from_state(state, sim.Physics(), table, R)
    assert sim.pocketed_balls(s) == {}
    final = sim.positions_at(s, [np.inf])
    assert np.allclose(final["1"][0], (1.0, 0.5), atol=1e-9) and np.allclose(final["3"][0], (0.5, 0.3), atol=1e-9)
    # with a moving ball the stick plays no part (the stick is only used without energy)
    moving = {"1": (1.0, 0.5, 0.5, 0.0, True), "3": (0.5, 0.3, 0.0, 0.0, True)}
    assert sim.pocketed_balls(sim.simulate_from_state(moving, sim.Physics(), table, R)) == {}
