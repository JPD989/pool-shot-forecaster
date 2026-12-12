"""pooltool with our pocket mouths, and the pocket-aware scoring (src/pool/simulation.py). Synthetic data only."""
import numpy as np
import pandas as pd
import pytest

from pool import simulation as sim
from pool.table import Pocket, make_pockets
from pool.tracking import ShotRecord

L, W, H, R = 2.15, 1.02, 0.035, 0.0246
PHYSICS = sim.Physics()
STANDARD = make_pockets(L, W, 0.12869587056579762, 0.15103253846249992)      # pooltool's standard pockets
# another table: narrower corners, and the near side pocket 1.5 cm off-centre
MEASURED = [p if p.name != "S-near" else Pocket("S-near", "side", ((1.09 - 0.0675, 0.0), (1.09 + 0.0675, 0.0)),
                                                ("y0", "y0"))
            for p in make_pockets(L, W, 0.115, 0.138)]


def segments(table):
    lin = {k: (s.p1.copy(), s.p2.copy()) for k, s in table.cushion_segments.linear.items()}
    circ = {k: s.center.copy() for k, s in table.cushion_segments.circular.items()}
    holes = {k: p.center.copy() for k, p in table.pockets.items()}
    return lin, circ, holes


def test_standard_pockets_give_pooltools_default_table():
    default = segments(sim.make_table(L, W, H))
    standard = segments(sim.make_table(L, W, H, pockets=STANDARD))
    for a, b in zip(default, standard):
        assert a.keys() == b.keys()
        for k in a:
            assert np.allclose(a[k], b[k], atol=1e-9), k


def test_nose_segments_end_at_our_jaw_points():
    table = sim.make_table(L, W, H, pockets=MEASURED)
    assert table.l == pytest.approx(L) and table.w == pytest.approx(W)
    ends = [sim.from_pooltool(getattr(s, e)[:2], W) for k, s in table.cushion_segments.linear.items()
            if k not in sim.JAW_FACES for e in ("p1", "p2")]
    jaws = [np.asarray(j, float) for p in MEASURED for j in p.jaws]
    assert len(ends) == len(jaws) == 12
    for j in jaws:
        assert min(np.linalg.norm(e - j) for e in ends) < 1e-9
    # a nose segment is still exactly parallel to its axis (pooltool tests p2x - p1x == 0)
    for k, s in table.cushion_segments.linear.items():
        if k not in sim.JAW_FACES:
            assert s.p1[0] == s.p2[0] or s.p1[1] == s.p2[1]
    names = sim.pooltool_pocket_names(table)
    assert sorted(names.values()) == sorted(["C0", "C1", "C2", "C3", "S-near", "S-far"])
    side = {v: k for k, v in names.items()}["S-near"]
    assert sim.from_pooltool(table.pockets[side].center[:2], W)[0] == pytest.approx(1.09, abs=1e-9)


AIMS = {"C0": ((0.6, 0.35), (0, 0)), "C1": ((1.6, 0.35), (L, 0)), "C2": ((1.6, 0.7), (L, W)),
        "C3": ((0.6, 0.7), (0, W)), "S-near": ((1.0, 0.5), None), "S-far": ((1.1, 0.5), None)}


@pytest.mark.parametrize("pockets", [None, MEASURED], ids=["default", "measured"])
@pytest.mark.parametrize("name", list(AIMS))
def test_ball_rolled_at_a_pocket_is_pocketed_there(name, pockets):
    table = sim.make_table(L, W, H, pockets=pockets)
    by_name = {p.name: p for p in (pockets or STANDARD)}
    start, corner = AIMS[name]
    target = np.asarray(corner, float) if corner is not None else by_name[name].centre
    v = 1.2 * (target - start) / np.linalg.norm(target - start)
    system = sim.simulate_from_state({"b": (*start, *v, True)}, PHYSICS, table, R)
    assert sim.pocketed_balls(system) == {"b": name}
    ev = sim.event_table(system)
    assert list(ev[ev.kind == "pocket"].pocket) == [name]


@pytest.mark.parametrize("name", list(AIMS))
def test_ball_rolled_at_the_cushion_15cm_from_a_pocket_bounces(name):
    """Straight at the nose line, 15 cm beyond the jaw point (away from the mouth): a cushion, no pocket."""
    table = sim.make_table(L, W, H, pockets=MEASURED)
    pk = {p.name: p for p in MEASURED}[name]
    jaw = np.asarray(pk.jaws[0], float)                 # the jaw on the long cushion
    away = np.sign(L / 2 - jaw[0]) if pk.kind == "corner" else -1.0
    hit = jaw + np.array([0.15 * away, 0.0])
    inward = 1.0 if jaw[1] == 0 else -1.0
    start = hit + np.array([0.0, 0.4 * inward])
    system = sim.simulate_from_state({"b": (*start, 0.0, -1.2 * inward, True)}, PHYSICS, table, R)
    ev = sim.event_table(system)
    assert sim.pocketed_balls(system) == {}
    assert (ev.kind == "cushion").any()


def record(final, pocketed):
    return ShotRecord(t_strike=0.0, struck=1, t_rest=3.0, start={k: np.zeros(2) for k in final}, final=final,
                      first_hit=np.nan, tracks=pd.DataFrame(), pocketed=pocketed, lost=[])


def test_scoring_separates_rest_positions_and_pockets():
    rec = record({1: np.array([1.0, 0.5]), 2: None, 3: np.array([0.3, 0.3]), 4: None, 5: None},
                 {2: "C2", 4: "S-far"})
    final = {"1": np.array([1.1, 0.5]), "2": np.array([2.2, 1.1]), "3": np.array([-0.03, -0.03]),
             "4": np.array([0.5, 0.5]), "5": np.array([0.4, 0.4])}
    out = sim.score_forecast(rec, final, {"2": "C2", "3": "C0"})
    assert out["errors"].keys() == {1, 3}                   # every ball with a rest position
    assert out["errors_rest"] == pytest.approx({1: 0.1})    # only balls at rest in both
    assert out["pocket_ok"] == {2: True, 3: False, 4: False}   # 5 is lost (unknown): not scored


def test_scoring_without_tracker_pockets_keeps_the_old_errors():
    rec = record({1: np.array([1.0, 0.5]), 2: None}, {})
    out = sim.score_forecast(rec, {"1": np.array([1.0, 0.8]), "2": np.array([0.0, 0.0])}, {})
    assert out["errors"] == pytest.approx({1: 0.3}) and out["pocket_ok"] == {}
