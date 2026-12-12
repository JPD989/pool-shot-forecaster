"""Simulation of a shot with pooltool (https://github.com/ekiefl/pooltool), set up with OUR table and balls,
the forecasts made from the first frames of a tracked shot, and the fits that tie the physics to the tracks.

pooltool is an event-based simulator: between two events every ball follows a closed-form motion
(sliding, then rolling, then at rest), and it solves for the time of the next event (ball-ball collision,
cushion, pocket, sliding -> rolling, rolling -> stop) instead of stepping in small time steps.

Frames. Ours (table frame, metres): x along the long cushion [0, L], y along the short one [0, W].
pooltool: x along the width [0, w], y along the length [0, l]. We use the ROTATION (not a mirror, so that
spins keep their sign):
        x_pt = W - y,   y_pt = x          and back        x = y_pt,   y = W - x_pt.

What we give it
  * the table: playing area L x W and cushion height from config/table.yaml, pocket mouths from pool.table
    (`make_table(..., pockets=)`);
  * the balls: positions at rest from the tracker, ONE radius and one mass for all (pooltool's collision solver
    assumes equal balls). The radius is the mean of our cue-ball and object-ball radii, so that a cue ball
    touches an object ball at exactly the right distance (R_cue + R_obj);
  * the shot: the cue ball's speed and direction right after the strike and its spin, instead of a cue
    stick. The spin is described by two numbers: `roll` (0 = no spin: the ball slides at first; 1 = natural
    roll; < 0 = backspin) and `side` (side spin, in units of the natural-roll rate |v| / R);
  * the physics (`Physics`): rolling and sliding friction, cushion restitution and friction, ball-ball
    restitution.

Forecasts after N frames of a tracked shot (tracking.ShotRecord):
  A  `forecast_after_frames`: estimate the shot (speed, direction, spin) from the frames seen
     (`estimate_shot`), simulate it from the strike, read the final positions;
  B  `forecast_from_state`: simulate from the tracked positions and velocities at frame N.
`forecast_paths` returns either forecast with its simulated trajectories (for figures).
"""
from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
import pooltool as pt
from pooltool.objects.table.specs import PocketTableSpecs
from scipy.optimize import minimize


@dataclass(frozen=True)
class Physics:
    """The parameters of the simulation that depend on our table and balls (pooltool's names), as used by every
    forecast:
      u_r  rolling friction: a freely rolling ball slows down at the constant rate a = u_r g. The tracked
           decelerations of rolling balls (`free_rolls`) are 0.07-0.12 m/s^2, hence u_r = a / g = 0.0096;
      e_c, f_c  cushion restitution and friction: grid search of pooltool's cushion model against tracked bounces
           (`measured_bounces`, `cushion_grid`: velocity just after and 0.3 s after the bounce). With pooltool's
           defaults (0.85, 0.2) a rolling ball keeps its topspin through the bounce, skids afterwards and loses
           another third of its speed, which ours do not: the high cushion friction removes the topspin during
           the contact;
      e_b  ball-ball restitution (pooltool's value for equal balls);
      u_s  sliding friction (pooltool's value): a ball skidding on the cloth, right after a strike or a
           collision, until its spin matches its speed."""
    u_r: float = 0.0096    # rolling friction: a rolling ball loses u_r g m/s every second
    u_s: float = 0.20      # sliding friction
    e_c: float = 0.70      # cushion restitution (speed kept along the normal)
    f_c: float = 0.70      # cushion friction
    e_b: float = 0.95      # ball-ball restitution

    def ball_params(self) -> dict:
        """Keyword arguments of pt.Ball.create."""
        return dict(u_r=self.u_r, u_s=self.u_s, e_c=self.e_c, f_c=self.f_c, e_b=self.e_b)


@dataclass(frozen=True)
class Shot:
    """The cue ball right after the strike: speed (m/s), direction (degrees from the x axis of our table
    frame, towards y) and spin (see module docstring). Speed and direction rather than (vx, vy): the outcome
    of a shot is far more sensitive to the direction (a 0.5 degree change can turn a full hit into a miss)."""
    speed: float
    angle: float
    roll: float = 0.0
    side: float = 0.0

    @classmethod
    def from_velocity(cls, vx: float, vy: float, **spin) -> "Shot":
        return cls(float(np.hypot(vx, vy)), float(np.degrees(np.arctan2(vy, vx))), **spin)

    @property
    def velocity(self) -> np.ndarray:
        a = np.radians(self.angle)
        return self.speed * np.array([np.cos(a), np.sin(a)])


# ------------------------------------------------------------------------------------------------
# Frames
# ------------------------------------------------------------------------------------------------

def to_pooltool(xy, W: float) -> np.ndarray:
    """Positions (N, 2) or (2,) from our table frame to pooltool's."""
    xy = np.asarray(xy, float)
    return np.stack([W - xy[..., 1], xy[..., 0]], axis=-1)


def from_pooltool(xy_pt, W: float) -> np.ndarray:
    xy_pt = np.asarray(xy_pt, float)
    return np.stack([xy_pt[..., 1], W - xy_pt[..., 0]], axis=-1)


def velocity_to_pooltool(v) -> np.ndarray:
    """A vector (vx, vy) of our frame in pooltool's (the rotation only, no offset)."""
    return np.array([-v[1], v[0]], float)


# ------------------------------------------------------------------------------------------------
# Build and run
# ------------------------------------------------------------------------------------------------

# pooltool's straight JAW FACES (the segments going into the rail; the other 6 linear segments are the noses).
# Jaw face "k" is rounded into its nose by the circular segment "kt".
JAW_FACES = {"1", "2", "4", "5", "7", "8", "10", "11", "13", "14", "16", "17"}


def make_table(L: float, W: float, cushion_height: float, pockets: list | None = None) -> pt.Table:
    """A pocket table with our playing area and cushion height. Pocket geometry: pooltool's defaults, or, with
    `pockets` (list of pool.table.Pocket, e.g. load_config()['pocket_geometry']), the jaw positions of pool.table.

    How pooltool draws a pocket table (pooltool/objects/table/layout.py, PocketTableSpecs). Each pocket mouth
    is bounded by two JAWS. A jaw is (a) the end of a straight nose segment, (b) a circular cushion segment of
    radius `corner_jaw_radius` / `side_jaw_radius` tangent to the nose there (the rounded jaw), (c) a straight
    jaw face going into the rail at `corner_pocket_angle` / `side_pocket_angle`. The point where the straight
    nose ends, i.e. where the jaw circle touches the nose line, is what pool.table calls the jaw point. The ball
    is POCKETED when its centre enters a circle (`corner_pocket_radius` at
    `corner_pocket_depth` behind the virtual corner, diagonally; `side_pocket_radius` at `side_pocket_depth`
    behind the side mouth).

    What we change: we build pooltool's default table for our L x W, then SLIDE each of the 12 jaws along its
    nose line (a rigid translation: the jaw keeps its shape) so that its tangent point lands on the jaw point
    of pool.table; the straight nose segment it ends is lengthened or shortened accordingly. A side pocket's
    capture circle moves with the middle of its mouth. Only along-the-cushion coordinates change, so every
    nose segment stays exactly parallel to its axis (pooltool tests p2x - p1x == 0). With the pockets of
    config/table.yaml (pooltool's standard pocket on our playing area) the jaws move by less than 1e-16 m.
    What we keep (pooltool's 7-foot values): the jaw radii (21 mm corner, 8 mm
    side), the jaw-face angles, and the capture circles (corner r = 62 mm, 29 mm behind the corner; side r =
    64.5 mm, 68.5 mm behind the mouth). The capture circle is NOT the hole: it is where pooltool decides that
    a ball which passed the jaws drops. With our 10 cm hole (r = 50 mm) a ball rolling along a
    cushion into a corner (centre 25 mm from the nose) would never reach it, while real ones fall in; so the
    hole size is not used. The two short cushions and the four corners stay where the specs put them, so
    `table.l`, `table.w` and every coordinate mapping are unchanged."""
    table = pt.Table.from_table_specs(PocketTableSpecs(l=L, w=W, cushion_height=cushion_height))
    if pockets is None:
        return table
    return _move_jaws(table, pockets, W)


def _along(xy, cushion: str) -> float:
    """Position along its nose line of a point of OUR frame lying on cushion 'y0', 'yW' (-> x) or 'x0', 'xL' (-> y)."""
    return float(xy[0] if cushion[0] == "y" else xy[1])


def _cushion_of(xy, L: float, W: float, tol: float = 1e-6) -> str:
    """Which nose line a point of our frame lies on."""
    for name, gap in (("y0", xy[1]), ("yW", W - xy[1]), ("x0", xy[0]), ("xL", L - xy[0])):
        if abs(gap) < tol:
            return name
    raise ValueError(f"{xy} is on no cushion nose line")


def _translate(p, shift_pt: np.ndarray) -> np.ndarray:
    """A pooltool 3D point (x, y, z) moved by a 2D shift in pooltool's frame."""
    return np.array([p[0] + shift_pt[0], p[1] + shift_pt[1], p[2]], dtype=np.float64)


def _move_jaws(table: pt.Table, pockets: list, W: float) -> pt.Table:
    """Slide pooltool's 12 jaws to our jaw points (see make_table). Jaws are matched to ours automatically: the
    tangent point of every jaw circle, in our frame, lies on one nose line; it is paired with our jaw point on the
    same line that is nearest to it."""
    from attrs import evolve
    L = table.l
    ours = [(pk, xy, cushion) for pk in pockets for xy, cushion in zip(pk.jaws, pk.cushions)]
    linear, circular = dict(table.cushion_segments.linear), dict(table.cushion_segments.circular)
    side_shift = {}                                   # our side-pocket name -> shifts of its two jaws (pooltool frame)
    for cid, circle in table.cushion_segments.circular.items():
        jaw_id = cid[:-1]                                     # circle "4t" rounds jaw face "4"
        # the straight nose segment the circle is tangent to: the endpoint nearest to the circle's centre
        ends = [(float(np.hypot(*(getattr(seg, end)[:2] - circle.center[:2]))), sid, end)
                for sid, seg in table.cushion_segments.linear.items() if sid not in JAW_FACES
                for end in ("p1", "p2")]
        _, sid, end = min(ends)
        tangent = from_pooltool(getattr(table.cushion_segments.linear[sid], end)[:2], W)
        cushion = _cushion_of(tangent, L, W)
        pk, xy, _ = min((o for o in ours if o[2] == cushion), key=lambda o: abs(_along(o[1], cushion) - _along(tangent, cushion)))
        delta = _along(xy, cushion) - _along(tangent, cushion)
        shift_pt = velocity_to_pooltool((delta, 0.0) if cushion[0] == "y" else (0.0, delta))
        circular[cid] = evolve(circle, center=_translate(circle.center, shift_pt))
        face = linear[jaw_id]
        linear[jaw_id] = evolve(face, p1=_translate(face.p1, shift_pt), p2=_translate(face.p2, shift_pt))
        nose = linear[sid]
        linear[sid] = evolve(nose, **{end: _translate(getattr(nose, end), shift_pt)})
        if pk.kind == "side":
            side_shift.setdefault(pk.name, []).append(shift_pt)
    pocket_ids = pooltool_pocket_names(table)
    holes = {}
    for pid, hole in table.pockets.items():
        shifts = side_shift.get(pocket_ids[pid])
        shift = np.mean(shifts, axis=0) if shifts else np.zeros(2)
        holes[pid] = evolve(hole, center=_translate(hole.center, shift))
    out = table.copy()
    out.cushion_segments.linear, out.cushion_segments.circular, out.pockets = linear, circular, holes
    return out


def pooltool_pocket_names(table: pt.Table) -> dict:
    """{pooltool pocket id ('lb', 'lc', ...): our pocket name ('C0', ..., 'S-near', 'S-far')}, by position: each
    capture circle's centre, in our frame, goes to the nearest of the 6 nominal pocket places."""
    L, W = table.l, table.w
    nominal = {"C0": (0, 0), "C1": (L, 0), "C2": (L, W), "C3": (0, W), "S-near": (L / 2, 0), "S-far": (L / 2, W)}
    names = {}
    for pid, hole in table.pockets.items():
        xy = from_pooltool(hole.center[:2], W)
        names[pid] = min(nominal, key=lambda n: float(np.hypot(*(xy - np.asarray(nominal[n], float)))))
    return names


def playable(positions: dict, L: float, W: float, R: float, margin: float = 0.002) -> dict:
    """Measured centres made valid for pooltool: kept `margin` inside [R, L - R] x [R, W - R] (a ball that
    starts touching a cushion and moves into it would go through it: no collision is detected) and pushed
    apart where two balls overlap (`separate`)."""
    m = R + margin
    clipped = {k: np.array([np.clip(v[0], m, L - m), np.clip(v[1], m, W - m)], float) for k, v in positions.items()}
    return separate(clipped, R)


def simulate_shot(positions: dict, cue_id, shot: Shot, physics: Physics, table: pt.Table, R: float,
                  t_final: float | None = None) -> pt.System:
    """Simulate one shot. positions = {ball id: (x, y)} at rest, in our frame; `cue_id` is the struck ball
    (usually the cue ball, but the players sometimes struck an object ball). Returns the simulated pooltool
    System (time 0 = strike)."""
    W = table.w
    positions = playable(positions, table.l, W, R)
    balls = {str(bid): pt.Ball.create(str(bid), xy=to_pooltool(xy, W), R=R, **physics.ball_params())
             for bid, xy in positions.items()}
    cue = balls[str(cue_id)]
    v = velocity_to_pooltool(shot.velocity)
    speed = shot.speed
    # natural roll: the contact point does not slip, w = (z x v) / R; `roll` scales it, `side` adds spin about z
    w_roll = np.array([-v[1], v[0], 0.0]) / R
    cue.state.rvw[1] = [v[0], v[1], 0.0]
    cue.state.rvw[2] = shot.roll * w_roll + np.array([0.0, 0.0, shot.side * speed / R])
    cue.state.s = pt.constants.sliding
    system = pt.System(cue=pt.Cue(cue_ball_id=str(cue_id)), table=table, balls=balls)
    return pt.simulate(system, t_final=t_final)


def positions_at(system: pt.System, times) -> dict:
    """{ball id: (N, 2) positions in our frame} at the given times (s after the strike). After the end of
    the simulation the balls stay where they stopped; a pocketed ball keeps its pocket position."""
    times = np.clip(np.asarray(times, float), 0.0, system.t)
    out = {}
    for bid, ball in system.balls.items():
        states = pt.interpolate_ball_states(ball, times)
        out[bid] = from_pooltool(np.array([s.rvw[0][:2] for s in states]), system.table.w)
    return out


def event_table(system: pt.System) -> pd.DataFrame:
    """The simulated collisions (ball-ball, cushion, pocket) as a table: t (s after the strike), kind, balls,
    and for a pocket event the pocket's name in our frame (C0..C3, S-near, S-far; empty otherwise)."""
    rows = []
    names = pooltool_pocket_names(system.table)
    for e in system.events:
        kind = str(e.event_type)
        if kind.startswith("ball_"):
            name = {"ball_ball": "collision", "ball_pocket": "pocket"}.get(kind, "cushion")
            balls = e.ids if kind == "ball_ball" else e.ids[:1]
            pocket = names[e.ids[1]] if kind == "ball_pocket" else ""
            rows.append({"t": e.time, "kind": name, "balls": "+".join(balls), "pocket": pocket})
    return pd.DataFrame(rows, columns=["t", "kind", "balls", "pocket"])


def pocketed_balls(system: pt.System) -> dict:
    """{ball id: name of the pocket it fell into (our names)} for every ball pocketed in the simulation."""
    names = pooltool_pocket_names(system.table)
    return {e.ids[0]: names[e.ids[1]] for e in system.events if str(e.event_type) == "ball_pocket"}


# ------------------------------------------------------------------------------------------------
# Comparing with the tracks, and fitting
# ------------------------------------------------------------------------------------------------

def observations(tracks: pd.DataFrame, t_strike: float, t_until: float | None = None) -> pd.DataFrame:
    """The detections to compare with: columns ball (str track id), tau (s after the strike), x, y.
    Only detected frames (no filter predictions), from the strike to t_until."""
    d = tracks[tracks.detected & (tracks.t >= t_strike)]
    if t_until is not None:
        d = d[d.t <= t_until]
    return pd.DataFrame({"ball": d.track.astype(str).to_numpy(), "tau": (d.t - t_strike).to_numpy(),
                         "x": d.x_det.to_numpy(), "y": d.y_det.to_numpy()})


def trajectory_errors(system: pt.System, obs: pd.DataFrame) -> np.ndarray:
    """Distance (m) between each observed detection and the simulated position of that ball at that time."""
    err = np.empty(len(obs))
    for bid, idx in obs.groupby("ball").indices.items():
        sim = positions_at(system, obs.tau.to_numpy()[idx])[bid]
        err[idx] = np.hypot(sim[:, 0] - obs.x.to_numpy()[idx], sim[:, 1] - obs.y.to_numpy()[idx])
    return err


BOUNDS = {"roll": (-1.25, 1.25), "side": (-1.25, 1.25), "speed": (0.05, 12.0), "angle": (-360.0, 360.0)}
# Spin limits: a cue tip hitting the ball at an offset b from its centre gives w = 5 v b / (2 R^2); beyond
# b = R / 2 the tip slips (miscue), so |w| <= 1.25 v / R, i.e. |roll|, |side| <= 1.25.
# first steps of the simplex search: small enough to stay in the valley of the starting point
STEPS = {"speed": 0.05, "angle": 0.3, "roll": 0.1, "side": 0.1}


def fit_shot(positions: dict, cue_id, obs: pd.DataFrame, shot0: Shot, physics: Physics, table: pt.Table, R: float,
             free=("speed", "angle"), max_iter: int = 300) -> tuple[Shot, float]:
    """Nelder-Mead fit of the simulated shot to the tracked detections `obs` (`observations`).

    `free` names the shot parameters to adjust (speed, angle, roll, side); the others stay at shot0. The cost is
    the root mean square of the distance between every detection and the simulated ball at the same time. It is
    not smooth (a ball that just misses another changes everything downstream), which is why we use a simplex
    search and not gradients. Returns (shot, rms)."""
    free = tuple(free)

    def unpack(theta):
        return replace(shot0, **dict(zip(free, theta)))

    def cost(theta):
        if any(not BOUNDS[p][0] <= v <= BOUNDS[p][1] for p, v in zip(free, theta)):
            return 10.0                                           # outside the physical range
        e = trajectory_errors(simulate_shot(positions, cue_id, unpack(theta), physics, table, R), obs)
        return np.sqrt(float(e @ e) / len(e))

    theta0 = np.array([getattr(shot0, p) for p in free])
    steps = np.array([STEPS[p] for p in free])
    simplex = np.vstack([theta0] + [theta0 + steps[i] * np.eye(len(theta0))[i] for i in range(len(theta0))])
    res = minimize(cost, theta0, method="Nelder-Mead",
                   options=dict(initial_simplex=simplex, maxiter=max_iter * len(theta0), xatol=1e-4, fatol=1e-5))
    return unpack(res.x), float(res.fun)


# ------------------------------------------------------------------------------------------------
# Forecast from the first frames
# ------------------------------------------------------------------------------------------------

def line_fit_shot(obs: pd.DataFrame, cue_id, t_until: float) -> Shot:
    """First guess of the shot: a straight line x(tau), y(tau) fitted by least squares to the cue ball's
    detections up to t_until (before it hits anything it moves straight). Speed and direction only."""
    c = obs[(obs.ball == str(cue_id)) & (obs.tau <= t_until)]
    # With the fewest frames the cue ball may have a single detection time: the 2-parameter fit then has fewer
    # distinct points than unknowns and numpy warns (RankWarning). polyfit still returns its minimum-norm
    # least-squares solution, which the forecast has always used; the warning is silenced here, and only here.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", np.exceptions.RankWarning)
        vx = np.polyfit(c.tau, c.x, 1)[0]
        vy = np.polyfit(c.tau, c.y, 1)[0]
    return Shot.from_velocity(vx, vy)


def estimate_shot(positions: dict, cue_id, obs: pd.DataFrame, physics: Physics, table: pt.Table, R: float,
                  t_first_hit: float | None = None, n_stages: int = 4) -> Shot:
    """The shot that best explains the detections seen so far (`obs`: only the first frames after the strike).

    1. Before the cue ball's first collision we only see it move straight: the shot is its line fit (speed
       and direction). Its spin cannot be seen yet and stays 0.
    2. Once a collision is in the data, the spin starts to matter (it decides where the cue ball goes after
       the hit). Nelder-Mead on speed, direction, roll and side over a horizon that grows in `n_stages` steps
       from just after the first hit to the last frame seen: fitting the whole horizon at once often gets
       stuck, because a small change of direction can move a later collision to a different ball or miss it
       (the cost is not smooth); each stage starts from the previous one, which is already close.
    t_first_hit: time of the cue ball's first collision or cushion (s after the strike), from the tracker's
    events; None if not seen yet."""
    t_seen = float(obs.tau.max())
    if t_first_hit is None or t_seen < t_first_hit + 0.05:
        return line_fit_shot(obs, cue_id, t_seen)
    shot = line_fit_shot(obs, cue_id, t_first_hit - 0.01)
    t_start = t_first_hit + 0.1
    horizons = [t_seen] if t_seen <= t_start else list(np.geomspace(t_start, t_seen, n_stages))
    for k, horizon in enumerate(horizons):
        free = ("speed", "angle", "roll") if k == 0 else ("speed", "angle", "roll", "side")
        shot, _ = fit_shot(positions, cue_id, obs[obs.tau <= horizon + 1e-9], shot, physics, table, R, free=free)
    return shot


def forecast_job(args) -> dict:
    """One forecast, for multiprocessing.Pool.map: args = (method, shot index, shot_record, n_frames, physics,
    L, W, cushion height, R, pockets, events, event_window), method "strike" (forecast_after_frames) or "state"
    (forecast_from_state); pockets = the pocket geometry for make_table (list of pool.table.Pocket), events = the
    tracked events of the shot's clip (for `event_errors`).
    Returns one row: method, shot, n_frames, the errors and the estimated shot, the pocket scoring (errors_rest,
    pocket_ok, pocketed, pocket_seen: see score_forecast) and event_errors."""
    method, k, record, n, physics, L, W, h, R, pockets, events, event_window = args
    run = forecast_after_frames if method == "strike" else forecast_from_state
    out = run(record, n, physics, make_table(L, W, h, pockets=pockets), R, events=events, event_window=event_window)
    return dict(method=method, shot=k, n_frames=n, errors=out["errors"], estimate=out["shot"], final=out["final"],
                fit_rms=out["fit_rms"], seconds=out["seconds"], errors_rest=out["errors_rest"],
                pocket_ok=out["pocket_ok"], pocketed=out["pocketed"], event_errors=out.get("event_errors"),
                pocket_seen=out.get("pocket_seen", {}))


def score_forecast(record, final: dict, pocketed: dict, seen_potted=None) -> dict:
    """Score a forecast against what really happened, per ball (keys = track ids, as in record.final).

    The forecast of a ball is a rest position or a pocket (`pocketed`: ball id -> pocket name, from the
    simulation); so is the truth (record.final, and record.pocketed from the tracker's 'pocket' events):
      errors       {track: m}  distance forecast - real final position, for every ball with a real rest
                               position (a ball that the
                               simulation pockets is then measured at its pocket's capture circle, a made-up
                               position);
      errors_rest  {track: m}  the same, only for the balls at rest in BOTH (the honest cm error);
      pocket_ok    {track: bool} for every ball pocketed in the forecast or in reality: True if both put it in
                               the same pocket, False otherwise (pocketed in one and not in the other, or in
                               another pocket). Reported apart: no made-up distance enters the cm errors.
    A ball whose real outcome is unknown (record.final None and not in record.pocketed: lost) is not scored.
      pocket_seen  {track: pocket name}  the balls in `seen_potted` (ids, e.g. potted_before(record,
                               t_now)): already seen going into their pocket when the forecast was made (method B
                               from frame N). That is an OBSERVATION, not a forecast, so such a ball is left out of
                               pocket_ok (counting it True would reward every late forecast for what it has seen)
                               and has no position error (it has no rest position).
    seen_potted None (default) = none (method A)."""
    real_pockets = getattr(record, "pocketed", {}) or {}
    seen = {str(t) for t in (seen_potted or ())}
    errors, errors_rest, pocket_ok, pocket_seen = {}, {}, {}, {}
    for tid, xy in record.final.items():
        if str(tid) in seen and tid in real_pockets:
            pocket_seen[tid] = real_pockets[tid]
            continue
        sim_pocket = pocketed.get(str(tid))
        if xy is not None and str(tid) in final:
            errors[tid] = float(np.linalg.norm(final[str(tid)] - xy))
            if sim_pocket is None:
                errors_rest[tid] = errors[tid]
        if tid in real_pockets:
            pocket_ok[tid] = sim_pocket == real_pockets[tid]
        elif xy is not None and sim_pocket is not None:
            pocket_ok[tid] = False
    return dict(errors=errors, errors_rest=errors_rest, pocket_ok=pocket_ok, pocket_seen=pocket_seen)


def event_errors(record, events: pd.DataFrame, predict, t0: float = 0.0, t_seen: float | None = None,
                 window=(0.1, 0.2), min_move: float = 0.02, min_points: int = 2) -> pd.DataFrame:
    """The forecast's error just after each REAL event of each ball: the main result for chaotic shots.

    For every ball that moved (start-to-final distance > min_move, or pocketed / lost) and its own tracked events
    (collision or cushion, between the strike and the end of the shot; `events` = tracking.find_events rows),
    k = 1, 2, ...: the mean distance between its detections in [tau_k + window[0], tau_k + window[1]] (tau_k = time
    of its k-th event after the strike, from the t column, never frame / 60) and the forecast position at the same
    times; k = 0 for the struck ball only: the same window after the strike (an object ball before its first
    event is at rest, its error would be ~0 by construction). The window is cut 0.02 s before the ball's next event
    (the error after k must not include event k + 1) and needs `min_points` detections, otherwise no row.
    We compare at EQUAL TIME, not by matching events: once the simulated ball takes another path (misses a ball,
    hits another cushion) its events no longer correspond to the real ones, while the position at a given time is
    always defined, and an early divergence is then counted against every later k.
    predict(ball id, taus) -> (len(taus), 2) forecast positions at times tau after the strike (our frame; None if
    the forecast has no such ball); t0: the
    first time the forecast covers (method B starts from the state at t_now: windows before t0 are observations,
    not forecasts, and get error nan). t_seen: last time seen by the forecast; in_fit = the window starts before
    it (part of the error there is a fit residual, not a prediction).
    Returns rows: track, cls, k, n_events (the ball's total collisions + cushions in the shot), t_eval (mean tau of
    the window), error_m, in_fit."""
    cols = ["track", "cls", "k", "n_events", "t_eval", "error_m", "in_fit"]
    t_end = record.t_rest if np.isfinite(record.t_rest) else record.tracks.t.max()
    ev = events[events.kind.isin(["collision", "cushion"]) & (events.t > record.t_strike + 1e-3)
                & (events.t <= t_end + 1e-6)]
    cls_of = record.tracks.groupby("track").cls.first()
    obs = observations(record.tracks, record.t_strike, t_end)
    rows = []
    for tid, p0 in record.start.items():
        fin = record.final.get(tid)
        if fin is not None and np.linalg.norm(np.asarray(fin) - np.asarray(p0)) <= min_move:
            continue
        taus = sorted((ev[ev.track == tid].t - record.t_strike).tolist())
        marks = ([(0, 0.0)] if tid == record.struck else []) + [(k + 1, t) for k, t in enumerate(taus)]
        o = obs[obs.ball == str(tid)]
        for k, tk in marks:
            later = [t for t in taus if t > tk + 1e-6]
            hi = min(tk + window[1], later[0] - 0.02 if later else np.inf)
            w = o[(o.tau >= tk + window[0]) & (o.tau <= hi)]
            if len(w) < min_points:
                continue
            tw = w.tau.to_numpy()
            if tw.min() < t0 - 1e-9:
                err = np.nan
            else:
                p = predict(str(tid), tw)
                if p is None:                      # the forecast does not have this ball
                    continue
                p = np.asarray(p, float)
                err = float(np.mean(np.hypot(p[:, 0] - w.x.to_numpy(), p[:, 1] - w.y.to_numpy())))
            rows.append(dict(track=tid, cls=cls_of.get(tid, "?"), k=k, n_events=len(taus), t_eval=float(tw.mean()),
                             error_m=err, in_fit=bool(t_seen is not None and tw.min() <= t_seen + 1e-9)))
    return pd.DataFrame(rows, columns=cols)


def _system_predictor(system: pt.System, t_offset: float = 0.0):
    """predict(ball id, taus) for event_errors from a simulated System whose time 0 is t_offset after the strike."""
    def predict(bid, taus):
        return positions_at(system, np.asarray(taus, float) - t_offset).get(str(bid))
    return predict


def forecast_after_frames(shot_record, n_frames: int, physics: Physics, table: pt.Table, R: float,
                          fps: float = 60.0, events: pd.DataFrame | None = None, event_window=(0.1, 0.2)) -> dict:
    """The forecast made after seeing `n_frames` frames after the strike of one tracked shot
    (tracking.ShotRecord), and its error against where the balls really stopped.
    Returns {shot (the estimate), final (forecast positions), errors {track id: m}, fit_rms (m, on the frames
    seen), seconds (compute time)}, plus the pocket scoring of `score_forecast`: pocketed (forecast: ball id ->
    pocket name), errors_rest, pocket_ok. The simulation's pockets are those of `table` (make_table(pockets=)).
    Online rule: the struck ball's first hit is used only if it has already been seen. If the struck ball has
    fewer than 2 detections so far, there is nothing to estimate: shot = None and the forecast is the start
    positions. The struck ball starts at its rest position (the median of its resting detections).
    events (optional, the tracked events of the clip): also return event_errors (see `event_errors`)."""
    t0 = time.time()
    obs = observations(shot_record.tracks, shot_record.t_strike)
    t_seen = n_frames / fps
    seen = obs[obs.tau <= t_seen + 1e-9]
    positions = {str(tid): xy for tid, xy in shot_record.start.items()}
    if (seen.ball == str(shot_record.struck)).sum() < 2:
        # the struck ball has not been seen moving yet (e.g. lost against the near cushion): no estimate,
        # the forecast is "everything stays where it is"
        score = score_forecast(shot_record, positions, {})
        out = dict(shot=None, final=positions, fit_rms=np.nan, seconds=time.time() - t0, pocketed={}, **score)
        if events is not None:
            out["event_errors"] = event_errors(shot_record, events, lambda b, ts: np.tile(positions[b], (len(ts), 1)),
                                               t_seen=t_seen, window=event_window)
        return out
    t_hit = shot_record.first_hit if shot_record.first_hit <= seen.tau.max() else None
    shot = estimate_shot(positions, shot_record.struck, seen, physics, table, R, t_first_hit=t_hit)
    system = simulate_shot(positions, shot_record.struck, shot, physics, table, R)
    final = {bid: xy[0] for bid, xy in positions_at(system, [np.inf]).items()}
    fit_rms = float(np.sqrt(np.mean(trajectory_errors(system, seen) ** 2)))
    pocketed = pocketed_balls(system)
    score = score_forecast(shot_record, final, pocketed)
    out = dict(shot=shot, final=final, fit_rms=fit_rms, seconds=time.time() - t0, pocketed=pocketed, **score)
    if events is not None:
        out["event_errors"] = event_errors(shot_record, events, _system_predictor(system), t_seen=t_seen,
                                           window=event_window)
    return out


# ------------------------------------------------------------------------------------------------
# Physics measured directly on the tracks
# ------------------------------------------------------------------------------------------------

def free_rolls(tracks: pd.DataFrame, events: pd.DataFrame, skip: float = 0.3, min_duration: float = 0.5,
               v_rest: float = 0.05, g: float = 9.81) -> pd.DataFrame:
    """Every stretch where a ball rolls freely: from `skip` s after an event (the ball may still slide,
    the filter has just restarted) to the next event or to the moment it stops (a 'stop' event, or the first
    detected row slower than v_rest).
    Per stretch: the deceleration a (slope of a line fitted to the filtered speed; a rolling ball slows down at
    the constant rate a = u_r g, so u_r = a / g) and, for the stretches that end with the ball stopping, the
    stopping distance d (path length of the detections) and the friction that would give it,
    u = v0^2 / (2 g d). The second number is what the forecast needs: where the ball ends depends on d."""
    rows = []
    for tid, d in tracks.groupby("track"):
        ev = events[(events.track == tid) & (events.kind != "stop")].t.sort_values().to_list()
        stops = events[(events.track == tid) & (events.kind == "stop")].t.sort_values().to_list()
        for a, b in zip(ev, ev[1:] + [np.inf]):
            stop = next((s for s in stops if a < s <= b), None)
            end = min(b - 0.05, stop if stop is not None else np.inf)
            seg = d[d.detected & (d.t > a + skip) & (d.t < end)]
            slow = np.flatnonzero(seg.speed.to_numpy() < v_rest)
            if len(slow) and stop is None and slow[0] > 0:        # stopped without a 'stop' event
                stop = float(seg.t.iloc[slow[0]])
            if len(slow):
                seg = seg.iloc[:slow[0]]
            if len(seg) < 10 or seg.t.iloc[-1] - seg.t.iloc[0] < min_duration or seg.speed.iloc[0] < 2 * v_rest:
                continue
            slope = np.polyfit(seg.t, seg.speed, 1)[0]
            row = dict(track=tid, cls=d.cls.iloc[0], t_from=seg.t.iloc[0], t_to=seg.t.iloc[-1],
                       v0=float(seg.speed.iloc[0]), decel=-float(slope), u_r_decel=-float(slope) / g,
                       stops=stop is not None, distance=np.nan, u_r_distance=np.nan)
            if stop is not None:
                rest = d[d.detected & (d.t >= seg.t.iloc[0]) & (d.t <= stop + 0.1)]
                path = float(np.hypot(np.diff(rest.x), np.diff(rest.y)).sum())  # filtered positions: less noise
                row.update(distance=path, u_r_distance=row["v0"] ** 2 / (2 * g * path))
            rows.append(row)
    return pd.DataFrame(rows)


def measured_bounces(tracks: pd.DataFrame, events: pd.DataFrame, max_gap: int = 3,
                     min_normal_speed: float = 0.15) -> pd.DataFrame:
    """Every tracked cushion bounce, in the cushion's frame: incoming (normal, tangential) velocity from a
    line fit over up to 0.25 s before, outgoing velocity just after (0.01-0.1 s) and later (0.3-0.45 s, if
    no other event comes first). `rolled_in` = the ball had rolled for > 0.4 s before (topspin), otherwise it
    is taken as sliding without spin (just after a strike or a collision). Bounces with more than `max_gap`
    frames missing around them are skipped, and so are grazing bounces (incoming normal speed below
    `min_normal_speed`) and the ones where the ball comes out faster than it went in (another ball was
    involved)."""
    from pool.tracking import fit_motion
    rows = []
    for _, e in events[(events.kind == "cushion") & (events.gap_frames <= max_gap)].iterrows():
        d = tracks[tracks.track == e.track]
        others = events[(events.track == e.track) & (events.kind != "stop")]
        t_prev = others[others.t < e.t - 1e-6].t.max()
        t_next = others[others.t > e.t + 1e-6].t.min()
        t_prev = -np.inf if np.isnan(t_prev) else t_prev
        t_next = np.inf if np.isnan(t_next) else t_next
        fits = [fit_motion(d, max(e.t - 0.25, t_prev + 0.05), e.t - 0.01, e.t),
                fit_motion(d, e.t + 0.01, min(e.t + 0.1, t_next - 0.01), e.t),
                fit_motion(d, e.t + 0.3, e.t + 0.45, e.t) if t_next > e.t + 0.45 else None]
        if fits[0] is None or fits[1] is None:
            continue
        n = 0 if e.detail[0] == "x" else 1                     # normal axis of the cushion
        v_in = fits[0][1]
        t_sign = np.sign(v_in[1 - n]) or 1.0                   # tangential axis oriented along the incoming motion

        def components(v):
            return abs(v[n]), v[1 - n] * t_sign

        if abs(v_in[n]) < min_normal_speed or np.linalg.norm(fits[1][1]) > 1.05 * np.linalg.norm(v_in):
            continue
        row = dict(track=e.track, cls=e.cls, t=e.t, wall=e.detail, rolled_in=bool(e.t - t_prev > 0.4))
        for name, f in zip(("in", "after", "later"), fits):
            vn, vt = components(f[1]) if f is not None else (np.nan, np.nan)
            row[f"vn_{name}"], row[f"vt_{name}"] = vn, vt
        rows.append(row)
    return pd.DataFrame(rows)


def bounce_response(table: pt.Table, R: float, physics: Physics, v_normal: float, v_tangent: float,
                    rolling: bool, after=(0.055, 0.375), lead: float | None = None) -> list[tuple[float, float]]:
    """One ball sent into a cushion in pooltool: incoming (normal, tangential) velocity, rolling (topspin of
    a ball that has rolled for a while) or sliding without spin (an object ball just after a collision).
    Returns its (normal, tangential) velocity `after` seconds after the bounce: the same quantities the
    tracker measures (line fits on 0.01-0.1 s and 0.3-0.45 s after the bounce).
    lead (s, optional): the incoming velocity is the one measured `lead` seconds BEFORE the contact (the mean
    time of the line-fit window); the ball then starts v_normal * lead from the cushion, so that pooltool
    applies the friction of that last stretch as well. Default: the ball starts 5 cm before the cushion."""
    # start 5 cm from a long cushion (x = w in pooltool's frame), a quarter of the length (away from the
    # side pocket): close enough that friction does not change the incoming speed before the contact
    gap = 0.05 if lead is None else max(0.005, v_normal * lead)
    ball = pt.Ball.create("b", xy=(table.w - R - gap, table.l / 4), R=R, **physics.ball_params())
    v = np.array([v_normal, v_tangent, 0.0])
    ball.state.rvw[1] = v
    ball.state.rvw[2] = np.array([-v[1], v[0], 0.0]) / R if rolling else np.zeros(3)
    ball.state.s = pt.constants.rolling if rolling else pt.constants.sliding
    t_final = 1.5 if lead is None else 1.5 + lead
    system = pt.simulate(pt.System(cue=pt.Cue(cue_ball_id="b"), table=table, balls={"b": ball}), t_final=t_final)
    t_hit = next(e.time for e in system.events if "cushion" in str(e.event_type))
    states = pt.interpolate_ball_states(system.balls["b"], [t_hit + a for a in after], extrapolate=True)
    return [(-s.rvw[1][0], s.rvw[1][1]) for s in states]


def cushion_grid(bounces: pd.DataFrame, table: pt.Table, R: float, physics: Physics, e_c_values, f_c_values) -> pd.DataFrame:
    """For every (e_c, f_c): RMS difference (m/s) between the measured outgoing velocities (normal and
    tangential, just after and later) and pooltool's for the same incoming velocity and spin state."""
    rows = []
    for e_c in e_c_values:
        for f_c in f_c_values:
            ph = replace(physics, e_c=e_c, f_c=f_c)
            diff = []
            for _, b in bounces.iterrows():
                (an, at), (ln, lt) = bounce_response(table, R, ph, b.vn_in, b.vt_in, b.rolled_in)
                diff += [an - b.vn_after, at - b.vt_after]
                if np.isfinite(b.vn_later):
                    diff += [ln - b.vn_later, lt - b.vt_later]
            rows.append(dict(e_c=e_c, f_c=f_c, rms=float(np.sqrt(np.mean(np.square(diff))))))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------
# Forecast from the current tracked state
# ------------------------------------------------------------------------------------------------

def separate(positions: dict, R: float, gap: float = 0.0005) -> dict:
    """Push apart balls closer than 2 R + gap (measured centres of touching balls can be a millimetre too close,
    and pooltool would treat an overlap as a collision at t = 0). Each pair moves symmetrically along the line
    of centres; a few passes settle clusters."""
    pos = {k: np.asarray(v, float).copy() for k, v in positions.items()}
    keys = list(pos)
    for _ in range(10):
        moved = False
        for i, a in enumerate(keys):
            for b in keys[i + 1:]:
                d = pos[b] - pos[a]
                dist = float(np.linalg.norm(d))
                if dist < 2 * R + gap:
                    push = (2 * R + gap - dist) / 2 * (d / dist if dist > 1e-9 else np.array([1.0, 0.0]))
                    pos[a] -= push
                    pos[b] += push
                    moved = True
        if not moved:
            break
    return pos


def simulate_from_state(state: dict, physics: Physics, table: pt.Table, R: float) -> pt.System:
    """Simulate from a snapshot of the table: state = {ball id: (x, y, vx, vy, rolling)} in our frame.
    A moving ball is given natural roll (w = z x v / R) if `rolling`, otherwise no spin (it slides: an
    object ball just after a collision). Balls slower than 5 cm/s are at rest."""
    W = table.w
    positions = playable({bid: s[:2] for bid, s in state.items()}, table.l, W, R)
    balls = {}
    for bid, (x, y, vx, vy, rolling) in state.items():
        ball = pt.Ball.create(str(bid), xy=to_pooltool(positions[bid], W), R=R, **physics.ball_params())
        v = velocity_to_pooltool((vx, vy))
        if np.hypot(*v) >= 0.05:
            ball.state.rvw[1] = [v[0], v[1], 0.0]
            if rolling:
                ball.state.rvw[2] = np.array([-v[1], v[0], 0.0]) / R
                ball.state.s = pt.constants.rolling
            else:
                ball.state.s = pt.constants.sliding
        balls[str(bid)] = ball
    any_id = next(iter(balls))
    # V0 = 0: pooltool strikes the cue ball with the stick at t = 0 when the system has no energy
    # (pooltool.evolution.event_based.simulate.get_next_stick_ball_collision: no energy and V0 > 0). With the
    # default V0 = 2 m/s, a state where every ball is at rest (method B after the shot is over) would launch ball
    # `any_id` at 2 m/s. With V0 = 0 a state at rest stays at rest; a state with a moving ball is not affected
    # (the stick is only used when there is no energy).
    return pt.simulate(pt.System(cue=pt.Cue(cue_ball_id=any_id, V0=0.0), table=table, balls=balls))


def ended_tracks(tracks: pd.DataFrame, t_abs: float, tol: float = 0.05) -> list:
    """Ids (str) of the tracks that have rows up to t_abs (absolute time, s) but none in the last `tol` s before it
    (or before the end of all the tracks, if t_abs is later): tracks that had ENDED by t_abs.
    Why these numbers. A live track has a row on every frame (the Kalman filter's row, also while it coasts
    through a detection gap), so a gap in the detections does not end it; tol = 0.05 s (3 frames at 60 fps)
    covers the sub-frame offset of t_abs and a frame dropped by the phone. The tracks of a shot
    (tracking.ShotRecord.tracks) all stop together ~0.3 s after the last ball rests: past that end, only a track
    that ended BEFORE the others counts, so the balls at rest are not 'ended'. A track that starts after t_abs
    is not ended (it has no rows up to t_abs).
    An ended track is a ball pocketed (record.pocketed) or lost (record.lost), or a track that a later one
    continues (a new id after a long gap): only `potted_before` decides that it is in a pocket."""
    if not len(tracks):
        return []
    until = min(float(t_abs), float(tracks.t.max()))
    last = tracks[tracks.t <= t_abs + 1e-9].groupby("track").t.max()
    return sorted(str(tid) for tid, t in last.items() if t < until - tol)


def potted_before(record, t_abs: float, tol: float = 0.05) -> dict:
    """{track id (str): pocket name} of the balls already in a pocket at absolute time t_abs: their track ended
    (ended_tracks) AND the tracker saw it end in a pocket (record.pocketed, from 'pocket' events). The pocket
    time is the end of the track (the 'pocket' event is placed there). A lost ball or a ball whose track merely
    paused is not potted."""
    pockets = {str(t): p for t, p in (getattr(record, "pocketed", {}) or {}).items()}
    return {b: pockets[b] for b in ended_tracks(record.tracks, t_abs, tol) if b in pockets}


def tracked_state(record, t_now: float, settle: float = 0.25, window: float = 0.1,
                  drop_potted: bool = True) -> dict:
    """Every ball at time t_now, from the tracks (causal: only detections up to t_now are used):
    {track id: (x, y, vx, vy, rolling)}.
    drop_potted (default True): a ball already in a pocket at t_now (`potted_before`) is not on the table, so it
    is not in the state. With drop_potted=False every track with a row up to t_now is in it: a ball potted earlier
    is put back at its last tracked row (in the pocket mouth) with its last velocity, and the simulation from the
    state moves it again (and can make it hit other balls). A lost ball (track ended elsewhere) is kept at its
    last row.
    Position and velocity: the Kalman filter's, except right after a jump (event), where the filter has just
    restarted and its velocity is a two-point difference: there, a straight line fitted to the detections since
    the jump (if there are at least 3; otherwise the filter's value is kept).
    `rolling` = no jump in the last `settle` seconds (a ball has had time to roll)."""
    from pool.tracking import fit_motion
    state = {}
    gone = potted_before(record, t_now) if drop_potted else {}
    for tid, d in record.tracks.groupby("track"):
        if str(tid) in gone:
            continue
        d = d[d.t <= t_now + 1e-9]
        if not len(d):
            continue
        row = d.iloc[-1]
        x, y, vx, vy = row.x, row.y, row.vx, row.vy
        jumps = d[d.jumped].t
        last_jump = jumps.iloc[-1] if len(jumps) else -np.inf
        if t_now - last_jump < window:
            fit = fit_motion(d, last_jump, t_now, t_ref=t_now)
            if fit is not None and (d.detected & (d.t >= last_jump)).sum() >= 3:
                (x, y), (vx, vy) = fit
        state[str(tid)] = (x, y, vx, vy, bool(t_now - last_jump > settle))
    return state


def forecast_from_state(record, n_frames: int, physics: Physics, table: pt.Table, R: float, fps: float = 60.0,
                        events: pd.DataFrame | None = None, event_window=(0.1, 0.2)) -> dict:
    """Forecast after n_frames frames by simulating from the tracked state at that moment (instead of from the
    strike). Before the struck ball's first hit its tracked velocity is still noisy, so the shot estimate from
    the strike (line fit) is used instead (forecast_after_frames). Same output as forecast_after_frames; with
    `events`, event_errors are nan for windows before t_now (those are observations here, not forecasts).
    A ball already potted at t_now (`potted_before`) is not simulated (tracked_state(drop_potted=True)) and is
    scored as an observed pot: output `pocket_seen` {track: pocket}, not in pocket_ok, no position error
    (score_forecast(seen_potted=))."""
    t0 = time.time()
    t_now = n_frames / fps
    if not np.isfinite(record.first_hit) or t_now < record.first_hit:
        out = forecast_after_frames(record, n_frames, physics, table, R, fps, events=events,
                                    event_window=event_window)
        return {**out, "seconds": time.time() - t0}
    seen_potted = potted_before(record, record.t_strike + t_now)
    state = tracked_state(record, record.t_strike + t_now)            # without the balls in seen_potted
    system = simulate_from_state(state, physics, table, R)
    final = {bid: xy[0] for bid, xy in positions_at(system, [np.inf]).items()}
    pocketed = pocketed_balls(system)
    score = score_forecast(record, final, pocketed, seen_potted=seen_potted)
    out = dict(shot=None, final=final, fit_rms=np.nan, seconds=time.time() - t0, pocketed=pocketed, **score)
    if events is not None:
        out["event_errors"] = event_errors(record, events, _system_predictor(system, t_now), t0=t_now, t_seen=t_now,
                                           window=event_window)
    return out


# ------------------------------------------------------------------------------------------------
# A forecast with its simulated trajectories (figures)
# ------------------------------------------------------------------------------------------------

@dataclass
class ForecastPaths:
    """One forecast made after `n_frames` frames, with the simulated trajectories (table frame, metres).
    tau: (T,) sample times in s after the strike (they start at tau0: 0 for method A, N / fps for method B
    from the tracked state); paths: ball id -> (T, 2); final: ball id -> (x, y) rest position (or the pocket
    position for a ball the forecast pockets); pocketed: ball id -> pocket name.
    errors / errors_rest / pocket_ok: score_forecast against the real outcome (m)."""
    method: str                                   # "strike" (A) or "state" (B)
    n_frames: int
    tau0: float
    tau: np.ndarray
    paths: dict
    final: dict
    pocketed: dict
    errors: dict = field(default_factory=dict)
    errors_rest: dict = field(default_factory=dict)
    pocket_ok: dict = field(default_factory=dict)
    shot: Shot | None = None                      # the estimated shot, method A only


def _sample_times(system: pt.System, dt: float) -> np.ndarray:
    """Regular samples every dt plus every event time (sharp corners at the cushions and collisions)."""
    events = [e.time for e in system.events if np.isfinite(e.time) and 0 <= e.time <= system.t]
    t = np.concatenate([np.arange(0.0, system.t, dt), events, [system.t]])
    return np.unique(np.round(t, 9))


def forecast_paths(record, n_frames: int, method: str, physics: Physics, table: pt.Table, R: float,
                   fps: float = 60.0, dt: float = 1 / 120) -> ForecastPaths:
    """The forecast of one tracked shot (tracking.ShotRecord) after n_frames, as the pipeline makes it
    (forecast_after_frames for method "strike", forecast_from_state for "state", same arguments), plus its
    simulated trajectories. Both forecasts are deterministic, so the trajectories are recovered by running the
    same simulation again with what they used:
      A  the estimated shot from the start positions (simulate_shot, time 0 = the strike);
      B  the tracked state at tau_N = N / fps (simulate_from_state, time 0 = tau_N); before the struck ball's
         first hit B falls back on A, and so does this function."""
    run = forecast_after_frames if method == "strike" else forecast_from_state
    out = run(record, n_frames, physics, table, R, fps)
    positions = {str(tid): np.asarray(xy, float) for tid, xy in record.start.items()}
    tau_n = n_frames / fps
    system, tau0 = None, 0.0
    if method == "state" and np.isfinite(record.first_hit) and tau_n >= record.first_hit:
        state = tracked_state(record, record.t_strike + tau_n)
        system, tau0 = simulate_from_state(state, physics, table, R), tau_n
    elif out["shot"] is not None:
        system = simulate_shot(positions, record.struck, out["shot"], physics, table, R)
    if system is None:                            # nothing estimated yet: the forecast is "nothing moves"
        tau = np.array([0.0, 1e-3])
        paths = {b: np.vstack([xy, xy]) for b, xy in positions.items()}
    else:
        rel = _sample_times(system, dt)
        paths = positions_at(system, rel)
        tau = tau0 + rel
    return ForecastPaths(
        method=method, n_frames=int(n_frames), tau0=float(tau0), tau=np.asarray(tau, float),
        paths={str(b): np.asarray(p, float) for b, p in paths.items()},
        final={str(b): np.asarray(v, float) for b, v in out["final"].items()},
        pocketed={str(b): str(p) for b, p in out["pocketed"].items()},
        errors={str(k): float(v) for k, v in out["errors"].items()},
        errors_rest={str(k): float(v) for k, v in out["errors_rest"].items()},
        pocket_ok={str(k): bool(v) for k, v in out["pocket_ok"].items()}, shot=out["shot"])
