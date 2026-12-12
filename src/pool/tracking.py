"""Tracking: from per-frame detections to one trajectory per ball, plus the events of the shot.

Everything here is FROM SCRATCH (numpy only), in TABLE coordinates (metres, ball-centre plane): the
detections are first mapped with pixel_to_table, so that "constant velocity" is a physical statement
(in pixels, perspective makes a uniformly rolling ball accelerate).

1. Kalman filter, constant-velocity model, one per ball (`KalmanCV`)
       state   s = (x, y, vx, vy)                    measurement  z = (x, y) = H s + noise(R)
       predict s' = F s,   P' = F P F^T + Q          F = [[I, dt I], [0, I]]
       update  nu = z - H s'            (innovation)
               S  = H P' H^T + R        (its covariance)
               K  = P' H^T S^-1         (gain)
               s  = s' + K nu,   P = (I - K H) P'
   Q is the "white acceleration" noise: an unknown constant acceleration a ~ N(0, sigma_a^2) during each
   step moves the ball by a dt^2 / 2 and changes its speed by a dt, so
       Q = sigma_a^2 [[dt^4/4 I, dt^3/2 I], [dt^3/2 I, dt^2 I]].
   It stands for what the model ignores between two frames: friction (0.1-0.3 m/s^2 rolling, ~2 sliding).

2. Association, nearest neighbour with a gate (`Tracker.step`)
   d^2 = nu^T S^-1 nu (Mahalanobis distance) follows a chi-square law with 2 degrees of freedom when the
   detection really is the predicted ball, so d^2 < 13.8 keeps 99.9 % of the true matches. All (track,
   detection) pairs inside the gate are sorted by d^2 and accepted greedily.

3. Events = the model breaks (`Tracker.step`, second pass)
   A cue strike, a ball-ball collision or a cushion bounce changes the velocity within one frame. The
   detection then falls outside the gate but stays within physical reach of the ball's last position
   (v_max dt). Such a pair is a JUMP: the filter restarts at the detection with an unknown velocity, and the
   jump is recorded. `find_events` then fits a straight line to the detections before and after the jump,
   places the event where the two lines meet (a sub-frame time) and names it: start, collision, cushion.
   With the pocket geometry (pool.table), a track that ENDS while its ball moves into a pocket's mouth is a
   'pocket' event (`pocket_event`); one that ends while moving elsewhere is a lost ball.

4. Track life: a new detection starts a tentative track; it is confirmed after `n_confirm` detections
   and dropped after `max_lost_s` without one (tentative: after `max_lost_tentative` frames).

5. Optional guards against clutter (all OFF by default: the tracker above).
   What goes wrong without them (shot_002): the player's hand, under warm light, is detected as a "cue" (and
   "red") ball with a low arc support; the real cue ball is missed at the image edges (it images as an
   ellipse); a track that jumped onto a wrong detection restarts with an unknown velocity, its gate grows to
   0.5-1.5 m, and pass 1 (which ignores the class) then gives it another ball's detection: the cue track takes
   the red's detection, gets v = jump / dt ~ 6-8 m/s from the Kalman update and coasts off the table.
     score_floor   drop detections whose arc support is below a per-class floor (`track_detections`); with
                   floor_supported, such a weak detection is kept when a confident track of a compatible class
                   predicts it there (`Tracker._supported`), and only that track may take it.
     one_cue       one cue ball per frame: keep the cue detection that is the most probable cue ball given its
                   appearance AND the cue track's prediction (`Tracker._one_cue`). Its jumps (pass 2) may also
                   land on a "yellow" detection: the struck white ball is often read yellow when blurred.
     class_gate    pass 1 only pairs compatible classes (a cue track may take "yellow": the white ball is often
                   read as yellow under warm light).
     guard_uncertain  a restarted / coasting track (bloated covariance) only takes detections within physical
                   reach, and only AFTER the confident tracks have taken theirs; a coasting track stops at the
                   cushion nose line (a ball cannot pass it), except in a pocket's mouth. Use class_gate only
                   together with it: alone, a hand-born red track that coasts onto the red ball shares its
                   detections with the red's own track (two tracks, one ball) instead of starving.
     rest_priority a detection within rest_radius of a resting ball's recent median goes to that ball first,
                   with the measurement noise of that ball's own scatter (a circle fit that flips between two
                   solutions 6-12 mm apart at the image edge).

Data cases cited in the docstrings: clip `_3` = video 20261110_124557_3 of session 2026-11-10_redyellow_tripod;
the match = session 2026-11-27_redyellow_tripod; shot_002 = the validation video of session
2026-12-02_redyellow_tripod.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

H_POS = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])     # measurement matrix: we observe the position only
CHI2_2DOF = {0.99: 9.21, 0.999: 13.82}                 # P(d^2 < value) for 2 degrees of freedom


@dataclass
class TrackerParams:
    sigma_z: float = 0.002            # detection noise per axis (m); measured on resting balls
    sigma_a: float = 0.3              # unmodelled acceleration (m/s^2); see Q above
    gate: float = CHI2_2DOF[0.999]    # association gate on d^2
    v_max: float = 8.0                # fastest ball we expect (m/s): reach of a jump, initial velocity spread
    reach_margin: float = 0.02        # m added to the reach v_max dt of a jump
    v_rest: float = 0.05              # below this filtered speed (m/s) a track counts as at rest
    rest_reach_s: float = 0.05        # a resting track can jump at most v_max * this (3 frames at 60 fps)
    n_confirm: int = 5                # detections needed to confirm a track
    max_lost_tentative: int = 2       # frames a tentative track survives without a detection
    max_lost_s: float = 1.0           # seconds a confirmed track survives without a detection
    merge_radius: float = 0.03        # no new track closer than this to an existing one (duplicate circles)
    # --- clutter guards (module docstring, section 5; all optional, off by default)
    score_floor: dict | None = None   # class -> minimum detection score (arc support), e.g. SCORE_FLOORS
    floor_supported: bool = False     # score_floor keeps a weak detection that a confident track supports
                                      # (Tracker._supported); off = weak detections are dropped before tracking
    one_cue: bool = False             # at most one cue detection per frame (Tracker._one_cue)
    cue_class: str = "cue"
    appearance_s0: float = 0.46       # one_cue: score where a cue detection is as likely the ball as clutter ...
    appearance_slope: float = 70.0    # ... and the slope of log(p_real / p_false) per unit of score ...
    appearance_cap: float = 8.0       # ... bounded to +-this (both fitted on the labelled shot_002)
    class_gate: bool = False          # pass 1 pairs only compatible classes (COMPATIBLE)
    guard_uncertain: bool = False     # reach cap + confident tracks first + coasting stops at the cushions
    uncertain_sigma: float = 0.01     # m: a track whose predicted position sigma exceeds this is "uncertain"
    table: tuple | None = None        # (L, W, R): the box [R, L - R] x [R, W - R] of ball centres (cushion stop)
    pocket_centres: tuple = ()        # (x, y) of the pocket centres: no cushion stop within pocket_radius of one
    pocket_radius: float = 0.10       # m
    coast_frames: int = 3             # the cushion stop applies after this many frames without a detection
    rest_priority: bool = False       # a resting ball keeps its place (Tracker._rest_claims)
    rest_window: float = 0.5          # s of detections that define the rest point (median)
    rest_radius: float = 0.015        # m: a detection this close to the rest point belongs to the resting ball ...
    rest_seen_tol: float = 0.005      # ... if it is also within this of a place where the ball was seen at rest
    rest_min_points: int = 5


SCORE_FLOORS = {"cue": 0.42, "red": 0.42, "yellow": 0.42}   # labelled shot_002: cue score < 0.42
                                                            # removes 94.5 % of the false cue detections and 0.3 %
                                                            # of the real ones; no floor for "black" (the hybrid
                                                            # detector's black has its own score scale)
COMPATIBLE = {"cue": ("cue", "yellow")}                     # class_gate: other classes take their own class only


# ------------------------------------------------------------------------------------------------
# 1. Kalman filter (constant velocity)
# ------------------------------------------------------------------------------------------------

def transition(dt: float) -> np.ndarray:
    """F: x += vx dt, y += vy dt, velocity unchanged."""
    F = np.eye(4)
    F[0, 2] = F[1, 3] = dt
    return F


def process_noise(dt: float, sigma_a: float) -> np.ndarray:
    """Q for a random constant acceleration during the step: G G^T sigma_a^2 with G = (dt^2/2, dt) per axis."""
    G = np.array([[dt ** 2 / 2, 0], [0, dt ** 2 / 2], [dt, 0], [0, dt]])
    return sigma_a ** 2 * G @ G.T


class KalmanCV:
    """Constant-velocity Kalman filter of one ball. State s = (x, y, vx, vy), covariance P."""

    def __init__(self, xy, sigma_z: float, sigma_a: float, sigma_v0: float):
        self.sigma_a = sigma_a
        self.R = sigma_z ** 2 * np.eye(2)
        self.sigma_v0 = sigma_v0
        self.restart(xy)

    def restart(self, xy, v=(0.0, 0.0)) -> None:
        """Start (again) at a detection: position known to sigma_z, velocity unknown (sigma_v0)."""
        self.s = np.array([xy[0], xy[1], v[0], v[1]], float)
        self.P = np.diag([0.0, 0.0, self.sigma_v0 ** 2, self.sigma_v0 ** 2])
        self.P[:2, :2] = self.R

    def predict(self, dt: float) -> None:
        F = transition(dt)
        self.s = F @ self.s
        self.P = F @ self.P @ F.T + process_noise(dt, self.sigma_a)

    def innovation(self, z) -> tuple[np.ndarray, np.ndarray, float]:
        """(nu, S, d^2): how far the detection z is from the prediction, and in units of its uncertainty."""
        nu = np.asarray(z, float) - H_POS @ self.s
        S = H_POS @ self.P @ H_POS.T + self.R
        return nu, S, float(nu @ np.linalg.solve(S, nu))

    def update(self, z) -> None:
        nu, S, _ = self.innovation(z)
        K = self.P @ H_POS.T @ np.linalg.inv(S)
        self.s = self.s + K @ nu
        self.P = (np.eye(4) - K @ H_POS) @ self.P


# ------------------------------------------------------------------------------------------------
# 2-4. Tracks, association, jumps
# ------------------------------------------------------------------------------------------------

@dataclass
class Track:
    id: int
    kf: KalmanCV
    t_seen: float                     # time of the last detection
    xy_seen: np.ndarray               # position of the last detection
    hits: int = 1
    missed: int = 0                   # frames since the last detection
    confirmed: bool = False
    rows: list = field(default_factory=list)       # one dict per frame (the track's history)
    votes: dict = field(default_factory=dict)      # class -> summed detection score

    @property
    def cls(self) -> str:
        """Colour of the ball: the class with the largest summed score along the track (vote over time)."""
        return max(self.votes, key=self.votes.get)


class Tracker:
    """Feed it the detections frame by frame (`step`), then read `table()` and `jumps`."""

    def __init__(self, params: TrackerParams | None = None):
        self.p = params or TrackerParams()
        self.tracks: list[Track] = []          # alive
        self.finished: list[Track] = []        # dropped (kept if they were confirmed)
        self.jumps: list[dict] = []
        self.t: float | None = None
        self._next_id = 0

    def step(self, frame: int, t: float, xy: np.ndarray, cls: list[str], score: np.ndarray,
             weak: np.ndarray | None = None) -> None:
        """One video frame: xy (N, 2) table positions of its detections, with their classes and scores.
        weak (optional, TrackerParams.floor_supported): (N,) bool, the detections below their class's score floor.
        A weak detection is kept only if a confident track supports it (Tracker._supported), and then only those
        tracks may take it (pass 0b and pass 1): it never starts a track nor causes a jump."""
        p = self.p
        xy = np.asarray(xy, float).reshape(-1, 2)

        # confirmed tracks not seen for max_lost_s are dropped BEFORE association: after a gap in the video
        # their predicted covariance is so large that the gate would accept any detection
        for tr in [tr for tr in self.tracks if tr.confirmed and t - tr.t_seen > p.max_lost_s]:
            self.tracks.remove(tr)
            self.finished.append(tr)

        # predict every track to the time of this frame (real timestamps: phones drop frames)
        if self.t is not None:
            for tr in self.tracks:
                tr.kf.predict(t - self.t)
        self.t = t
        if p.guard_uncertain and p.table is not None:               # a coasting ball cannot pass the cushions
            for tr in self.tracks:
                if tr.missed >= p.coast_frames:
                    self._cushion_stop(tr)
        wk = {}                                                     # weak detection -> the tracks that may take it
        if weak is not None and np.any(weak):                       # floor_supported: drop the unsupported weak ones
            sup = {j: self._supported(xy[j], cls[j]) for j in range(len(xy)) if weak[j]}
            keep = [j for j in range(len(xy)) if not weak[j] or sup[j]]
            wk = {k: sup[j] for k, j in enumerate(keep) if weak[j]}
            xy, cls, score = xy[keep], [cls[j] for j in keep], np.asarray(score, float)[keep]
        if p.one_cue:                                               # one cue ball: keep one cue detection at most
            keep = self._one_cue(t, xy, cls, np.asarray(score, float))
            wk = {k: wk[j] for k, j in enumerate(keep) if j in wk}
            xy, cls, score = xy[keep], [cls[j] for j in keep], np.asarray(score, float)[keep]
        before = {tr.id: tr.kf.s.copy() for tr in self.tracks}      # predicted states, for the jump records

        # pass 0b (rest_priority): a resting ball keeps the detections at its place (Tracker._rest_claims)
        claims = self._rest_claims(xy, wk) if p.rest_priority else {}
        taken0 = {j for j, _ in claims.values()}

        # pass 1: normal matches. All pairs inside the chi-square gate, smallest d^2 first.
        # guard_uncertain: an uncertain track (restarted or coasting: sigma > uncertain_sigma) must also stay within
        # physical reach, and the confident tracks choose first (rank 0 before rank 1 in the greedy assignment).
        uncertain = {i: float(np.sqrt(tr.kf.P[0, 0] + tr.kf.P[1, 1])) > p.uncertain_sigma
                     for i, tr in enumerate(self.tracks)} if p.guard_uncertain else {}
        pairs = []
        for i, tr in enumerate(self.tracks):
            if i in claims:
                continue
            for j, z in enumerate(xy):
                if j in taken0 or (j in wk and i not in wk[j]):
                    continue
                if p.class_gate and cls[j] not in COMPATIBLE.get(tr.cls, (tr.cls,)):
                    continue
                d2 = tr.kf.innovation(z)[2]
                if d2 < p.gate:
                    if uncertain.get(i) and float(np.linalg.norm(z - tr.xy_seen)) >= self._reach(tr, t):
                        continue
                    pairs.append((d2, i, j))
        match = self._greedy(pairs, rank=uncertain if p.guard_uncertain else None)   # track -> (detection, d^2)
        for i, (j, R_rest) in claims.items():
            kf = self.tracks[i].kf
            R_old, kf.R = kf.R, R_rest
            match[i] = (j, kf.innovation(xy[j])[2])
            kf.R = R_old

        # pass 2: jumps. Confirmed tracks left without a match take the nearest free detection of their
        # colour within physical reach of where they were last seen. A ball at REST can only start moving
        # if it was seen very recently: a resting ball the detector lost for a while (e.g. touching another
        # ball) is still resting, and must not grab a passing ball of its colour (clip `_3`, frames 420-1020).
        # one_cue: the cue track may also jump onto a "yellow" detection (COMPATIBLE): the struck white ball is
        # often read yellow on its first, blurred frames (shot_002, 302.37 s); without this the moving ball starts
        # a NEW track, short-lived if the ball is potted, which the ball-track selection then drops.
        free = set(range(len(xy))) - {j for j, _ in match.values()} - set(wk)
        pairs = []
        for i, tr in enumerate(self.tracks):
            if i in match or not tr.confirmed:
                continue
            reach = self._reach(tr, t)
            ok = COMPATIBLE.get(tr.cls, (tr.cls,)) if p.one_cue else (tr.cls,)
            for j in free:
                dist = float(np.linalg.norm(xy[j] - tr.xy_seen))
                if dist < reach and cls[j] in ok:
                    pairs.append((dist, i, j))
        jump = self._greedy(pairs)

        # update
        for i, tr in enumerate(self.tracks):
            if i in claims:                                         # the resting ball's own scatter as noise
                j, d2 = match[i]
                R_old, tr.kf.R = tr.kf.R, claims[i][1]
                tr.kf.update(xy[j])
                tr.kf.R = R_old
            elif i in match:
                j, d2 = match[i]
                tr.kf.update(xy[j])
            elif i in jump:
                j, d2 = jump[i][0], float("nan")
                dt = t - tr.t_seen
                tr.kf.restart(xy[j], v=(xy[j] - tr.xy_seen) / dt)   # rough velocity; P says "unknown"
                self.jumps.append(dict(track=tr.id, frame=frame, t=t, x_pred=before[tr.id][0],
                                       y_pred=before[tr.id][1], x=xy[j][0], y=xy[j][1]))
            else:
                tr.missed += 1
                tr.rows.append(self._row(tr, frame, t, detected=False, jumped=False, d2=float("nan")))
                continue
            tr.hits += 1
            tr.missed = 0
            tr.t_seen, tr.xy_seen = t, xy[j].copy()
            tr.votes[cls[j]] = tr.votes.get(cls[j], 0.0) + float(score[j])
            tr.confirmed = tr.confirmed or tr.hits >= p.n_confirm
            tr.rows.append(self._row(tr, frame, t, detected=True, jumped=i in jump, d2=d2))

        # drop lost tracks; start a tentative track on every detection nobody took
        alive = []
        for tr in self.tracks:
            lost = (t - tr.t_seen > p.max_lost_s) if tr.confirmed else (tr.missed > p.max_lost_tentative)
            (self.finished if lost else alive).append(tr)
        self.tracks = alive
        used = {j for j, _ in match.values()} | {j for j, _ in jump.values()} | set(wk)
        for j in sorted(set(range(len(xy))) - used, key=lambda j: -score[j]):
            if any(np.linalg.norm(xy[j] - tr.kf.s[:2]) < p.merge_radius for tr in self.tracks):
                continue
            kf = KalmanCV(xy[j], p.sigma_z, p.sigma_a, sigma_v0=p.v_max / 2)
            tr = Track(self._next_id, kf, t_seen=t, xy_seen=xy[j].copy(), votes={cls[j]: float(score[j])})
            tr.rows.append(self._row(tr, frame, t, detected=True, jumped=False, d2=float("nan")))
            self.tracks.append(tr)
            self._next_id += 1

    def _reach(self, tr: Track, t: float) -> float:
        """How far (m) from its last detection the ball of track tr can be at time t: v_max times the time since
        it was seen, plus a margin. A ball at REST can only start moving if it was seen very recently (it is hit
        or struck), so its unseen time is capped at rest_reach_s (3 frames)."""
        p = self.p
        at_rest = float(np.hypot(*tr.kf.s[2:])) < p.v_rest
        unseen = min(t - tr.t_seen, p.rest_reach_s) if at_rest else t - tr.t_seen
        return p.v_max * unseen + p.reach_margin

    def _one_cue(self, t: float, xy: np.ndarray, cls: list, score: np.ndarray) -> list[int]:
        """Indices of the detections to keep when there is exactly ONE cue ball (TrackerParams.one_cue): every
        non-cue detection, and at most one cue detection.
        Which one: the most probable cue ball, by a cost = minus a log-likelihood, for candidate i
            cost_i = a(s_i) + d_i^2 / 2,
            a(s)   = -log[p(s | real) / p(s | clutter)] ~ slope (s0 - s), bounded to +-cap,
        with s_i its arc-support score and d_i^2 its Mahalanobis distance to the cue track's prediction (the
        gate quantity). d^2 / 2 is minus the log of the Gaussian prediction density (up to a constant), a(s) is
        the appearance evidence: the log-ratio of the score distributions of real and false cue detections,
        linear in s on the labelled shot_002 (zero at s0 = 0.46, +-8 beyond the overlap). So a hand that looks a
        bit more like a ball than the ball loses if it is far from where the ball should be; when the track is
        uncertain (coasting, just restarted: P large, every d^2 small) the appearance decides.
        Candidates outside the cue track's physical reach (Tracker._reach) cannot be the ball and are dropped:
        then "no cue ball this frame" is possible. The cue track = the confirmed track voted "cue" with the most
        detections; without one (start of a segment, after a pot), the best score wins."""
        p = self.p
        cand = [j for j in range(len(xy)) if cls[j] == p.cue_class]
        keep = [j for j in range(len(xy)) if cls[j] != p.cue_class]
        if not cand:
            return keep
        tracks = [tr for tr in self.tracks if tr.confirmed and tr.cls == p.cue_class]
        if not tracks:
            return sorted(keep + [max(cand, key=lambda j: score[j])])
        tr = max(tracks, key=lambda tr: tr.hits)
        reach, costs = self._reach(tr, t), []
        for j in cand:
            if float(np.linalg.norm(xy[j] - tr.xy_seen)) >= reach:
                continue
            a = float(np.clip(p.appearance_slope * (p.appearance_s0 - score[j]), -p.appearance_cap, p.appearance_cap))
            costs.append((a + 0.5 * tr.kf.innovation(xy[j])[2], j))
        return sorted(keep + ([min(costs)[1]] if costs else []))

    def _cushion_stop(self, tr: Track) -> None:
        """A coasting track (no detection for coast_frames) whose prediction has crossed the cushion nose line
        is stopped there: a ball centre cannot leave [R, L - R] x [R, W - R] (it bounces or stops), so the
        constant-velocity prediction is wrong beyond it. The position is clamped to the box and the velocity
        component normal to that cushion set to 0 (we do not know the bounce; the motion along the cushion is
        kept, so that a ball still rolling is not taken for a ball at rest: setting the whole velocity to 0 made
        split_shots end shot_002's 131.64 s shot 4.5 s early, while the cue ball was still rolling, unseen).
        Not within pocket_radius of a pocket: a ball may leave the box there."""
        L, W, R = self.p.table
        x, y = tr.kf.s[:2]
        if R <= x <= L - R and R <= y <= W - R:
            return
        if any(np.hypot(x - cx, y - cy) < self.p.pocket_radius for cx, cy in self.p.pocket_centres):
            return
        if not R <= x <= L - R:
            tr.kf.s[0], tr.kf.s[2] = np.clip(x, R, L - R), 0.0
        if not R <= y <= W - R:
            tr.kf.s[1], tr.kf.s[3] = np.clip(y, R, W - R), 0.0

    def _supported(self, z: np.ndarray, c: str) -> set:
        """TrackerParams.floor_supported: the indices of the tracks that SUPPORT a weak detection z of class c
        (score below its class's floor). The floor is an appearance rule: a low arc support is typical of the
        player's hand, but also of a real ball whose outline is partly hidden (resting against a cushion: clip
        `_3`, 7.43 s, a yellow at the near cushion with median score 0.41). Motion tells them apart: the ball is
        where its track predicts it, the hand is not. A track supports z when it is
          - confirmed and CONFIDENT (predicted position sigma <= uncertain_sigma: not restarted, not coasting;
            a restarted track's gate is 0.5-1.5 m wide and would support anything), of a class compatible with c
            (COMPATIBLE: a cue track also supports "yellow"), and
          - z is inside its ordinary gate (d^2 < gate), or the track is at rest (speed < v_rest) and z within
            rest_radius of its predicted place (the circle fit that flips by 6-12 mm at the image edge).
        Empty set = nothing supports z: it is dropped, as with the plain floor."""
        p, out = self.p, set()
        for i, tr in enumerate(self.tracks):
            if not tr.confirmed or c not in COMPATIBLE.get(tr.cls, (tr.cls,)):
                continue
            if float(np.sqrt(tr.kf.P[0, 0] + tr.kf.P[1, 1])) > p.uncertain_sigma:
                continue
            d2 = tr.kf.innovation(z)[2]
            at_rest = float(np.hypot(*tr.kf.s[2:])) < p.v_rest
            if d2 < p.gate or (at_rest and float(np.linalg.norm(z - tr.kf.s[:2])) <= p.rest_radius):
                out.add(i)
        return out

    def _rest_claims(self, xy: np.ndarray, weak: dict | None = None) -> dict:
        """TrackerParams.rest_priority: track index -> (detection index, measurement covariance) for the resting
        balls that find a detection at their place. A confirmed track is RESTING when its filtered speed is below
        v_rest and its detections of the last rest_window s (>= rest_min_points) all lie within rest_radius of
        their median m. A ball at rest stays at rest unless something hits it, and two balls cannot be at the same
        place: a detection within rest_radius of m is that ball (nearest first; each track and detection once),
        whatever its d^2, provided it is also within rest_seen_tol (2.5 sigma_z) of one of the window's own
        detections: the flip goes back and forth between places already seen, while the first detection of a
        struck ball is at a NEW place (1-1.5 cm away on the first frame); claiming that one would hide the start
        of the shot from the jump that find_events needs (shot_002, 149.79 s: the strike became a 'turn'). This matters when the circle fit flips between two solutions 6-12 mm apart (a ball
        imaged as an ellipse at the image edge): with sigma_z = 2 mm the ball's own detection has d^2 up to 13,
        and a neighbour track with a bloated covariance (smaller d^2) used to take it.
        The update then uses the ball's own scatter as measurement noise: R = max(sigma_z^2, s^2) I with
        s^2 = mean |p_k - m|^2 / 2 (per axis), so that the flip does not shake the filter into motion."""
        p, out = self.p, []
        for i, tr in enumerate(self.tracks):
            if not tr.confirmed or float(np.hypot(*tr.kf.s[2:])) >= p.v_rest:
                continue
            pts = []
            for r in reversed(tr.rows):
                if r["t"] < self.t - p.rest_window:
                    break
                if r["detected"]:
                    pts.append((r["x_det"], r["y_det"]))
            if len(pts) < p.rest_min_points:
                continue
            pts = np.asarray(pts, float)
            m = np.median(pts, axis=0)
            dist = np.hypot(*(pts - m).T)
            if dist.max() > p.rest_radius:
                continue
            s2 = max(p.sigma_z ** 2, float(np.mean(dist ** 2)) / 2)
            for j in range(len(xy)):
                if not weak or j not in weak or i in weak[j]:
                    d = float(np.hypot(*(xy[j] - m)))
                    seen = float(np.hypot(*(pts - xy[j]).T).min())
                    if d <= p.rest_radius and seen <= p.rest_seen_tol:
                        out.append((d, i, j, s2))
        claims, used_i, used_j = {}, set(), set()
        for d, i, j, s2 in sorted(out):
            if i not in used_i and j not in used_j:
                claims[i] = (j, s2 * np.eye(2))
                used_i.add(i)
                used_j.add(j)
        return claims

    @staticmethod
    def _greedy(pairs: list[tuple], rank: dict | None = None) -> dict:
        """Nearest-neighbour assignment: take the pairs by increasing cost, each track and detection once.
        rank (optional): track index -> 0 / 1; all rank-0 tracks' pairs are taken before any rank-1 pair."""
        taken_i, taken_j, out = set(), set(), {}
        order = sorted(pairs) if rank is None else sorted(pairs, key=lambda c: (int(rank.get(c[1], 0)), c))
        for cost, i, j in order:
            if i not in taken_i and j not in taken_j:
                out[i] = (j, cost)
                taken_i.add(i)
                taken_j.add(j)
        return out

    @staticmethod
    def _row(tr: Track, frame: int, t: float, detected: bool, jumped: bool, d2: float) -> dict:
        x, y, vx, vy = tr.kf.s
        return dict(track=tr.id, frame=frame, t=t, x=x, y=y, vx=vx, vy=vy, speed=float(np.hypot(vx, vy)),
                    sigma_xy=float(np.sqrt(tr.kf.P[0, 0] + tr.kf.P[1, 1])), detected=detected, jumped=jumped,
                    d2=d2, x_det=tr.xy_seen[0] if detected else np.nan, y_det=tr.xy_seen[1] if detected else np.nan)

    def table(self) -> pd.DataFrame:
        """History of every confirmed track, one row per (track, frame), with the track's voted class.
        The frames after a track's last detection (pure prediction before it was dropped) are removed."""
        rows = []
        for tr in self.finished + self.tracks:
            if not tr.confirmed:
                continue
            last = max(k for k, r in enumerate(tr.rows) if r["detected"])
            rows += [{**r, "cls": tr.cls} for r in tr.rows[:last + 1]]
        return pd.DataFrame(rows).sort_values(["track", "frame"]).reset_index(drop=True)


def track_detections(dets: pd.DataFrame, params: TrackerParams | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the tracker over a detection table (columns frame, t, cls, x, y, score; x, y in table metres).
    Returns (tracks, jumps). Frames without any detection are simply absent: the next predict spans them."""
    tracker = Tracker(params)
    floor = tracker.p.score_floor
    supported = bool(floor) and tracker.p.floor_supported
    if floor:       # clutter guard: detections whose arc support is below their class's floor are WEAK
        weak = (dets.score < dets.cls.map(floor).fillna(-np.inf)).to_numpy()
        if supported:                   # kept, flagged: the tracker decides frame by frame (Tracker._supported)
            dets = dets.assign(_weak=weak)
        else:                           # dropped before tracking
            dets = dets[~weak]
    for (frame, t), d in dets.groupby(["frame", "t"], sort=True):
        xy = d[["x", "y"]].to_numpy()
        tracker.step(int(frame), float(t), xy, list(d.cls), d.score.to_numpy(),
                     weak=d._weak.to_numpy() if supported else None)
    return tracker.table(), pd.DataFrame(tracker.jumps)


# ------------------------------------------------------------------------------------------------
# Track repair: false jumps, and stitching of interrupted tracks
# ------------------------------------------------------------------------------------------------

@dataclass
class StitchParams:
    """Thresholds of `stitch_tracks` (all optional post-processing of track_detections' table). Units: m, s, m/s.
    Defaults chosen from the physics of a rolling ball and clip `_3`."""
    # --- a ball keeps its motion (rest, or a straight line) unless something hits it (`repair_false_jumps`)
    rest_before: float = 0.5          # s of the track before a jump in which its motion must be uniform
    rest_spread: float = 0.008        # m: 90th pct of |detection - median (or line)| (StrictShotParams, ~4 sigma_z)
    rest_min_points: int = 5          # detections needed in that window
    reid_window: float = 0.25         # s after the jump in which the ball's new track must start (15 frames)
    reid_radius: float = 0.01         # m: its first detection within this of the rest position (5 sigma_z)
    reid_radius_moving: float = 0.02  # m: same for a rolling ball, from its extrapolated line (+ the line's error
                                      # from <= 0.5 s back to 0.25 s ahead: friction a dt^2 / 2 ~ 0.5-1 cm)
    reid_rest: float = 0.3            # s: and the new track keeps that motion that long (same spread test)
    struck_reid: bool = True          # also re-identify a resting ball struck while its track was hijacked
    strike_fit: float = 0.15          # s: line fit of the struck ball's new track (sliding: a T^2 / 8 = 6 mm)
    strike_slack: float = 0.1         # s: its line leaves m at most this before the ball's last rest detection
    rest_return: bool = True          # `repair_rest_returns`: a resting ball whose place is taken again, within
                                      # reid_window, by its own track or by a neighbour's (identity swap)
    # --- a track that ends, and a new track of the same colour that starts later (`join_tracks`)
    max_gap: float = 3.0              # s: longest occlusion bridged (an arm or a body over a rolling ball)
    window: float = 0.08              # s of detections for the velocity line fits at the end / start (find_events)
    v_rest: float = 0.05              # m/s: below this a track counts as at rest (TrackerParams.v_rest)
    rest_radius: float = 0.015        # m: a resting ball found again within this of where it was hidden
    lateral_tol: float = 0.03         # m: distance to the predicted path at s = 0 (noise, partial occlusion)
    angle_tol: float = np.radians(5)  # rad: direction error of the end fit -> lateral error grows as s * this
    bounce_tol: float = np.radians(20)  # rad: extra direction error after each cushion (spin, cushion friction)
    speed_tol: float = 0.15           # m/s: "same velocity" / "no speed gain" tolerance (= find_events' min_dv)
    dir_tol: float = np.radians(25)   # rad: a moving new track must head along the predicted path
    contact: float = 0.01             # m: another ball within 2 R + this of the predicted path = maybe a collision
    min_points: int = 3               # detections needed in each fit window


def _rest_fit(d: pd.DataFrame, t_from: float, t_to: float, sp: StitchParams):
    """(at rest?, median position) of the detections of track rows `d` in [t_from, t_to]: >= rest_min_points
    detections whose 90th-percentile distance to their median is <= rest_spread (see resting_before)."""
    w = d[d.detected & (d.t >= t_from - 1e-9) & (d.t <= t_to + 1e-9)]
    if len(w) < sp.rest_min_points:
        return False, None
    p = w[["x_det", "y_det"]].to_numpy()
    m = np.median(p, axis=0)
    return bool(np.percentile(np.hypot(*(p - m).T), 90) <= sp.rest_spread), m


def _uniform_fit(d: pd.DataFrame, t_from: float, t_to: float, t_ref: float, sp: StitchParams):
    """(uniform motion?, p_ref, v): line fit p(t) = p_ref + v (t - t_ref) to the detections of rows `d` in
    [t_from, t_to] (fit_motion), accepted if there are >= rest_min_points detections and the 90th percentile of
    their distances to the line is <= rest_spread (the noise test used at rest). A ball rolling with friction
    a = 0.1 m/s^2 departs from a line by a T^2 / 8 = 3 mm over T = 0.5 s; one that turned, or slid hard
    (a = 2 m/s^2: 6 cm), is not uniform."""
    w = d[d.detected & (d.t >= t_from - 1e-9) & (d.t <= t_to + 1e-9)]
    fit = fit_motion(d, t_from, t_to, t_ref)
    if fit is None or len(w) < sp.rest_min_points:
        return False, None, None
    p_ref, v = fit
    res = w[["x_det", "y_det"]].to_numpy() - (p_ref + np.outer(w.t.to_numpy() - t_ref, v))
    return bool(np.percentile(np.hypot(*res.T), 90) <= sp.rest_spread), p_ref, v


def _struck_from(b: pd.DataFrame, first, m: np.ndarray, t_rest_last: float, sp: StitchParams) -> bool:
    """Did the new track B (rows `b`, first detection `first`) START FROM the rest point m, struck there after
    t_rest_last (the resting ball's last detection)? B's first strike_fit s are a straight line p_B(t) =
    p_0 + v_B (t - t_B) (`_uniform_fit`; a short window, because a struck ball slides and decelerates at
    ~2 m/s^2: a T^2 / 8 = 6 mm over 0.15 s), with |v_B| >= v_rest. Going back along that line, its closest
    approach to m is at tau* = t_B - (p_0 - m) . v_B / |v_B|^2, at distance d* = |p_0 + v_B (tau* - t_B) - m|.
    Accept if d* <= reid_radius_moving and t_rest_last - strike_slack <= tau* <= t_B: the line comes out of m,
    after the ball was last seen there."""
    ok, p0, v = _uniform_fit(b, first.t, first.t + sp.strike_fit, first.t, sp)
    if not ok or np.linalg.norm(v) < sp.v_rest:
        return False
    tau = first.t - float((p0 - m) @ v) / float(v @ v)
    d_star = float(np.linalg.norm(p0 + v * (tau - first.t) - m))
    return d_star <= sp.reid_radius_moving and t_rest_last - sp.strike_slack <= tau <= first.t + 1e-9


def repair_false_jumps(tracks: pd.DataFrame, params: StitchParams | None = None) -> tuple[pd.DataFrame, list]:
    """Undo the jumps of balls that did not change their motion.

    What goes wrong (clip `_3`, frame 2355): a red at rest 6 cm from a yellow gets ONE wrong detection
    2.6 cm away (a blob between the two balls). It is outside the gate (d^2 ~ 90) but within the reach of a jump,
    so the tracker restarts the red's filter there with an unknown velocity (sigma_v0 = 4 m/s). Its gate is then
    huge and its association test does not look at the colour: the track takes the yellow next frame, then
    other balls, and ends 2.6 s later "while moving" (a lost ball). Meanwhile the real red, still at rest, is
    found again one frame later as a NEW track. The same happens to slowly rolling balls (frame 7864: a yellow
    at 0.1 m/s passing a red at 0.2 m/s; the yellow's track takes the red, the yellow comes back as a new track).

    Physics: a ball keeps its motion (rest, or rolling on a straight line) unless something hits it, and two
    balls cannot occupy the same place. Let A be a track that jumps at t_j after a UNIFORM motion over
    [t_j - rest_before, t_j): at rest (`_rest_fit`, median m; prediction p_A(t) = m), or on a line
    (`_uniform_fit`; prediction p_A(t) = p_ref + v_A (t - t_j)). If a NEW track B of A's colour starts on A's
    prediction and moves like A:
        0 <= t_B - t_j <= reid_window,     |p_B(t_B) - p_A(t_B)| <= reid_radius (rest) or reid_radius_moving,
        B at rest over its first reid_rest s (A at rest), or B uniform there with |v_B - v_A| <= speed_tol,
    then A's ball never changed its motion: what A followed after the jump is another object. The track is cut
    at the jump: A keeps its rows before the jump and continues with B's rows; the rows from the jump on become
    a new track id. Only one B may qualify, and the rows cut off must NOT pass select_ball_tracks on their own:
    they must be clutter (if they are a real ball, that ball would lose its place among the shot's participants).
    A real event passes untouched: a struck or hit ball leaves its line (|dv| > speed_tol = find_events' min_dv)
    and no other ball of its colour can appear on that line, moving like it, within 0.25 s (after a full hit on a
    same-coloured ball, A stops and B goes on with A's velocity, but from 2 R = 5 cm ahead, and B is an
    existing track, not a new one).

    Struck while hijacked (`struck_reid`; same clip, 27.39 s): the cue tip hides a resting red for 3 frames,
    its track jumps onto cue / hand detections, and the red, struck meanwhile, comes back as a new track
    ALREADY MOVING. Same physics: nothing of A's colour can come out of A's rest point m right after, except A's
    ball. So a new track B (same colour, starting within reid_window) whose straight line goes back through m
    after A was last seen there (`_struck_from`) is A's ball; B's first row is marked `jumped`, so that
    find_events sees the strike as a 'start' of A (A was at rest before it).
    Returns (tracks, log): log = one dict per repair."""
    sp = params or StitchParams()
    tracks = tracks.copy()
    log, next_id = [], int(tracks.track.max()) + 1
    changed = True
    while changed:                       # a repaired track can have a second false jump later
        changed = False
        firsts = tracks[tracks.detected].sort_values("t").groupby("track").head(1).set_index("track")
        for tid, d in tracks.groupby("track"):
            d = d.sort_values("t")
            for k in np.flatnonzero(d.jumped.to_numpy()):
                if k == 0:
                    continue
                row, pre = d.iloc[k], d.iloc[:k]
                at_rest, m = _rest_fit(pre, row.t - sp.rest_before, row.t, sp)
                at_rest = at_rest and d.speed.iloc[k - 1] < sp.v_rest
                if at_rest:
                    p_ref, v_a, radius = m, np.zeros(2), sp.reid_radius
                else:
                    ok, p_ref, v_a = _uniform_fit(pre, row.t - sp.rest_before, row.t, row.t, sp)
                    if not ok or np.linalg.norm(v_a) < sp.v_rest:
                        continue
                    radius = sp.reid_radius_moving
                cand = []
                t_rest_last = float(pre[pre.detected].t.iloc[-1])
                for bid, f in firsts.iterrows():
                    if bid == tid or f.cls != row.cls or not (row.t - 1e-9 <= f.t <= row.t + sp.reid_window):
                        continue
                    b = tracks[tracks.track == bid]
                    p_b = np.array([f.x_det, f.y_det])
                    if np.hypot(*(p_b - (p_ref + v_a * (f.t - row.t)))) <= radius:
                        if at_rest:
                            same, v_b = _rest_fit(b, f.t, f.t + sp.reid_rest, sp)[0], np.zeros(2)
                        else:
                            same, _, v_b = _uniform_fit(b, f.t, f.t + sp.reid_rest, f.t, sp)
                            same = same and np.linalg.norm(v_b - v_a) <= sp.speed_tol
                        if same:
                            cand.append((bid, v_b, False))
                    elif at_rest and sp.struck_reid:
                        if _struck_from(b, f, m, t_rest_last, sp):
                            cand.append((bid, _uniform_fit(b, f.t, f.t + sp.strike_fit, f.t, sp)[2], True))
                if len(cand) != 1:
                    continue
                # the rows cut off must be clutter: if they make a ball-like track on their own (long-lived and
                # often detected, select_ball_tracks), A's track had moved over to ANOTHER real ball, which would
                # then sit in a track born after the strike, outside the shot's participants: a shot could look
                # at rest while that ball still rolls (1 % detection-removal test, seed 6: a false "complete" shot)
                if len(select_ball_tracks(d.iloc[k:])):
                    continue
                bid, v_b, struck = cand[0]
                post = d.index[k:]
                tracks.loc[post, "track"] = next_id
                tracks.loc[post[0], "jumped"] = False          # a track starts with a detection, not a jump
                f = firsts.loc[bid]
                if struck:                                     # the strike itself: a jump of A, for find_events
                    tracks.loc[tracks[(tracks.track == bid) & tracks.detected].index[0], "jumped"] = True
                # B's filter was started with an unknown velocity and needs a few frames to learn it (find_events
                # ignores the first `settle` s of a track for that reason). Inside A, those frames would look like
                # a velocity change; the fit above measured the velocity there: v_b (0 at rest).
                if not struck:      # (a struck ball decelerates: its filter's own speeds are kept)
                    settling = (tracks.track == bid) & (tracks.t <= f.t + sp.reid_rest + 1e-9)
                    tracks.loc[settling, ["vx", "vy", "speed"]] = [v_b[0], v_b[1], float(np.linalg.norm(v_b))]
                tracks.loc[tracks.track == bid, "track"] = tid
                tracks.loc[tracks.track == tid, "cls"] = row.cls
                pred = m if struck else p_ref + v_a * (f.t - row.t)
                kind = "struck_reid" if struck else ("false_jump" if at_rest else "false_jump_moving")
                log.append(dict(kind=kind, track=int(tid),
                                merged=int(bid), split_off=next_id, cls=row.cls, frame=int(row.frame),
                                t_end=float(row.t), t_start=float(f.t), gap_s=float(f.t - d.t.iloc[k - 1]),
                                dist_m=float(np.hypot(f.x_det - pred[0], f.y_det - pred[1])),
                                speed_end=float(np.linalg.norm(v_a)), speed_start=float(np.linalg.norm(v_b))))
                next_id += 1
                changed = True
                break
            if changed:
                break
    return tracks.sort_values(["track", "frame"]).reset_index(drop=True), log


def repair_rest_returns(tracks: pd.DataFrame, params: StitchParams | None = None) -> tuple[pd.DataFrame, list]:
    """Undo the jumps of a RESTING ball whose place is occupied again right after, by an EXISTING track.

    What goes wrong (the match, frames 57828 and 57939): four balls at rest 4-8 cm apart. On ONE frame the
    detector misses a red and reports a wrong circle between the balls (score 0.32). The red's track A jumps onto
    it (filter restarted, unknown velocity, huge gate). Next frame the real detections are back and either
      (a) A takes its own ball again: a one-frame spike of 12 cm in the path of a ball that never moved, with a
          false 'start' and 'turn' event (57828);
      (b) A, thrown towards a neighbour B of its colour, takes B's detection, and B, left without one, jumps onto
          A's ball: the two tracks have SWAPPED balls, each path shows an 8 cm step, and find_events reports a
          'collision' between two balls that are both still (57939).
    `repair_false_jumps` handles neither: it needs A's ball to come back as a NEW track.

    Physics: a ball at rest stays at rest unless something hits it, and two balls cannot be at the same place.
    Let A jump at t_j after a rest at m (`_rest_fit` over rest_before, filter speed < v_rest). If, at some
    t_r in (t_j, t_j + reid_window], a detection of A's colour is again within reid_radius of m, and the track C
    that holds it stays at rest there for reid_rest, the ball at m is A's ball and it never left (a ball knocked
    away cannot be back within 1 cm, at rest, 0.25 s later; nor can another ball of its colour stop exactly
    there). Then
      (a) C = A (`rest_return`): A's rows of [t_j, t_r) followed something else. They become rows WITHOUT a
          detection, at m, with zero velocity (as if the ball had been hidden for those frames).
      (b) C = B, a track that existed before t_r and was itself at rest at m_B until then, and A's rows from t_r
          on are at rest within reid_radius of m_B (`rest_swap`): the rows of A and B from t_r on are exchanged,
          and A's rows of [t_j, t_r) are treated as in (a).
    Any other case (C new: repair_false_jumps; A's later rows elsewhere; B moving before) is left alone.
    After a repair the filter is still "settling" from its restart: over [t_r, t_r + reid_rest] the rows whose
    detection is within reid_radius of the rest point get zero velocity and lose their `jumped` flag (a row that
    leaves the rest point there keeps it: it may be a real strike).
    A jump whose own detection is already within reid_radius of m is not touched (a ball nudged by a few mm).
    Returns (tracks, log): log = one dict per repair."""
    sp = params or StitchParams()
    tracks = tracks.copy()
    log = []
    t_all, cls_all = tracks.t.to_numpy(), tracks.cls.to_numpy()

    def settle(tid, t_r, m):
        """Zero velocity, no jump flag: track tid's rows of [t_r, t_r + reid_rest] detected within reid_radius of m."""
        w = tracks[(tracks.track == tid) & (tracks.t >= t_r - 1e-9) & (tracks.t <= t_r + sp.reid_rest + 1e-9)]
        at_m = w.index[(np.hypot(w.x_det - m[0], w.y_det - m[1]) <= sp.reid_radius).to_numpy()]
        tracks.loc[at_m, ["vx", "vy", "speed"]] = 0.0
        tracks.loc[at_m, "jumped"] = False

    def hide(idx, m):
        """Rows that followed a wrong detection -> the ball, unseen, at its rest point m."""
        tracks.loc[idx, "x"], tracks.loc[idx, "y"] = m[0], m[1]
        tracks.loc[idx, ["vx", "vy", "speed"]] = 0.0
        tracks.loc[idx, ["x_det", "y_det", "d2"]] = np.nan
        tracks.loc[idx, ["detected", "jumped"]] = False

    is_jump = tracks.jumped.to_numpy(bool)
    for i in tracks.index[is_jump][np.argsort(t_all[is_jump], kind="stable")]:
        if not tracks.at[i, "jumped"]:                       # cleared by an earlier repair
            continue
        tid = tracks.at[i, "track"]
        d = tracks[tracks.track == tid].sort_values("t")
        k = d.index.get_loc(i)
        if k == 0:
            continue
        row, pre = d.iloc[k], d.iloc[:k]
        at_rest, m = _rest_fit(pre, row.t - sp.rest_before, row.t, sp)
        if (not at_rest or pre.speed.iloc[-1] >= sp.v_rest
                or np.hypot(row.x_det - m[0], row.y_det - m[1]) <= sp.reid_radius):
            continue
        # the first detection of A's colour that is back at m (any track)
        w = tracks[(t_all > row.t + 1e-9) & (t_all <= row.t + sp.reid_window + 1e-9) & (cls_all == row.cls)]
        w = w[w.detected & (np.hypot(w.x_det - m[0], w.y_det - m[1]) <= sp.reid_radius)].sort_values("t")
        if not len(w):
            continue
        first = w.iloc[0]
        cid, t_r = first.track, float(first.t)
        c = tracks[tracks.track == cid].sort_values("t")
        ok, m_c = _rest_fit(c, t_r, t_r + sp.reid_rest, sp)
        if not ok or np.hypot(*(m_c - m)) > sp.reid_radius:
            continue
        gone = d.index[(d.t >= row.t - 1e-9) & (d.t < t_r - 1e-9)]          # A's rows on the wrong detection
        if cid == tid:
            kind = "rest_return"
        else:
            b_pre = c[c.t < t_r - 1e-9]
            if not len(b_pre):                                              # a NEW track: repair_false_jumps
                continue
            ok_b, m_b = _rest_fit(b_pre, t_r - sp.rest_before, t_r, sp)
            a_tail = d[d.t >= t_r - 1e-9]
            ok_a, m_a = _rest_fit(a_tail, t_r, t_r + sp.reid_rest, sp)
            if not (ok_b and ok_a) or np.hypot(*(m_a - m_b)) > sp.reid_radius:
                continue
            kind = "rest_swap"
            b_tail = c.index[c.t >= t_r - 1e-9]
            tracks.loc[a_tail.index, "track"] = cid
            tracks.loc[b_tail, "track"] = tid
            settle(cid, t_r, m_b)
        hide(gone, m)
        settle(tid, t_r, m)
        log.append(dict(kind=kind, track=int(tid), merged=int(cid), split_off=-1, cls=row.cls, frame=int(row.frame),
                        t_end=float(row.t), t_start=t_r, gap_s=float(t_r - pre.t.iloc[-1]),
                        dist_m=float(np.hypot(first.x_det - m[0], first.y_det - m[1])), speed_end=0.0, speed_start=0.0))
    return tracks.sort_values(["track", "frame"]).reset_index(drop=True), log


def _fold(c: np.ndarray, lo: float, hi: float) -> tuple[np.ndarray, np.ndarray]:
    """Mirror-unfolding of a straight path between two cushions: a coordinate c of the UNFOLDED straight line
    is brought back into [lo, hi] by reflections (triangle wave of period 2 (hi - lo)). Returns (folded
    coordinate, number of reflections so far). This is the law of reflection with no loss of direction."""
    w = hi - lo
    q = np.floor((c - lo) / w)
    u = np.mod(c - lo, 2 * w)
    return lo + np.where(u <= w, u, 2 * w - u), np.abs(q)


def predicted_path(p0, u, s: np.ndarray, L: float, W: float, R: float):
    """Centre of a ball leaving p0 in direction u (unit vector) after a path length s (array), cushions
    reflecting it (unfolded straight line, `_fold`; the centre stays in [R, L - R] x [R, W - R]).
    Returns (points (n, 2), directions (n, 2), number of cushions hit (n,))."""
    x, nx = _fold(p0[0] + u[0] * s, R, L - R)
    y, ny = _fold(p0[1] + u[1] * s, R, W - R)
    dirs = np.stack([u[0] * (-1.0) ** nx, u[1] * (-1.0) ** ny], axis=1)
    return np.stack([x, y], axis=1), dirs, nx + ny


def _travel(s_end: float, v0: float, gap: float, tau: np.ndarray) -> np.ndarray:
    """Path length at times tau in [0, gap] of a ball leaving at speed v0 that has covered s_end after `gap`
    with a constant deceleration a (rolling friction: s(tau) = v0 tau - a tau^2 / 2). If s_end < v0 gap / 2 the
    ball stopped before the end of the gap (at tau_s = 2 s_end / v0). If s_end > v0 gap (within tolerance) it
    is taken uniform. If s_end = 0 the ball is where it was: path length 0 at every tau."""
    if s_end <= 0.0:
        return np.zeros_like(tau, dtype=float)
    if s_end >= v0 * gap:
        return s_end * tau / gap
    if s_end >= v0 * gap / 2:
        a = 2 * (v0 * gap - s_end) / gap ** 2
        return v0 * tau - a * tau ** 2 / 2
    tau_s = 2 * s_end / v0
    a = v0 / tau_s
    tt = np.minimum(tau, tau_s)
    return v0 * tt - a * tt ** 2 / 2


def stitch_gate(end: dict, start: dict, L: float, W: float, R: float, sp: StitchParams,
                pockets: list | None = None, others: dict | None = None) -> dict | None:
    """Can the track that ENDS (`end`: t, p = last detection, v = line fit of its last `window` s) and the track
    that STARTS later (`start`: t, p = first detection, v = line fit of its first `window` s) be the same ball?
    Returns the match (path length s*, distance to the predicted path, cushions) or None. Gap = t_start - t_end.

    Ball at rest at its end (`rest`: its last reid_rest s pass the rest test of repair_false_jumps, median m; a
    velocity from 5 noisy points is not precise enough to say 'at rest': sigma_z = 2 mm over 0.07 s gives
    ~0.03 m/s of noise): it is still there when found again, at rest:
        |m_start - m_end| <= rest_radius   and   the new track at rest over its first reid_rest s.
    Without the `rest` / `m` keys, |v| < v_rest and p are used.
    Ball moving at its end, speed v0 = |v_end|, direction u: until something hits it, it rolls along u, decelerates
    (rolling friction), and is reflected by the cushions. The predicted centre after a path length s is
    path(s) (`predicted_path`). Let s* = argmin_s |path(s) - p_start| for s in [0, v0 gap + speed_tol gap]
    (a ball cannot cover more than at constant speed). Accept if
        lateral   |path(s*) - p_start| <= lateral_tol + angle_tol s* + bounce_tol (s* - s_1)  (s_1 = path length
                  at the first cushion; the direction error grows with the distance, and more after a cushion);
        speeds    the mean speed s*/gap lies in [|v_start| - speed_tol, v0 + speed_tol] (the speed only
                  decreases: friction and cushions remove energy, nothing adds any without a collision);
        heading   a moving new track heads along the path: angle(v_start, path direction at s*) <= dir_tol;
        pockets   (if given) the path up to s* does not enter a pocket's capture disc (the ball would be gone);
        no hit    no other ball track (`others`: id -> rows) is within 2 R + contact of the predicted position
                  at any time of the gap (uniform deceleration from v0 to cover s*, `_travel`): if it could have
                  been hit, its path is unknown."""
    gap = start["t"] - end["t"]
    if not (0 < gap <= sp.max_gap):
        return None
    v0 = float(np.linalg.norm(end["v"]))
    v1 = float(np.linalg.norm(start["v"]))
    rest_end, rest_start = end.get("rest", v0 < sp.v_rest), start.get("rest", v1 < sp.v_rest)
    if rest_end:
        dist = float(np.linalg.norm(start.get("m", start["p"]) - end.get("m", end["p"])))
        if dist <= sp.rest_radius and rest_start:
            return dict(mode="rest", s=0.0, dist=dist, cushions=0)
        return None
    if v0 < 1e-6:
        return None
    u = end["v"] / v0
    s_grid = np.arange(0.0, (v0 + sp.speed_tol) * gap + 0.005, 0.0025)
    pts, dirs, n_cush = predicted_path(end["p"], u, s_grid, L, W, R)
    k = int(np.argmin(np.linalg.norm(pts - start["p"], axis=1)))
    s_star, dist = float(s_grid[k]), float(np.linalg.norm(pts[k] - start["p"]))
    first_cushion = s_grid[np.flatnonzero(n_cush > 0)[0]] if (n_cush > 0).any() else np.inf
    tol = sp.lateral_tol + sp.angle_tol * s_star + sp.bounce_tol * max(0.0, s_star - first_cushion)
    if dist > tol:
        return None
    mean_speed = s_star / gap
    if not (v1 - sp.speed_tol <= mean_speed <= v0 + sp.speed_tol):
        return None
    if v1 >= sp.v_rest:
        cos = float(start["v"] @ dirs[k]) / v1
        if cos < np.cos(sp.dir_tol):
            return None
    if pockets:
        on_path = pts[: k + 1]
        if any((pk.capture_distance(on_path) < 0).any() for pk in pockets):
            return None
    if others:
        tau = np.linspace(0.0, gap, 25)
        s_tau = _travel(s_star, v0, gap, tau)
        here = predicted_path(end["p"], u, s_tau, L, W, R)[0]
        for o in others.values():
            o = o[o.detected]
            on = (end["t"] + tau >= o.t.iloc[0]) & (end["t"] + tau <= o.t.iloc[-1])
            if not on.any():
                continue
            q = np.stack([np.interp(end["t"] + tau[on], o.t, o.x_det), np.interp(end["t"] + tau[on], o.t, o.y_det)], 1)
            if (np.linalg.norm(q - here[on], axis=1) < 2 * R + sp.contact).any():
                return None
    return dict(mode="moving", s=s_star, dist=dist, cushions=int(n_cush[k]))


def join_tracks(tracks: pd.DataFrame, L: float, W: float, R: float, params: StitchParams | None = None,
                pockets: list | None = None) -> tuple[pd.DataFrame, list]:
    """Join a track that ends to a track of the same colour that starts later, when they are the same ball.

    Why tracks break: the tracker waits max_lost_s = 1 s for a confirmed track; a ball hidden longer (a
    player's arm or body over it) comes back as a new track. Each (ended track E, later track S) pair passes
    `stitch_gate` (gap <= max_gap, prediction along the cushion-reflected path, speeds, heading, pockets, no
    possible collision with a track that passes select_ball_tracks: the hand that hides the ball is not a ball
    it can hit). A pair is joined only if it is UNAMBIGUOUS: S is E's only candidate and E is S's only
    candidate (two balls of one colour hidden together, whose paths could be swapped, are left apart: a wrong
    join is worse than a lost ball). Candidates S must START after E's last detection (an existing track is a
    different ball). S's rows take E's id; S's first row is marked `jumped` so that find_events names what
    happened in the gap (a cushion; nothing if the velocity did not change, |dv| < min_dv). Repeated until
    nothing changes (a ball hidden twice). The track table must contain every confirmed track (all colours);
    the joined track keeps E's class. Returns (tracks, log)."""
    sp = params or StitchParams()
    tracks = tracks.copy()
    log = []
    while True:
        by = {tid: d.sort_values("t") for tid, d in tracks.groupby("track")}
        ends, starts = {}, {}
        for tid, d in by.items():
            det = d[d.detected]
            if len(det) < sp.min_points:
                continue
            last, first = det.iloc[-1], det.iloc[0]
            fe = fit_motion(d, last.t - sp.window, last.t, t_ref=last.t)
            fs = fit_motion(d, first.t, first.t + sp.window, t_ref=first.t)
            n_e = int(((det.t >= last.t - sp.window - 1e-9)).sum())
            n_s = int(((det.t <= first.t + sp.window + 1e-9)).sum())
            if fe is not None and n_e >= sp.min_points:
                rest, m = _rest_fit(d, last.t - sp.reid_rest, last.t, sp)
                ends[tid] = dict(t=float(last.t), p=np.array([last.x_det, last.y_det]), v=fe[1], cls=d.cls.iloc[0],
                                 rest=rest, m=m)
            if fs is not None and n_s >= sp.min_points:
                rest, m = _rest_fit(d, first.t, first.t + sp.reid_rest, sp)
                starts[tid] = dict(t=float(first.t), p=np.array([first.x_det, first.y_det]), v=fs[1],
                                   cls=d.cls.iloc[0], rest=rest, m=m)
        balls = set(select_ball_tracks(tracks)) if len(ends) and len(starts) else set()
        pairs = {}
        for e, E in ends.items():
            for s, S in starts.items():
                if s == e or S["cls"] != E["cls"] or not (E["t"] < S["t"] <= E["t"] + sp.max_gap):
                    continue
                others = {o: by[o] for o in balls if o not in (e, s)
                          and by[o].t.iloc[0] < S["t"] and by[o].t.iloc[-1] > E["t"]}
                g = stitch_gate(E, S, L, W, R, sp, pockets, others)
                if g is not None:
                    pairs[(e, s)] = g
        n_e = pd.Series([e for e, _ in pairs]).value_counts()
        n_s = pd.Series([s for _, s in pairs]).value_counts()
        unique = [(e, s) for (e, s) in pairs if n_e[e] == 1 and n_s[s] == 1]
        if not unique:
            return tracks.sort_values(["track", "frame"]).reset_index(drop=True), log
        e, s = min(unique, key=lambda es: ends[es[0]]["t"])     # one at a time, earliest first
        g = pairs[(e, s)]
        first_row = by[s][by[s].detected].index[0]
        tracks.loc[tracks.track == s, "track"] = e
        tracks.loc[tracks.track == e, "cls"] = ends[e]["cls"]
        tracks.loc[first_row, "jumped"] = True
        log.append(dict(kind=g["mode"], track=int(e), merged=int(s), split_off=-1, cls=ends[e]["cls"],
                        frame=int(tracks.loc[first_row, "frame"]), t_end=ends[e]["t"], t_start=starts[s]["t"],
                        gap_s=starts[s]["t"] - ends[e]["t"], dist_m=g["dist"], path_m=g["s"],
                        cushions=g["cushions"], speed_end=float(np.linalg.norm(ends[e]["v"])),
                        speed_start=float(np.linalg.norm(starts[s]["v"]))))


def stitch_tracks(tracks: pd.DataFrame, L: float, W: float, R: float, params: StitchParams | None = None,
                  pockets: list | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Repair the track table of track_detections (ALL confirmed tracks, before select_ball_tracks):
    0. `repair_rest_returns` (sp.rest_return): a resting ball whose track jumped away and whose place is taken
       again at once by its own track or by a neighbour's (identity swap between two resting balls);
    1. `repair_false_jumps`: a ball's track that jumped onto another object while the ball kept its motion (rest
       or a straight line);
    2. `join_tracks`: a ball hidden longer than the tracker waits, found again as a new track.
    Returns (tracks, log) with log one row per repair (kind = rest_return | rest_swap | false_jump |
    false_jump_moving | moving | rest;
    track = id kept, merged = id absorbed, split_off = new id of the rows cut off by a false jump, times, gap,
    distance).
    Post-processing of the tracker's output, run by the pipeline after track_detections."""
    sp = params or StitchParams()
    if not len(tracks):
        return tracks, pd.DataFrame()
    tracks, log0 = repair_rest_returns(tracks, sp) if sp.rest_return else (tracks, [])
    tracks, log1 = repair_false_jumps(tracks, sp)
    tracks, log2 = join_tracks(tracks, L, W, R, sp, pockets)
    return tracks, pd.DataFrame(log0 + log1 + log2)


# ------------------------------------------------------------------------------------------------
# Which tracks are balls
# ------------------------------------------------------------------------------------------------

def summarise_tracks(tracks: pd.DataFrame) -> pd.DataFrame:
    """One line per track: class, life span, how often it was detected, path length, start and end."""
    out = []
    for tid, d in tracks.groupby("track"):
        det = d[d.detected]
        steps = np.hypot(np.diff(det.x_det), np.diff(det.y_det))
        out.append(dict(track=tid, cls=d.cls.iloc[0], t0=d.t.iloc[0], t1=d.t.iloc[-1],
                        duration=d.t.iloc[-1] - d.t.iloc[0], n_detected=len(det), detected_frac=d.detected.mean(),
                        jumps=int(d.jumped.sum()), path_m=float(steps.sum()),
                        x0=det.x_det.iloc[0], y0=det.y_det.iloc[0], x1=det.x_det.iloc[-1], y1=det.y_det.iloc[-1]))
    return pd.DataFrame(out).set_index("track")


def select_ball_tracks(tracks: pd.DataFrame, min_duration: float = 2.0, min_detected: float = 0.5) -> list[int]:
    """Tracks that behave like a ball: they live long and are detected on most frames. The false tracks
    (the player's hand and cue over the table, pocket shadows) live less than 2 s and flicker. The detection
    threshold is low on purpose: a ball resting against another one is found on only ~half of the frames
    (clip `_3`, frames 420-1020: a red touching the cue ball, 52 %)."""
    s = summarise_tracks(tracks)
    return list(s.index[(s.duration >= min_duration) & (s.detected_frac >= min_detected)])


# ------------------------------------------------------------------------------------------------
# Events
# ------------------------------------------------------------------------------------------------

EVENT_COLUMNS = ["track", "cls", "kind", "detail", "frame", "t", "x", "y", "vx_before", "vy_before", "vx_after",
                 "vy_after", "speed_before", "speed_after", "gap_frames"]


def fit_motion(d: pd.DataFrame, t_from: float, t_to: float, t_ref: float):
    """Straight uniform motion p(t) = p_ref + v (t - t_ref) fitted by least squares to the detections of one
    track with t_from <= t <= t_to. Returns (p_ref, v), or None with fewer than 2 detections."""
    w = d[d.detected & (d.t >= t_from - 1e-9) & (d.t <= t_to + 1e-9)]
    if len(w) < 2:
        return None
    (vx, x0), (vy, y0) = np.polyfit(w.t - t_ref, w.x_det, 1), np.polyfit(w.t - t_ref, w.y_det, 1)
    return np.array([x0, y0]), np.array([vx, vy])


def meeting_time(p_b, v_b, p_a, v_a, t_lo: float, t_hi: float) -> float:
    """Time (relative to the common reference time of both lines) at which the motions p_b + v_b t (before)
    and p_a + v_a t (after) are closest: minimise |(p_b - p_a) + (v_b - v_a) t|^2, clipped to [t_lo, t_hi]."""
    dp, dv = p_b - p_a, v_b - v_a
    return float(np.clip(-(dp @ dv) / (dv @ dv), t_lo, t_hi))


def data_continue(times: np.ndarray, t: float, span: float = 0.1, max_gap: float = 0.5) -> bool:
    """Do the data go on after time t? `times` = sorted times of all the rows of the tracks (frames where the
    detector ran and found something). True if there are rows after t without a gap longer than `max_gap` s up
    to at least t + span. A track that ends where the data stop (end of a detected range, or a hole between two
    ranges) has not been pocketed or lost: we just do not know what happened next."""
    after = times[(times > t) & (times <= t + span + max_gap)]
    return bool(len(after)) and after[0] - t <= max_gap and after[-1] >= t + span


def pocket_event(tid, d: pd.DataFrame, by_track: dict, pockets: list, times: np.ndarray, v_rest: float = 0.05,
                 window: float = 0.08, tol: float = 0.03, horizon: float = 0.1, end_margin: float = 0.1,
                 reappear: tuple = (3.0, 0.2)) -> dict | None:
    """The 'pocket' event of one ball track (rows `d`, sorted by time), or None.

    A pocketed ball is not seen again: its track ENDS, and it ends while the ball MOVES (a ball does not stop
    on the lip and then vanish). So the track is called pocketed when
      1. the data go on for at least `end_margin` s after its last detection (`data_continue`; `times` are
         the sorted times of all the track rows);
      2. its filtered speed at the last detection is >= v_rest;
      3. the ball's centre is in, or about to enter, a pocket's capture disc (table.Pocket: the disc with the
         mouth, jaw to jaw, as its diameter, enlarged by `tol` for the detection noise and the jaw roundings):
         the straight-line extrapolation p(tau) = p_last + v tau, tau in [0, horizon], comes within `tol` of a
         disc. v is a line fit to the last `window` s of detections (the filter's velocity if there are fewer
         than 2). The extrapolation covers the frames where the ball is already lost while it drops (it goes
         below the cushion line, the rail hides it from a low camera);
      4. no other ball track of the same colour starts within `reappear` = (seconds, metres) of where and when
         it was last seen (that is the same ball, lost by the detector for longer than the tracker waits,
         then found again).
    The event is placed at the last detection (time, position) with the velocity there; detail = pocket name."""
    det = d[d.detected]
    if not len(det):
        return None
    last = det.iloc[-1]
    if last.speed < v_rest or not data_continue(times, last.t, span=end_margin):
        return None
    fit = fit_motion(d, last.t - window, last.t, t_ref=last.t)
    v = fit[1] if fit is not None else np.array([last.vx, last.vy])
    p = np.array([last.x_det, last.y_det])
    path = p + np.outer(np.linspace(0.0, horizon, 11), v)
    gaps = [float(np.min(pk.capture_distance(path))) for pk in pockets]
    k = int(np.argmin(gaps))
    if gaps[k] > tol:
        return None
    dt_max, dist_max = reappear
    for oid, o in by_track.items():
        t_first = o.t.iloc[0]
        if oid != tid and o.cls.iloc[0] == last.cls and last.t < t_first <= last.t + dt_max:
            first = o[o.detected].iloc[0]
            if np.hypot(first.x_det - p[0], first.y_det - p[1]) < dist_max:
                return None
    return dict(track=tid, cls=last.cls, kind="pocket", detail=pockets[k].name, frame=int(last.frame), t=float(last.t),
                x=p[0], y=p[1], vx_before=v[0], vy_before=v[1], vx_after=0.0, vy_after=0.0,
                speed_before=float(np.linalg.norm(v)), speed_after=0.0, gap_frames=0)


def find_events(tracks: pd.DataFrame, L: float, W: float, R: float, window: float = 0.08,
                v_rest: float = 0.05, min_dv: float = 0.15, contact_tol: float = 0.03,
                settle: float = 0.25, pockets: list | None = None, pocket_tol: float = 0.03) -> pd.DataFrame:
    """Name every jump of every track (pass the ball tracks only).

    Around a jump, the ball moves uniformly before (last detection at t0) and after (first detection at t1,
    the jump frame). Both motions are fitted on `window` seconds of detections; a track with no detections
    in the window before is taken at rest at its last detection. The event is placed where the two lines
    meet, t* in [t0, t1]: this gives a sub-frame time, and still works when the detector lost the ball for
    some frames around the event (gap_frames > 1).
       kind = 'collision' if another track is within 2 R + tol at t*,
              'start'     if it was at rest and no ball touched it (the strike; in clip `_3` the players
                          sometimes struck an object ball, so any ball can start),
              'cushion'   if the ball is within R + tol of a cushion and moves away from it afterwards,
              'turn'      otherwise (an unexplained velocity change).
    Jumps with |v_after - v_before| < min_dv are dropped (detector noise, not physics).
    A 'stop' is added when a track that moved ends with its speed below v_rest (the first `settle` seconds
    of a track are ignored: the filter does not know the velocity yet).
    With `pockets` (list of pool.table.Pocket, e.g. load_config()['pocket_geometry']), a track that ends while
    its ball moves into a pocket gets a 'pocket' event (detail = pocket name; see `pocket_event`, tolerance
    `pocket_tol`). A track that ends while moving anywhere else gets no event: the ball was lost. Without
    `pockets` there are no 'pocket' events."""
    events = []
    by_track = {tid: d.reset_index(drop=True) for tid, d in tracks.groupby("track")}
    times = np.unique(tracks.t.to_numpy())
    for tid, d in by_track.items():
        t_all, detected = d.t.to_numpy(), d.detected.to_numpy()
        for k in np.flatnonzero(d.jumped.to_numpy()):
            k0 = int(np.flatnonzero(detected[:k])[-1])               # last detection before the jump
            t0, t1 = t_all[k0], t_all[k]
            before = fit_motion(d, t0 - window, t0, t_ref=t0)
            after = fit_motion(d, t1, t1 + window, t_ref=t0)
            if after is None:
                continue
            if before is None:
                before = (d.loc[k0, ["x_det", "y_det"]].to_numpy(float), np.zeros(2))
            (p_b, v_b), (p_a, v_a) = before, after
            if np.linalg.norm(v_a - v_b) < min_dv:
                continue
            tau = meeting_time(p_b, v_b, p_a, v_a, 0.0, t1 - t0)
            t_star = t0 + tau
            p = (p_b + v_b * tau + p_a + v_a * tau) / 2

            gap_ball, other = np.inf, None                           # nearest other ball at t*
            for oid, o in by_track.items():
                if oid != tid and o.t.iloc[0] <= t_star <= o.t.iloc[-1]:
                    q = np.array([np.interp(t_star, o.t, o.x), np.interp(t_star, o.t, o.y)])
                    if np.linalg.norm(q - p) < gap_ball:
                        gap_ball, other = float(np.linalg.norm(q - p)), oid
            walls = {"y0": (p[1], v_a[1]), "yW": (W - p[1], -v_a[1]), "x0": (p[0], v_a[0]), "xL": (L - p[0], -v_a[0])}
            touched = [name for name, (gap, v_away) in walls.items() if gap < R + contact_tol and v_away > 0]
            if gap_ball < 2 * R + contact_tol:
                kind, detail = "collision", f"with track {other}"
            elif np.linalg.norm(v_b) < v_rest:                       # before 'cushion': a ball resting against
                kind, detail = "start", ""                           # a cushion can be struck too
            elif touched:
                kind, detail = "cushion", "+".join(touched)
            else:
                kind, detail = "turn", ""
            events.append(dict(track=tid, cls=d.cls[0], kind=kind, detail=detail, frame=int(d.frame[k]), t=t_star,
                               x=p[0], y=p[1], vx_before=v_b[0], vy_before=v_b[1], vx_after=v_a[0], vy_after=v_a[1],
                               speed_before=float(np.linalg.norm(v_b)), speed_after=float(np.linalg.norm(v_a)),
                               gap_frames=int(d.frame[k] - d.frame[k0])))

        moving = (d.speed.to_numpy() >= v_rest) & (t_all >= t_all[0] + settle)
        if moving.any() and not moving[-1]:
            k = int(np.flatnonzero(moving)[-1]) + 1
            events.append(dict(track=tid, cls=d.cls[0], kind="stop", detail="", frame=int(d.frame[k]), t=t_all[k],
                               x=d.x[k], y=d.y[k], vx_before=d.vx[k - 1], vy_before=d.vy[k - 1], vx_after=0.0,
                               vy_after=0.0, speed_before=float(d.speed[k - 1]), speed_after=0.0, gap_frames=1))
        if pockets is not None:
            e = pocket_event(tid, d, by_track, pockets, times, v_rest=v_rest, window=window, tol=pocket_tol)
            if e is not None:
                events.append(e)
    return pd.DataFrame(events, columns=EVENT_COLUMNS).sort_values(["t", "track"]).reset_index(drop=True)


# ------------------------------------------------------------------------------------------------
# Shots
# ------------------------------------------------------------------------------------------------

@dataclass
class ShotRecord:
    """One shot cut out of a tracked clip: what the forecast starts from and what it must predict."""
    t_strike: float                   # time of the strike (the 'start' event)
    struck: int                       # track id of the struck ball
    t_rest: float                     # first time after the strike when every ball is at rest (nan: never)
    start: dict                       # track id -> (x, y) before the strike
    final: dict                       # track id -> (x, y) once all balls are at rest; None = pocketed / lost
    first_hit: float                  # time (s after the strike) of the struck ball's first collision or cushion
    tracks: pd.DataFrame              # the ball tracks between the strike and t_rest
    pocketed: dict = field(default_factory=dict)   # track id -> pocket name ('pocket' events, find_events(pockets=))
    lost: list = field(default_factory=list)       # track ids whose track ended while moving, not in a pocket
    ignored: list = field(default_factory=list)    # split_shots(strict=True): ball tracks alive at the strike that
                                                   # did not rest before it (hand / cue clutter), left out of the shot

    @property
    def complete(self) -> bool:
        """Every ball at rest (or gone: a track that ended no longer counts as moving) before the next strike."""
        return bool(np.isfinite(self.t_rest))

    @property
    def scorable(self) -> bool:
        """Complete, and every ball's outcome is known: at rest (final) or in a pocket (pocketed), none lost."""
        return self.complete and not self.lost


@dataclass
class StrictShotParams:
    """Thresholds of `split_shots(strict=True)`. Values chosen on clip `_3`, frames
    420-2820 and 6790-7330, two detector runs (see `resting_before` and `moves_away` for the numbers)."""
    rest_detected: float = 0.5     # detected on >= this fraction of the data frames of the pre-strike window
    rest_spread: float = 0.008     # m: 90th percentile of the distance of those detections to their median
    rest_min_points: int = 5       # and at least this many detections
    post_window: float = 0.25      # s after the strike in which the struck ball must move away (`moves_away`)
    post_detected: float = 0.5     # detected on >= this fraction of the data frames of that window
    min_straight: float = 0.7      # displacement / path length, up to where the ball comes to rest
    min_move: float = 0.02         # m: displacement at the end of the window
    merge_window: float = 0.15     # s: strikes closer than this are one shot (the earliest is the struck ball)
    tie: float = 0.005             # s: strikes closer than this are simultaneous: the faster one is the struck ball
    flip_modes: bool = False       # also accept a ball whose circle fit flips between TWO places (`two_modes`)
    flip_max: float = 0.015        # m: the two places at most this far apart
    flip_min_frac: float = 0.2     # each place holds at least this fraction of the detections


def resting_before(d: pd.DataFrame, grid: np.ndarray, t_from: float, t_to: float,
                   sp: StrictShotParams) -> tuple[bool, np.ndarray | None]:
    """Did one track behave like a ball AT REST in [t_from, t_to]? Returns (yes/no, median position).

    Physical reasoning: a real shot starts from a table at rest, so every ball that takes part in it sits still
    just before the strike: its detections stay within the measurement noise of one point. A hand or a cue
    over the table that the detector mistakes for a ball wanders by centimetres, or flickers.
      * detected fraction = detections of the track / data frames in the window (`grid` = times of all the rows
        of the ball tracks; counting the data frames, not the track's own rows, so that a track born inside
        the window is not favoured). Threshold 0.5, as in `select_ball_tracks`: a ball touching another one,
        or partly hidden by the cue just before the strike, is found on about half of the frames (clip `_3`:
        the yellow struck at 7.43 s, 0.62; resting balls down to 0.57). On that clip the detected fraction
        alone does NOT separate the clutter (the hand track classed 'cue' at 27.36 s: 0.82), the spread does.
      * spread = 90th percentile of |p_i - median|. For pure Gaussian noise of sigma per axis the radial
        distance follows a Rayleigh law, whose 90th percentile is sigma sqrt(2 ln 10) = 2.15 sigma = 4.3 mm
        with the tracker's sigma_z = 2 mm. The cue or the hand covering part of a ball moves its detected
        centre by a few mm more (largest seen on resting balls: 6.5 mm). Threshold 8 mm (~4 sigma). The
        clutter tracks alive at a strike have 18 mm to 1 m (one at 10.8 mm, which also fails the fraction).
    The 90th percentile, not the maximum: one wrong association must not exclude a ball.
    sp.flip_modes (optional, off by default): a ball imaged as an ellipse at the image edge has a circle fit that
    flips between two solutions 6-12 mm apart (shot_002, cue ball at the right end): its 90th
    percentile is 7-12 mm, at the threshold. With the clutter guards its track keeps ALL its own detections and
    the test fails (149.79 and 283.53 s); without them it passed only because hand tracks took part of the flipped
    detections. Then `two_modes` is also tried: the ball is at rest if its detections form two tight places."""
    n_frames = int(np.count_nonzero((grid >= t_from - 1e-9) & (grid <= t_to + 1e-9)))
    w = d[d.detected & (d.t >= t_from - 1e-9) & (d.t <= t_to + 1e-9)]
    if n_frames == 0 or len(w) < sp.rest_min_points or len(w) / n_frames < sp.rest_detected:
        return False, None
    p = w[["x_det", "y_det"]].to_numpy()
    m = np.median(p, axis=0)
    ok = bool(np.percentile(np.hypot(*(p - m).T), 90) <= sp.rest_spread)
    if not ok and sp.flip_modes:
        ok = two_modes(p, sp)
    return ok, m


def two_modes(p: np.ndarray, sp: StrictShotParams) -> bool:
    """Are the points p (N, 2) two tight places (a resting ball whose circle fit flips)? 2-means from scratch:
    start from the two points farthest apart along the main axis, assign each point to the nearer centre, move the
    centres to the means, 10 times. Accept if the centres are <= flip_max apart, each place holds >= flip_min_frac
    of the points, and the 90th percentile of the distance of each point to ITS centre is <= rest_spread / 2
    (4 mm: the noise of one solution). A hand wanders by centimetres and is not two tight places."""
    c = p - p.mean(axis=0)
    axis = np.linalg.svd(c, full_matrices=False)[2][0]           # main direction of the scatter
    s = c @ axis
    centres = np.array([p[np.argmin(s)], p[np.argmax(s)]], float)
    for _ in range(10):
        lab = np.argmin(np.hypot(*(p[:, None, :] - centres[None]).transpose(2, 0, 1)), axis=1)
        if lab.min() == lab.max():
            return False
        centres = np.array([p[lab == k].mean(axis=0) for k in (0, 1)])
    frac = np.bincount(lab, minlength=2) / len(p)
    spread = np.hypot(*(p - centres[lab]).T)
    return bool(np.hypot(*(centres[0] - centres[1])) <= sp.flip_max and frac.min() >= sp.flip_min_frac
                and np.percentile(spread, 90) <= sp.rest_spread / 2)


def moves_away(d: pd.DataFrame, grid: np.ndarray, p0: np.ndarray, t0: float, sp: StrictShotParams) -> bool:
    """After a real strike the ball leaves its resting point p0 on a straight line (it slides, then rolls, in
    the direction of the cue: no curve before the first collision or cushion, which come later than the first
    frames). Polyline p0, p_1 ... p_n = detections in (t0, t0 + post_window]; p_j = the first point from which
    the ball stays within rest_spread of p_n (it is at rest again; j = n if it still moves):
        straightness  |p_j - p0| / path length p0 -> p_j   >= min_straight   (1 for a straight path)
        displacement  |p_n - p0|                           >= min_move
    Cutting the path at p_j, a struck ball that hits a ball at once and stops (a stun shot) is not penalised
    by the noise of its detections at rest afterwards (~1.8 mm per step, i.e. 2 cm over 12 frames).
    The false strikes of clip `_3` are a resting ball's track that jumps onto the hand or the cue
    passing next to it (practice strokes) and comes back (|p_n - p0| = 0-1 mm), or zig-zags along the stroke
    (whole-window straightness 0.03-0.3). True strikes: straightness 0.96-1.00, 25-62 cm in 0.2 s.
    The ball must also be SEEN moving: detected on >= post_detected of the data frames of the window (`grid` =
    times of all the ball-track rows). True strikes: 11-14 of 15 frames (the moving ball is blurred, but found);
    a resting red whose track grabbed a red carried by hand for 2-3 frames and then waited 0.75 s for its ball
    to be seen again at the same place: 2-3 of 15. A strike hidden right after the cue hits is rejected too.
    Not handled: a cue ball struck into a ball touching it that stops at once (net displacement < 2 cm)."""
    n_frames = int(np.count_nonzero((grid > t0) & (grid <= t0 + sp.post_window + 1e-9)))
    w = d[d.detected & (d.t > t0) & (d.t <= t0 + sp.post_window + 1e-9)]
    if len(w) < 2 or len(w) < sp.post_detected * n_frames:
        return False
    p = np.vstack([p0, w[["x_det", "y_det"]].to_numpy()])
    away = np.flatnonzero(np.hypot(*(p - p[-1]).T) > sp.rest_spread)
    j = int(away[-1]) + 1 if len(away) else 0          # first point of the final rest (n if still moving)
    path = float(np.hypot(*np.diff(p[:j + 1], axis=0).T).sum())
    net = float(np.hypot(*(p[j] - p0)))
    return bool(np.hypot(*(p[-1] - p0)) >= sp.min_move and net >= sp.min_straight * path)


def strict_strikes(tracks: pd.DataFrame, events: pd.DataFrame, before: tuple = (0.5, 0.03),
                   min_strike_speed: float = 0.3, sp: StrictShotParams | None = None,
                   v_rest: float = 0.05) -> pd.DataFrame:
    """The strikes of a clip, under the rule "a shot starts from a ball at rest" (split_shots(strict=True)).

    A jump of track A at time t (any kind but 'stop' / 'pocket', speed_after >= min_strike_speed) is a strike if
      1. A was a ball at rest in [t - before[0], t - before[1]] (`resting_before`). This rejects the 'start'
         events of hand / cue tracks. It also replaces the 0.08 s line fit that find_events uses to decide
         'start': a struck ball pushed by the cue tip during the last frames gets speed_before = 0.059 m/s
         > v_rest and is called a 'turn' (clip `_3`, 39.10 s, fast detector run);
      2. if find_events called it a 'collision', the other track was ALSO at rest then (`resting_before`, and
         filtered speed < v_rest at its last row before t): no moving ball could have hit A, so A was struck
         (same clip, 20.09 s: the cue ball, 5.6 cm from a resting red, is struck into C2 and find_events sees
         a 'collision' with the red);
      3. A then moves away on a straight line (`moves_away`): rejects a resting ball's track that jumps onto
         the passing cue and back.
    Strikes closer than `merge_window` form ONE shot (a collision right after the strike can look like a
    second start): the struck ball is the earliest, the faster one if they are simultaneous (within `tie`).
    split_shots(strict=True) then also drops the non-'start' strikes made while a shot is still in progress.
    Returns the kept events (columns of find_events), sorted by time."""
    sp = sp or StrictShotParams()
    by_track = {tid: d for tid, d in tracks.groupby("track")}
    grid = np.unique(tracks.t.to_numpy())
    cand = events[~events.kind.isin(["stop", "pocket"]) & (events.speed_after >= min_strike_speed)]
    keep = []
    for i, e in cand.iterrows():
        d = by_track.get(e.track)
        if d is None:
            continue
        ok, p0 = resting_before(d, grid, e.t - before[0], e.t - before[1], sp)
        if not ok:
            continue
        if e.kind == "collision":
            other = by_track.get(int(str(e.detail).split()[-1]))
            if other is None or not resting_before(other, grid, e.t - before[0], e.t - before[1], sp)[0]:
                continue
            prev = other[other.t <= e.t]                 # ... and still at rest at the collision time
            if not len(prev) or prev.speed.iloc[-1] >= v_rest:
                continue
        if moves_away(d, grid, p0, e.t, sp):
            keep.append(i)
    strikes = cand.loc[keep].sort_values("t", kind="stable")
    ts, out, k = strikes.t.to_numpy(), [], 0
    while k < len(strikes):                      # group = the strikes within merge_window of the group's first
        j = k
        while j < len(ts) and ts[j] <= ts[k] + sp.merge_window:
            j += 1
        group = strikes.iloc[k:j]
        first = group[group.t <= ts[k] + sp.tie]
        out.append(first.sort_values("speed_after", ascending=False, kind="stable").index[0])
        k = j
    return strikes.loc[out]


def split_shots(tracks: pd.DataFrame, events: pd.DataFrame, v_rest: float = 0.05, hold: float = 0.5,
                before: tuple = (0.5, 0.03), after: float = 0.3, min_strike_speed: float = 0.3,
                strict: bool = False, strict_params: StrictShotParams | None = None) -> list[ShotRecord]:
    """Cut a tracked clip (ball tracks + their events) into shots, one per 'start' event faster than
    `min_strike_speed` (slower starts are a hand placing a ball, or detections of the hand itself).

    Start positions: median of each ball's detections in [t_strike - 0.5 s, t_strike - 0.03 s].
    End: the first time after the strike when every ball is at rest (filtered speed < v_rest) and stays so for
    `hold` seconds, before the next strike; final positions: median of the detections over the next `after`
    seconds. A ball whose track ends while moving has been pocketed (or lost): final = None.
    If the events contain 'pocket' events (find_events(..., pockets=)), such a ball is listed in `pocketed`
    (track id -> pocket name); a ball whose track ended during the shot while moving (speed >= v_rest) and the
    data go on, without a pocket event, is listed in `lost` (the shot is then not `scorable`). Without pocket
    events every such track is `lost`.
    Between shots the players walk around the table and pick balls up: their hands and cues make false tracks
    and false starts. Such a "shot" is followed by another start before everything is at rest, so it is not
    `complete`, and only complete shots are scored.

    strict=True (thresholds in `strict_params`, a StrictShotParams) applies "a shot starts from a table at
    rest", which makes the cut robust to the clutter tracks that pass select_ball_tracks:
      * the strikes are `strict_strikes`: jumps of a ball that was at rest and then moves away on a straight
        line; strikes within merge_window are one shot (struck = the earliest). While a shot is in progress
        (not yet at rest) only a find_events 'start' (no ball touched it) can be a new strike: a 'collision',
        'turn' or 'cushion' of a resting ball then is the shot itself reaching it (a ball pushed through a
        touching neighbour, whose hitter is not the nearest track; a track confusion during the shot);
      * the PARTICIPANTS of a shot are the alive ball tracks at rest in the same pre-strike window
        (`resting_before`); only they enter start, final, lost, the "every ball at rest" test and `tracks`.
        The others are listed in `ignored`: a hand moving over the table does not keep a shot from being
        complete, and is not simulated as a ball. A strict strike before rest still ends the shot (incomplete).
    strict=False: every 'start' event is a strike."""
    sp = strict_params or StrictShotParams()
    times = np.unique(tracks.t.to_numpy())
    last_row = tracks[tracks.detected].sort_values("t").groupby("track").tail(1).set_index("track")
    shot = lambda s, t_next: _one_shot(tracks, events, s, t_next, times, last_row, v_rest, hold, before, after,
                                       sp if strict else None)
    if not strict:
        starts = events[(events.kind == "start") & (events.speed_after >= min_strike_speed)].sort_values("t")
    else:
        # inside a shot in progress balls move and hit each other: there only find_events' 'start' (no ball
        # touched it) may end the shot. The other kinds become strikes only once the previous shot is at rest.
        kept = []
        for _, c in strict_strikes(tracks, events, before, min_strike_speed, sp, v_rest).iterrows():
            if kept and c.kind != "start":
                prev = shot(kept[-1], np.inf)
                if not (prev.complete and prev.t_rest <= c.t):
                    continue
            kept.append(c)
        starts = pd.DataFrame(kept, columns=events.columns)
    return [shot(s, starts.t.iloc[k + 1] if k + 1 < len(starts) else np.inf)
            for k, (_, s) in enumerate(starts.iterrows())]


def _one_shot(tracks, events, s, t_next, times, last_row, v_rest, hold, before, after,
              sp: StrictShotParams | None) -> ShotRecord:
    """The ShotRecord of the strike event `s`, the next strike being at t_next (split_shots; sp = None: not
    strict)."""
    t0 = s.t
    alive = [tid for tid, d in tracks.groupby("track") if d.t.iloc[0] <= t0 - 0.2 and d.t.iloc[-1] >= t0]
    ignored = []
    if sp is not None:                       # participants = the alive tracks resting before the strike
        rests = {tid: resting_before(tracks[tracks.track == tid], times, t0 - before[0], t0 - before[1], sp)[0]
                 for tid in alive}
        ignored = [tid for tid in alive if not rests[tid]]
        alive = [tid for tid in alive if rests[tid]]
    window = tracks[tracks.track.isin(alive) & (tracks.t >= t0 - before[0]) & (tracks.t < t_next)]
    start = {}
    for tid in alive:
        d = window[(window.track == tid) & window.detected & (window.t < t0 - before[1])]
        start[tid] = d[["x_det", "y_det"]].median().to_numpy() if len(d) else None
    start = {tid: p for tid, p in start.items() if p is not None}

    # every ball at rest for `hold` seconds: speeds on a common time grid (a finished track counts as at rest)
    after_strike = window[window.t >= t0 + 0.3]
    grid = np.sort(after_strike.t.unique())
    moving = np.zeros(len(grid), bool)
    for tid, d in after_strike.groupby("track"):
        on = (grid >= d.t.iloc[0]) & (grid <= d.t.iloc[-1])
        moving[on] |= np.interp(grid[on], d.t, d.speed) >= v_rest
    t_rest = np.nan
    for i in np.flatnonzero(~moving):
        later = (grid >= grid[i]) & (grid <= grid[i] + hold)
        if grid[-1] >= grid[i] + hold and not moving[later].any():
            t_rest = float(grid[i])
            break

    final = {}
    for tid in start:
        d = window[(window.track == tid) & window.detected]
        if np.isfinite(t_rest) and d.t.iloc[-1] >= t_rest:
            q = d[(d.t >= t_rest) & (d.t <= t_rest + after)]
            final[tid] = q[["x_det", "y_det"]].median().to_numpy() if len(q) else None
        else:
            final[tid] = None
    hits = events[(events.track == s.track) & (events.t > t0 + 1e-6) & events.kind.isin(["collision", "cushion"])]
    first_hit = float(hits.t.min() - t0) if len(hits) else np.nan
    end = t_rest + after if np.isfinite(t_rest) else min(t_next, tracks.t.max())

    # outcome of the balls whose track ended before the shot did (at rest, the next strike or the data end)
    t_stop = t_rest if np.isfinite(t_rest) else min(t_next, tracks.t.max())
    pots = events[(events.kind == "pocket") & events.track.isin(list(start)) & (events.t > t0)
                  & (events.t <= t_stop + 1e-6)]
    pocketed = {int(e.track): e.detail for _, e in pots.iterrows()}
    lost = [tid for tid in start if tid not in pocketed and last_row.t[tid] < t_stop - 1e-6
            and last_row.speed[tid] >= v_rest and data_continue(times, last_row.t[tid])]
    return ShotRecord(t_strike=float(t0), struck=int(s.track), t_rest=t_rest, start=start, final=final,
                      first_hit=first_hit, tracks=window[window.track.isin(list(start)) & (window.t <= end)].copy(),
                      pocketed=pocketed, lost=lost, ignored=ignored)
