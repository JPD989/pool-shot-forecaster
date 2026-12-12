"""Per-frame fusion of the hybrid ball detector.

The pipeline's FastDetector finds a ball only if the COLOUR detector (pool.detection) finds it; the
ball CNN (pool.cnn) only says where to look. Two known failures (session 2026-11-27_redyellow_tripod): the black
ball in daylight is dark grey and ties with the dark-blue shadows of the cloth model, so colour never finds it;
and colour misses some other balls that the CNN boxes. The fusion adds two other sources of balls to the colour detections of a
frame:

  * the BLACK PASS (pockets.black_on_table): background subtraction against the session's empty table, then a
    ball-sized disc that changed and is very dark. Independent of the cloth colour model and of the CNN, and it
    works when the black ball touches another ball (where the CNN misses it);
  * ORPHAN CNN BOXES (hybrid.ball_from_box): a CNN box with no detection in it is checked by an edge-based RANSAC
    circle fit (no colour labels), the colour inside the circle giving the class. A ball found that way is
    FOLLOWED on the next frames (same box_fn on a square around its constant-velocity prediction), because the
    CNN runs on the whole crop only every ~30 frames.

Rules, in the order they are applied in Fusion.__call__ (each rule is marked in the code as "rule k"):
  1. No regression: every colour detection that is not 'black' is returned unchanged (same object, same order,
     first in the output) with its ball score unchanged. The fusion only ADDS balls, and decides about 'black'.
  2. The black ball (only if `empty` is given; with empty=None the black pass is off and every colour detection,
     'black' included, passes through untouched). Every colour 'black' is dropped: colour cannot tell the black
     ball from a dark pocket (a known failure of the colour detector), so the black pass is the only source of
     the black ball. A per-frame detector is never perfect (on session 2026-11-10_redyellow_tripod clip `_3` the
     resting black's centre scatters by 4-15 mm and a few detections are false, far away), and the tracker turns
     that scatter into start / cushion / turn events of a "moving" ball. Three facts it does not use are used here:
     * THERE IS ONE BLACK BALL: at most one black row per frame; the fusion keeps one HELD black ball.
     * A BALL AT REST STAYS WHERE IT IS, AND THE IMAGE SAYS WHETHER IT RESTS. No speed criterion anywhere (a slow
       roll, 1-2 px per frame, would look like a rest): a moving held ball enters a REST EPISODE when its own
       area (within black_rest_radii = 1.5 r of its measured centre: the ball and its rim, not the cue or a hand
       moving next to it) is unchanged between consecutive frames on black_rest_frames = 3 frames in a row.
       "Unchanged" is the test of pipeline.FastDetector._still: at most reuse_max_px = 20 pixels with a colour channel moved by more
       than change_level = 30. A rolling ball changes far more pixels than that, so it stays MOVING. The
       episode's reference patch is cut at its first measurement.
       - rule 2a: patch UNCHANGED with respect to the reference -> the ball is still there: the held detection is
         output again (same u, v, r_px, score; this frame's frame and t) and black_fn is not called. To let the
         estimate settle without making it jump, the first black_settle = 9 frames of the episode are still
         measured (a candidate within black_settle_radii = 0.5 r of the held position is a measurement) and the
         held position is the MEDIAN of the episode's measurements so far (u, v, r separately), frozen after.
       - rule 2b: patch CHANGED -> "is the ball still there?" is asked directly, on the ball's own disc (radius
         black_disc_radii = 0.8 r around the held position): if at most black_still_frac = 0.15 of its pixels
         changed with respect to the reference, what changed is around it (the cue, a hand's shadow, another ball
         arriving): the held position is output, black_fn is not called, and whatever a detector would say
         elsewhere is not the ball (on the match, session 2026-11-27_redyellow_tripod, frame 66043, one bad circle
         0.7 r away, fitted on the ball and its shadow while the cue moved next to it, had become the held
         position). After black_refresh
         = 9 such frames in a row a new reference patch is taken (a durable change, e.g. a ball stopped next to
         it), keeping the held position.
       - rule 2c: more of the disc changed (the ball left, or something covers it), or the ball is moving:
         black_fn is called (up to black_max_detections = 3 candidates, best first); the reach gate is
         black_reach_radii r x (frames since its last measurement) = 6 r per frame (capped at the image
         diagonal) around the constant-velocity prediction. A MOVING ball takes the nearest candidate in the gate
         at once (motion per frame from its last two accepted measurements). A ball HELD AT REST looks at the
         distance d of that candidate to its held position: d <= black_same_radii r = 0.15 r: it is where it
         was, the held position is output; d >= black_leave_radii r = 0.75 r: it left, accepted at once,
         moving; in between (a slow departure, or a poor measurement of a ball that did not move: on clip `_3` the
         resting black, half hidden in the pocket jaws, is measured with up to 0.21 r of scatter) NOTHING is
         output and the candidate is remembered for one frame: if the next candidate is farther by at least
         black_leave_step r = 0.1 r and within 1 r of the constant-velocity continuation of (held -> first
         candidate), the ball is leaving (accepted, moving: a slow departure costs one frame without a row, never
         a wrong position); otherwise it is forgotten. No candidate in the gate: no black row on this frame; the
         held state is kept for black_keep = 30 frames (hidden by a hand or the cue: as soon as its disc is
         unchanged again, rule 2a/2b output the held position again), then dropped.
     * A FAR DETECTION MUST PERSIST (rule 2d): a candidate outside the gate, or any candidate when nothing is
       held, is only output once CONFIRMED: seen on black_confirm = 3 consecutive frames, each within 1 r of the
       constant-velocity prediction from the previous ones (one pending track per candidate place; a pending
       track that misses a frame is dropped). It then becomes the held ball, moving (a 2-frame delay when the
       black is first found or re-acquired elsewhere); the earlier frames are not output.
     Ball score of the black row = max(its detection score, the best CNN box containing it when the CNN ran,
     and for a repeated detection its previous ball score).
     CAMERA MOTION: the tripod shakes by a few px when people walk (hence a registration G per frame). The held
     position, the rest-episode median, the predictions, the gates and the pending tracks are all kept in the
     REFERENCE frame's undistorted pixels, p_ref = G^-1 undistort(u, v) (as stabilise.pixel_to_table_moved and
     pockets.EmptyTable.warped; G = None: identity); a held ball is output at distort(G p_ref) with this frame's
     G, so its table coordinates are constant by construction. The patch tests cut the current patch at the
     reference position re-projected into the current frame, by bilinear re-sampling at the sub-pixel position
     (cv2.warpAffine), so a camera shift is not a change (a cut rounded to the pixel was: see _cut). Only r_px
     stays in raw pixels (a shift of a few px does not change it).
  Rules 3 and 4 only add balls the colour detector does NOT see, not its flicker: every non-black colour
  detection of the last colour_memory = 60 frames is remembered (in reference-frame pixels, as the black ball);
  an orphan box is not turned into a ball if a remembered colour detection lies within 1 r of the box's centre
  (tested before box_fn) or of the ball box_fn returns (after), and a followed ball is dropped as soon as that
  is true. On the match (session 2026-11-27_redyellow_tripod) every non-black ball the box path added (51 rows) was
  a ball colour detected within 2 frames, 1-4 px away: mixing two estimators on one ball only added jitter (a false 'start').
  4. Followed balls (applied before rule 3, so that a box around a followed ball is not searched twice): each is
     re-measured with box_fn on a square of half-size follow_radii r + |motion per frame| x frames since it was
     measured + margin_px around its prediction. It is dropped (no output, no longer followed)
       - as soon as an earlier source (a colour detection, or the black pass) has a ball within one radius of
         its prediction: that source has it again, no duplicate;
       - if it is the black ball and the black pass gave a black ball this frame;
       - after keep_missed consecutive frames without a measurement;
       - when, on a frame where the CNN ran on the whole crop, no box of score >= follow_min_score contains it
         for the cnn_misses-th CNN frame in a row (the CNN no longer sees a ball there: protects against
         following a hand).
  3. Orphan boxes (only on frames where the CNN ran on the whole crop): a box of score >= box_min_score that
     contains no fused detection (centre inside the box grown by grow x r, as cnn.score_at does) and no followed
     ball's prediction goes to box_fn. A ball found is added (ball score = the box score) and followed from the
     next frame on. A 'black' one is not added if the black pass gave a black ball this frame (one black ball;
     the background-subtraction centre is the authority, so the estimate does not alternate between two
     estimators).
  5. Never two fused detections within one radius (the larger of the two r_px) of each other: the earlier source
     wins (colour, then the black pass, then followed balls, then orphan boxes).

Followed balls are bookkept in raw pixels with the same constant-velocity prediction as pipeline._Ball:
position at frame f = last measured position + (motion per frame) x (f - last measured frame), the motion per
frame being the displacement between its last two measurements divided by the frames between them.
"""
from __future__ import annotations

import time
from collections import Counter, deque
from dataclasses import dataclass, replace

import cv2
import numpy as np

from pool import geometry as g
from pool.types import Detection


@dataclass(frozen=True)
class FusionParams:
    """Fusion settings. Distances in raw pixels; r = the ball's image radius (r_px, ~14-20 px in 4K)."""
    box_min_score: float = 0.5     # rule 3: an orphan CNN box needs at least this score to be checked by box_fn
                                   # (pool.cnn's own threshold is 0.3; 0.5 keeps weak boxes on hands out)
    follow_min_score: float = 0.3  # rule 4: a CNN box of at least this score "still sees" a followed ball
    cnn_misses: int = 2            # rule 4: a followed ball is dropped on the cnn_misses-th CNN frame in a row
                                   # without such a box (one miss is tolerated: a ball touching another one)
    grow: float = 0.5              # a point is "in" a box grown by grow x r on every side (as cnn.score_at)
    same_radii: float = 1.0        # rules 2, 4, 5: two centres closer than same_radii x r are the same ball
    follow_radii: float = 2.0      # rule 4: half-size of a followed ball's square = follow_radii r
    margin_px: float = 4.0         # ... + |predicted motion| + margin_px
    keep_missed: int = 15          # rule 4: dropped after this many consecutive frames without a measurement
    # rule 2, the black ball (see the module docstring)
    black_max_detections: int = 3  # candidates asked from black_on_table (pockets.BlackParams(max_detections=))
    black_patch_radii: float = 2.0 # reference patch half-size = black_patch_radii r + black_margin_px
    black_margin_px: float = 6.0
    change_level: int = 30         # a patch pixel changed if a colour channel moved by more than this ...
    reuse_max_px: int = 20         # ... and the patch is unchanged with at most this many changed pixels
                                   # (both as pipeline.FastParams: a ball shifted by 1 px changes ~100 pixels)
    black_settle: int = 9          # frames of a rest episode still measured (held position = their median)
    black_settle_radii: float = 0.5  # a candidate within this many r of the resting held ball measures it
    black_reach_radii: float = 6.0 # reach gate of the held ball: this many r per frame since its last measurement
    black_confirm: int = 3         # a candidate outside the gate is output after this many consecutive frames
    black_keep: int = 30           # frames a held ball is kept without being seen (hidden by a hand, the cue)
    black_rest_frames: int = 3     # a moving ball is at rest after this many frames in a row with its own area
                                   # unchanged since the previous frame (no speed criterion) ...
    black_rest_radii: float = 1.5  # ... its own area = within this many r of its measured centre
    black_disc_radii: float = 0.8  # rule 2b: the ball's own disc = this many r around the held position ...
    black_still_frac: float = 0.15 # ... the ball is still there if at most this fraction of it changed
                                   # (synthetic dark ball, r = 10 px, test_disc_change_calibration: 0 when only
                                   # the surroundings change (a ball touching it), 1 when it left; but a uniform
                                   # ball's inner disc barely changes when it SHIFTS: 0 up to 2 px, 0.005 at 3 px,
                                   # 0.15 at 5 px = 0.5 r: a slow departure from rest is seen late)
    black_refresh: int = 9         # rule 2b for this many frames in a row: a new reference patch
    black_same_radii: float = 0.15 # rule 2c, resting ball whose disc changed: a candidate this close (x r) to the
                                   # held position is the ball where it was (clip 3: measurements of the resting
                                   # black scatter by 0.07 r median, 0.21 r max) ...
    black_leave_radii: float = 0.75  # ... this far: it left (accepted at once); in between: ambiguous
    black_leave_step: float = 0.1  # ambiguous then farther by this x r on the next frame, on the line: leaving
    # rules 3 and 4
    colour_memory: int = 60        # frames the colour detections are remembered: a box within 1 r of one of
                                   # them is the colour detector's flicker, not a ball it does not see

@dataclass
class _Followed:
    """A ball found by box_fn (rule 3), followed on the next frames (rule 4); raw pixels."""
    u: float
    v: float
    r: float
    cls: str
    score: float                   # its ball score: the CNN box score at the last CNN frame that saw it
    du: float = 0.0                # motion per frame (px), from its last two measurements
    dv: float = 0.0
    frame: int = 0                 # last frame it was measured on
    cnn_misses: int = 0            # consecutive CNN frames without a box containing it

    def predicted(self, frame: int) -> np.ndarray:
        n = frame - self.frame
        return np.array([self.u + self.du * n, self.v + self.dv * n])


@dataclass
class _Black:
    """The held black ball (rule 2). Positions (x, y) are in REFERENCE-frame undistorted pixels ("ref px": the
    undistorted pixels of the frame the session pose was fitted on, i.e. undistort(u, v) mapped by G^-1), so
    that a camera shake does not move a ball at rest; r_px stays in raw pixels."""
    det: Detection                 # its last accepted detection (class, score; u, v, r_px replaced on output)
    x: float
    y: float
    r: float
    score: float                   # its ball score
    dx: float = 0.0                # motion per frame (ref px), from its last two accepted measurements
    dy: float = 0.0
    frame: int = 0                 # last frame it was measured or held on
    meas: list = None              # measurements (x, y, r) of the current rest episode; None = moving
    ref: tuple = None              # (x, y, half, patch): reference patch, cut at the episode's first measurement
    n_measured: int = 0            # frames of the episode on which black_fn was called
    n_changed: int = 0             # consecutive frames held with the surroundings changed (rule 2b)
    still_run: int = 0             # moving: consecutive frames with its patch unchanged since the previous frame
    leave: tuple = None            # at rest: (candidate, frame) of an ambiguous measurement on the last frame


def _nearest_first(cands: list, x: float, y: float) -> list:
    """Candidates (Detection, x, y) sorted by distance to (x, y)."""
    return sorted(cands, key=lambda q: np.hypot(q[1] - x, q[2] - y))

def _in_box(u: float, v: float, r: float, box, grow: float) -> bool:
    """Is (u, v) inside box (x0, y0, x1, y1, ...) grown by grow x r on every side?"""
    m = grow * r
    return box[0] - m <= u <= box[2] + m and box[1] - m <= v <= box[3] + m


def _box_score(u: float, v: float, r: float, boxes, grow: float) -> float:
    """Best score of the boxes containing (u, v) (grown by grow x r), 0 if none (cnn.score_at for one point)."""
    return max((float(b[4]) for b in boxes if _in_box(u, v, r, b, grow)), default=0.0)


class Fusion:
    """Colour detections + black pass + orphan CNN boxes (+ the balls found from boxes, followed) for one frame.
    One instance per worker, frames in increasing order (it keeps the followed balls between frames).
    See the module docstring for the rules."""

    def __init__(self, cam, pose, model, R_obj: float, R_cue: float, empty=None,
                 params: FusionParams = FusionParams(), box_fn=None, black_fn=None, black_params=None):
        self.cam, self.pose, self.model, self.R_obj, self.R_cue = cam, pose, model, R_obj, R_cue
        self.empty, self.p = empty, params
        self._box_fn, self._black_fn = box_fn, black_fn
        self.followed: list[_Followed] = []
        self._black_params = black_params  # passed to black_fn; None with the default black_fn = built lazily
        self.black: _Black | None = None   # rule 2: the held black ball
        self.pending: list[list[Detection]] = []   # rule 2c: candidate tracks waiting for confirmation
        self._prev_img, self._prev_G = None, None   # the previous frame and its G (the rest test, rule 2)
        self._colour = deque()             # (frame, (N, 3) ref px x, y and r) of the recent colour detections
        self.stats = Counter()     # calls and seconds ('s: ...') per source, balls added per source and class

    # -- the two sources (imported lazily: this module imports even if they are missing)
    def box_fn(self, img, box, frame, t):
        if self._box_fn is None:
            from pool.hybrid import ball_from_box
            self._box_fn = ball_from_box
        return self._box_fn(img, tuple(float(c) for c in box[:4]), self.cam, self.pose, self.model,
                            self.R_obj, self.R_cue, frame=frame, t=t)

    def black_fn(self, img, G, frame, t):
        if self._black_fn is None:
            from pool import pockets
            self._black_fn = pockets.black_on_table
            if self._black_params is None:
                try:
                    self._black_params = pockets.BlackParams(max_detections=self.p.black_max_detections)
                except TypeError:                           # a BlackParams without the max_detections field
                    self._black_params = pockets.BlackParams()
        return self._black_fn(img, self.empty, G, self.R_obj, frame=frame, t=t, params=self._black_params)

    def _timed(self, what: str, fn, *args):
        t0 = time.perf_counter()
        out = fn(*args)
        self.stats["s: " + what] += time.perf_counter() - t0
        self.stats["calls: " + what] += 1
        return out

    # -- helpers
    def _taken(self, u: float, v: float, r: float, fused) -> bool:
        """Rule 5: is there already a fused detection within same_radii x max(r, its r) of (u, v)?"""
        return any(np.hypot(d.u - u, d.v - v) < self.p.same_radii * max(r, d.r_px) for d in fused)

    def _square(self, b: _Followed, frame: int):
        """Rule 4: the search square of a followed ball, centred on its prediction."""
        u, v = b.predicted(frame)
        n = frame - b.frame
        half = self.p.follow_radii * b.r + float(np.hypot(b.du, b.dv)) * n + self.p.margin_px
        return (u - half, v - half, u + half + 1, v + half + 1)

    # -- reference-frame pixels ("ref px": undistorted pixels of the frame the pose was fitted on)
    def _to_ref_many(self, uv, G) -> np.ndarray:
        """Raw pixels (N, 2) of this frame -> reference-frame undistorted pixels: undistort, then G^-1 (G = None:
        identity; the conventions of stabilise.pixel_to_table_moved and pockets.EmptyTable.warped)."""
        q = np.asarray(uv, float).reshape(-1, 2)
        if len(q) and self.cam is not None:
            q = g.undistort_px(q, self.cam)
        if len(q) and G is not None:
            q = g.apply_homography(np.linalg.inv(G), q)
        return q

    def _to_ref(self, u: float, v: float, G) -> np.ndarray:
        return self._to_ref_many([[u, v]], G)[0]

    def _to_img(self, x: float, y: float, G) -> np.ndarray:
        """Reference-frame undistorted pixel -> raw pixel of this frame: G, then distort."""
        q = np.array([[x, y]], float)
        if G is not None:
            q = g.apply_homography(G, q)
        if self.cam is not None:
            q = g.distort_px(q, self.cam)
        return q[0]

    # -- the colour memory (rules 3 and 4)
    def _remember_colour(self, dets, frame: int, G) -> None:
        """Every non-black colour detection of this frame, in ref px with its radius; entries older than
        colour_memory frames are forgotten."""
        keep = [d for d in dets if d.cls != "black"]
        xy = self._to_ref_many([[d.u, d.v] for d in keep], G)
        self._colour.append((frame, np.column_stack([xy, [d.r_px for d in keep]]) if keep else np.zeros((0, 3))))
        while self._colour and self._colour[0][0] <= frame - self.p.colour_memory:
            self._colour.popleft()

    def _colour_seen(self, u: float, v: float, r: float, G) -> bool:
        """Did the colour detector see a ball within same_radii x r of (u, v) (raw px of this frame) during the
        last colour_memory frames? Then a box there is its flicker, not a ball it does not see."""
        mem = np.concatenate([m for _, m in self._colour]) if self._colour else np.zeros((0, 3))
        if not len(mem):
            return False
        x, y = self._to_ref(u, v, G)
        return bool((np.hypot(mem[:, 0] - x, mem[:, 1] - y) < self.p.same_radii * np.maximum(r, mem[:, 2])).any())

    # -- rule 2: the black ball (positions in ref px, see _Black)
    def _cut(self, img, x: float, y: float, G, half: int):
        """The square of half-size `half` px of img centred EXACTLY (sub-pixel, bilinear re-sampling) on the
        re-projection of (x, y) with G, or None if it leaves the image. Sub-pixel matters: with a cut rounded to
        the pixel, the camera shake left up to 0.5 px of offset, which changed 30-70 pixels of a resting ball's
        patch on ~25 % of the frames 420-519 of session 2026-11-10_redyellow_tripod clip `_3`, above reuse_max_px =
        20; the
        bilinear cut gives 0 changed pixels on those frames (real changes, hands: 450-580)."""
        u, v = self._to_img(x, y, G)
        h, w = img.shape[:2]
        if u - half < 0 or v - half < 0 or u + half + 1 > w - 1 or v + half + 1 > h - 1:
            return None
        M = np.array([[1.0, 0.0, u - half], [0.0, 1.0, v - half]])      # patch pixel (i, j) <- img (i + u - half, ...)
        return cv2.warpAffine(img, M, (2 * half + 1, 2 * half + 1), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)

    def _half(self, r: float) -> int:
        return int(round(self.p.black_patch_radii * r + self.p.black_margin_px))

    def _patch(self, img, x: float, y: float, r: float, G) -> tuple | None:
        """Reference patch of a rest episode: (x, y, half, copy of the pixels), or None at the image border."""
        half = self._half(r)
        cut = self._cut(img, x, y, G, half)
        return None if cut is None else (x, y, half, cut.copy())

    def _changed_px(self, a, b) -> np.ndarray:
        """Pixels with a colour channel that moved by more than change_level between the patches a and b."""
        return np.abs(a.astype(np.int16) - b.astype(np.int16)).max(axis=2) > self.p.change_level

    def _unchanged(self, img, G, ref) -> bool:
        """The change test of pipeline.FastDetector._still, on the patch cut at the reference position
        re-projected into this frame (a camera shift is not a change): at most reuse_max_px changed pixels."""
        x, y, half, patch = ref
        cut = self._cut(img, x, y, G, half)
        return cut is not None and int(self._changed_px(cut, patch).sum()) <= self.p.reuse_max_px

    def _disc_changed(self, img, G, b: _Black) -> float:
        """Fraction of the ball's own disc (radius black_disc_radii r around the held position) whose pixels
        changed with respect to the reference patch (1 if the patch leaves the image)."""
        x, y, half, patch = b.ref
        cut = self._cut(img, x, y, G, half)
        if cut is None:
            return 1.0
        cu, cv = self._to_img(x, y, G)                              # the patch centre in this frame
        hu, hv = self._to_img(b.x, b.y, G)                          # the held position in this frame
        jj, ii = np.mgrid[0:2 * half + 1, 0:2 * half + 1]
        disc = np.hypot(ii - (half + hu - cu), jj - (half + hv - cv)) <= self.p.black_disc_radii * b.r
        if not disc.any():
            return 1.0
        return float(self._changed_px(cut, patch)[disc].mean())

    def _still_since_previous(self, img, G, x: float, y: float, r: float) -> bool:
        """Is the ball's own area (within black_rest_radii r of (x, y): the ball and its rim) unchanged between
        the previous frame and this one (both cut at the same ref position)? The image's test of "this ball is
        not moving". Only its own area counts: on the match, frames 65950-66100, the player's cue and hand
        moved inside the 2 r + 6 px patch on almost every frame, so with the whole patch the resting black never
        entered a rest episode and every scattered measurement was output. A ball rolling 1.3 px per frame
        still changes its rim (~57 pixels at r = 10 px, synthetic) > reuse_max_px."""
        if self._prev_img is None:
            return False
        half = self._half(r)
        now, before = self._cut(img, x, y, G, half), self._cut(self._prev_img, x, y, self._prev_G, half)
        if now is None or before is None:
            return False
        jj, ii = np.mgrid[0:2 * half + 1, 0:2 * half + 1]
        own = np.hypot(ii - half, jj - half) <= self.p.black_rest_radii * r
        return int(self._changed_px(now, before)[own].sum()) <= self.p.reuse_max_px

    def _held(self, b: _Black, frame: int, t: float, G) -> Detection:
        """The held ball as this frame's Detection: its reference position re-projected with this frame's G."""
        u, v = self._to_img(b.x, b.y, G)
        return replace(b.det, u=float(u), v=float(v), r_px=b.r, frame=frame, t=t)

    def _settle(self, b: _Black, q) -> None:
        """A measurement q = (Detection, x, y) of the resting held ball: held position = median of the episode's
        measurements (ref px; r in raw px), frozen once black_settle of them are in."""
        if len(b.meas) < self.p.black_settle:
            b.meas.append((q[1], q[2], q[0].r_px))
            b.x, b.y, b.r = (float(c) for c in np.median(np.array(b.meas), axis=0))
        b.score = max(b.score, float(q[0].score))

    def _measure(self, img, G, q, frame: int, b: _Black | None) -> _Black:
        """The held ball, moving, at the accepted measurement q = (Detection, x, y) (motion per frame from the
        previous accepted measurement of b, if any). It enters a rest episode once its patch has been unchanged
        between consecutive frames on black_rest_frames frames in a row (the image decides, not the speed)."""
        c, x, y = q
        nb = _Black(c, x, y, c.r_px, float(c.score), frame=frame)
        if b is not None:
            n = max(1, frame - b.frame)
            nb.dx, nb.dy = (x - b.x) / n, (y - b.y) / n
            nb.still_run = b.still_run
        nb.still_run = nb.still_run + 1 if self._still_since_previous(img, G, x, y, c.r_px) else 0
        if nb.still_run >= self.p.black_rest_frames:
            nb.dx = nb.dy = 0.0
            nb.meas, nb.ref, nb.n_measured = [(x, y, c.r_px)], self._patch(img, x, y, c.r_px, G), 1
            self.stats["black: rest episodes"] += 1
        return nb

    def _rest_or_leave(self, img, G, b: _Black, q, frame: int, t: float):
        """Rule 2c for a ball HELD AT REST whose disc changed: q = (Detection, x, y), the candidate nearest the
        held position inside the gate, d = its distance to the held position (ref px).
          d <= black_same_radii r (0.15): the ball is where it was: the held position is output (rest goes on;
             the measurement joins the median only while the episode is still settling);
          d >= black_leave_radii r (0.75): it left: q is accepted at once, the ball is moving;
          in between (a slow departure, or a poor measurement of a ball that did not move): nothing is output
             and q is remembered; on the next frame, a candidate farther from the held position by at least
             black_leave_step r (0.1) and within 1 r of the constant-velocity continuation of (held -> q) means
             the ball is leaving: accepted, moving (a slow departure costs one frame without a row, never a wrong
             position); otherwise the remembered candidate is forgotten and the frame goes through these rules.
        Returns (Detection or None, score), always (None only from the 'nothing output' case)."""
        p = self.p
        d = float(np.hypot(q[1] - b.x, q[2] - b.y))
        if d <= p.black_same_radii * b.r:
            if len(b.meas) < p.black_settle:
                self._settle(b, q)
            b.frame, b.n_changed, b.leave, self.pending = frame, b.n_changed + 1, None, []
            if b.n_changed >= p.black_refresh:
                b.ref, b.n_changed = self._patch(img, b.x, b.y, b.r, G), 0
                self.stats["black: reference refreshed"] += 1
            self.stats["black: measured in place"] += 1
            return self._held(b, frame, t, G), b.score
        self.pending = []
        if d < p.black_leave_radii * b.r and b.leave is not None:       # the second frame of an ambiguous move
            (c0, x0, y0), f0 = b.leave
            k = max(1, f0 - b.frame)
            cx, cy = x0 + (x0 - b.x) / k * (frame - f0), y0 + (y0 - b.y) / k * (frame - f0)
            if (d >= float(np.hypot(x0 - b.x, y0 - b.y)) + p.black_leave_step * b.r
                    and np.hypot(q[1] - cx, q[2] - cy) <= p.same_radii * b.r):
                self.stats["black: left its rest (slowly)"] += 1
                seed = replace(b, x=x0, y=y0, frame=f0, meas=None, still_run=0)
                self.black = nb = self._measure(img, G, q, frame, seed)
                return self._held(nb, frame, t, G), nb.score
        if d < p.black_leave_radii * b.r:                               # ambiguous: nothing, remember q
            b.leave = (q, frame)
            self.stats["black: ambiguous, no row"] += 1
            return None, 0.0
        self.stats["black: left its rest"] += 1
        self.black = nb = self._measure(img, G, q, frame, replace(b, meas=None, still_run=0))
        return self._held(nb, frame, t, G), nb.score

    def _confirm(self, cands: list):
        """Rule 2c: pending tracks extended by the candidates (each within 1 r of its constant-velocity
        prediction, nearest pairs first); tracks that miss this frame are dropped, unmatched candidates start new
        ones. Returns the first track with black_confirm frames, or None. Candidates are (Detection, x, y)."""
        pairs = []
        for i, tr in enumerate(self.pending):
            last = tr[-1]
            px, py = (2 * last[1] - tr[-2][1], 2 * last[2] - tr[-2][2]) if len(tr) > 1 else (last[1], last[2])
            for j, q in enumerate(cands):
                dist = float(np.hypot(q[1] - px, q[2] - py))
                if dist <= self.p.same_radii * max(q[0].r_px, last[0].r_px):
                    pairs.append((dist, i, j))
        tracks, used_i, used_j = [], set(), set()
        for _, i, j in sorted(pairs):
            if i not in used_i and j not in used_j:
                used_i.add(i)
                used_j.add(j)
                tracks.append(self.pending[i] + [cands[j]])
        tracks += [[q] for j, q in enumerate(cands) if j not in used_j]
        self.pending = tracks
        return next((tr for tr in tracks if len(tr) >= self.p.black_confirm), None)

    def _black_ball(self, img, frame: int, t: float, G):
        """Rule 2: the black row of this frame (a Detection or None) and its ball score before the CNN boxes."""
        p, b = self.p, self.black
        resting = b is not None and b.meas is not None and b.ref is not None
        if b is not None and (b.leave is None or b.leave[1] != frame - 1):
            b.leave = None                                  # a pending departure lives one frame
        if resting and self._unchanged(img, G, b.ref):                                 # rule 2a
            if b.n_measured < p.black_settle:
                found, _ = self._timed("black pass", self.black_fn, img, G, frame, t)
                b.n_measured += 1
                cands = [(c, *self._to_ref(c.u, c.v, G)) for c in found]
                near = [q for q in _nearest_first(cands, b.x, b.y)
                        if np.hypot(q[1] - b.x, q[2] - b.y) <= p.black_settle_radii * b.r]
                if near:
                    self._settle(b, near[0])
                    self.stats["black: measured"] += 1
                self.stats["black: rejected candidates"] += len(found) - min(1, len(near))
            else:
                self.stats["black: held"] += 1
            b.frame, b.n_changed, b.leave, self.pending = frame, 0, None, []
            return self._held(b, frame, t, G), b.score
        if resting and self._disc_changed(img, G, b) <= p.black_still_frac:            # rule 2b
            b.frame, b.n_changed, b.leave, self.pending = frame, b.n_changed + 1, None, []
            self.stats["black: held, surroundings changed"] += 1
            if b.n_changed >= p.black_refresh:              # a durable change around it: new reference patch
                b.ref, b.n_changed = self._patch(img, b.x, b.y, b.r, G), 0
                self.stats["black: reference refreshed"] += 1
            return self._held(b, frame, t, G), b.score

        found, _ = self._timed("black pass", self.black_fn, img, G, frame, t)          # rule 2c
        cands = [(c, *self._to_ref(c.u, c.v, G)) for c in found]
        if b is not None:
            n = max(1, frame - b.frame)
            px, py = b.x + b.dx * n, b.y + b.dy * n
            gate = min(p.black_reach_radii * b.r * n, float(np.hypot(*img.shape[:2])))
            inside = [q for q in _nearest_first(cands, px, py) if np.hypot(q[1] - px, q[2] - py) <= gate]
            if inside and b.meas is not None:               # held at rest, its disc changed: where is it?
                return self._rest_or_leave(img, G, b, inside[0], frame, t)
            if inside:                                      # moving: accepted at once
                self.pending = []
                self.stats["black: measured"] += 1
                self.stats["black: rejected candidates"] += len(found) - 1
                self.black = b = self._measure(img, G, inside[0], frame, b)
                return self._held(b, frame, t, G), b.score
            if frame - b.frame > p.black_keep:
                self.black = None
                self.stats["black: dropped (not seen)"] += 1
        confirmed = self._confirm(cands)                                               # rule 2d
        self.stats["black: rejected candidates"] += len(found) - (confirmed is not None)
        if confirmed is None:
            return None, 0.0
        self.pending = []
        self.stats["black: pending confirmed"] += 1
        prev = confirmed[-2] if len(confirmed) > 1 else None
        seed = _Black(prev[0], prev[1], prev[2], prev[0].r_px, 0.0, frame=frame - 1) if prev else None
        self.black = b = self._measure(img, G, confirmed[-1], frame, seed)
        return self._held(b, frame, t, G), b.score

    # -- one frame
    def __call__(self, img, frame: int, t: float, dets, scores, boxes, G) -> tuple[list[Detection], np.ndarray]:
        """dets, scores: the FastDetector's detections of this frame and their CNN ball scores (nan = unknown).
        boxes: the CNN boxes [x0, y0, x1, y1, score] of the whole search crop if the CNN ran on it on this
        frame, else None. G: this frame's registration homography (None = the camera did not move).
        Returns (fused detections, their ball scores), same length. dets and scores are not modified."""
        p = self.p
        scores = np.asarray(scores, float).reshape(-1)
        cnn_frame = boxes is not None
        boxes = np.asarray(boxes, float).reshape(-1, 5) if cnn_frame else np.zeros((0, 5))

        # rule 1: colour detections (not 'black') unchanged, in order, first
        if self.empty is None:                              # black pass off: everything passes through
            fused, out_scores = list(dets), [float(s) for s in scores]
        else:
            keep = [j for j, d in enumerate(dets) if d.cls != "black"]
            fused, out_scores = [dets[j] for j in keep], [float(scores[j]) for j in keep]
            self.stats["colour blacks dropped"] += len(dets) - len(keep)
        n_colour = len(fused)
        self._remember_colour(fused[:n_colour], frame, G)

        # rule 2: the black ball, by background subtraction
        black = None
        if self.empty is not None:
            d, s = self._black_ball(img, frame, t, G)
            self._prev_img, self._prev_G = img, G
            if d is not None:
                if self._taken(d.u, d.v, d.r_px, fused):    # rule 5: a colour ball is already there
                    self.stats["black pass: on a colour ball"] += 1
                else:
                    black = d
                    s = max(s, float(d.score))
                    if cnn_frame:
                        s = max(s, _box_score(d.u, d.v, d.r_px, boxes, p.grow))
                    fused.append(d)
                    out_scores.append(s)
                    self.stats["added: black pass black"] += 1

        # rule 4: followed balls, re-measured around their prediction
        still = []
        for b in self.followed:
            pu, pv = b.predicted(frame)
            if b.cls == "black" and black is not None:
                self.stats["follow dropped: black pass"] += 1
                continue
            if self._taken(pu, pv, b.r, fused[:n_colour] + ([black] if black is not None else [])):
                self.stats["follow dropped: colour has it"] += 1
                continue
            if self._colour_seen(pu, pv, b.r, G):           # colour saw a ball there in the last colour_memory
                self.stats["box: colour flicker skipped"] += 1  # frames: its flicker, not ours to fill
                continue
            d, _ = self._timed("box (follow)", self.box_fn, img, self._square(b, frame), frame, t)
            if d is not None and ((d.cls == "black" and black is not None) or self._taken(d.u, d.v, d.r_px, fused)):
                d = None                                    # rule 5 / one black ball: not this ball's measurement
            if d is not None and self._colour_seen(d.u, d.v, d.r_px, G):
                self.stats["box: colour flicker skipped"] += 1
                continue
            u, v, r = (d.u, d.v, d.r_px) if d is not None else (pu, pv, b.r)
            if cnn_frame:                                   # does the CNN still see a ball there?
                s = _box_score(u, v, r, boxes, p.grow)
                if s >= p.follow_min_score:
                    b.cnn_misses, b.score = 0, s
                else:
                    b.cnn_misses += 1
                    if b.cnn_misses >= p.cnn_misses:
                        self.stats["follow dropped: no CNN box"] += 1
                        continue
            if d is None:
                if frame - b.frame >= p.keep_missed:
                    self.stats["follow dropped: missed"] += 1
                    continue
                still.append(b)
                continue
            n = max(1, frame - b.frame)
            b.du, b.dv = (d.u - b.u) / n, (d.v - b.v) / n
            b.u, b.v, b.r, b.cls, b.frame = d.u, d.v, d.r_px, d.cls, frame
            fused.append(d)
            out_scores.append(b.score)
            self.stats[f"added: followed {d.cls}"] += 1
            still.append(b)
        self.followed = still

        # rule 3: orphan CNN boxes (best score first; stable order for equal scores: deterministic)
        if cnn_frame:
            for k in np.argsort(-boxes[:, 4], kind="stable"):
                box = boxes[k]
                if box[4] < p.box_min_score:
                    continue
                if any(_in_box(d.u, d.v, d.r_px, box, p.grow) for d in fused):
                    continue
                if any(_in_box(*b.predicted(frame), b.r, box, p.grow) for b in self.followed):
                    continue                                # a followed ball without a detection this frame: its
                                                            # square search covers this box
                if self._colour_seen((box[0] + box[2]) / 2, (box[1] + box[3]) / 2,
                                     max(box[2] - box[0], box[3] - box[1]) / 2, G):
                    self.stats["box: colour flicker skipped"] += 1
                    continue
                d, _ = self._timed("box (orphan)", self.box_fn, img, box, frame, t)
                if d is None:
                    continue
                if self._colour_seen(d.u, d.v, d.r_px, G):
                    self.stats["box: colour flicker skipped"] += 1
                    continue
                if d.cls == "black" and black is not None:
                    self.stats["orphan box: second black"] += 1
                    continue
                if self._taken(d.u, d.v, d.r_px, fused):    # rule 5
                    continue
                fused.append(d)
                out_scores.append(float(box[4]))
                self.followed.append(_Followed(d.u, d.v, d.r_px, d.cls, float(box[4]), frame=frame))
                self.stats[f"added: box {d.cls}"] += 1

        return fused, np.array(out_scores, float)
