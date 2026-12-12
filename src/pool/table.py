"""The six pockets of our table, in the table frame, from config/table.yaml.
Used by the tracker (`tracking.find_events(..., pockets=)`: a ball that disappears into a pocket) and by the
simulation (`simulation.make_table(..., pockets=)`: pooltool with these pocket mouths).

Frame: metres, origin C0 = the corner pocket nearest the camera, at the point where the two cushion-nose lines
meet; x along the long cushion [0, L], y along the short cushion [0, W], z up, z = 0 on the cloth. The pockets:

        C3 (0, W) ---------- S-far (L/2, W) ----------- C2 (L, W)          far long cushion,  y = W
          |                                               |
     left short, x = 0                              right short, x = L
          |                                               |
        C0 (0, 0) ---------- S-near (L/2, 0) ---------- C1 (L, 0)          near long cushion, y = 0  (camera side)

Jaw points. A cushion nose is straight between two pockets; the JAW POINT is where it stops being straight and
curves into the pocket. Every jaw point lies on one of the 4 nose lines (y = 0, y = W, x = 0, x = L).
  * Corner pocket: one jaw on its long cushion and one on its short cushion, both at the distance a from the
    virtual corner (the point where the two nose lines meet, e.g. (0, 0) for C0): the corner is symmetric, and
    its MOUTH WIDTH (jaw to jaw, straight) is the hypotenuse m_c = a sqrt(2), so a = m_c / sqrt(2).
  * Side pocket: two jaws on its long cushion at x = L/2 - m_s/2 and L/2 + m_s/2 (mouth width m_s, centred).

The mouth widths are those of pooltool 0.6.0's standard pocket table (`PocketTableSpecs`, a 7-foot table),
written in config/table.yaml. Its corner mouth `corner_pocket_width` = 0.118 m is measured between the points
where the nose line meets the (straight) jaw face; the nose then rounds into the jaw with a circle of radius
`corner_jaw_radius` = 0.02095 m, which is tangent to the nose line dc = r / tan((90 deg + 45 deg + angle) / 2)
= 7.6 mm further from the corner (angle = `corner_pocket_angle` = 5.3 deg). OUR jaw point is that tangent point,
so the corner mouth in our definition is 0.118 + sqrt(2) dc = 0.1287 m; the side mouth likewise
0.137 + 2 ds = 0.1510 m (ds = 0.00795 / tan((90 deg + 7.14 deg) / 2) = 7.0 mm). With these widths,
`simulation.make_table(..., pockets=)` is pooltool's standard table on our playing area.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CORNERS = ("C0", "C1", "C2", "C3")
SIDES = ("S-near", "S-far")
POCKET_NAMES = CORNERS + SIDES


@dataclass(frozen=True)
class Pocket:
    """One pocket in the table frame: its two jaw points and the cushion (nose line) each one lies on.
    Cushion names as in tracking.find_events: 'y0' near long, 'yW' far long, 'x0' left short, 'xL' right short."""
    name: str                          # C0, C1, C2, C3, S-near, S-far
    kind: str                          # "corner" or "side"
    jaws: tuple                        # ((x, y), (x, y)) of the two jaw points (m)
    cushions: tuple                    # (cushion of jaws[0], cushion of jaws[1])

    @property
    def centre(self) -> np.ndarray:
        """Middle of the mouth (of the segment jaw - jaw)."""
        return (np.asarray(self.jaws[0], float) + np.asarray(self.jaws[1], float)) / 2

    @property
    def mouth_width(self) -> float:
        return float(np.linalg.norm(np.subtract(self.jaws[1], self.jaws[0])))

    def capture_distance(self, xy) -> np.ndarray:
        """Distance (m) from ball centres xy (..., 2) to the pocket's CAPTURE DISC: the disc that has the mouth
        (jaw to jaw) as its diameter; negative inside. For a corner it passes through both jaws and, since the
        jaws are seen from the virtual corner at a right angle (Thales), through the corner itself: it covers
        the whole opening between the two cushions. For a side pocket it is the half-disc in front of the
        mouth (plus the half behind it, which a ball centre only reaches by falling in)."""
        return np.linalg.norm(np.asarray(xy, float) - self.centre, axis=-1) - self.mouth_width / 2


def make_pockets(L: float, W: float, corner_mouth: float, side_mouth: float) -> list:
    """The 6 pockets (in the order of POCKET_NAMES) of an L x W playing area: symmetric corner pockets of mouth
    width corner_mouth, side pockets of mouth width side_mouth centred at x = L / 2 (module docstring)."""
    a = corner_mouth / np.sqrt(2)                       # jaw distance from the virtual corner, along each cushion
    lo, hi = L / 2 - side_mouth / 2, L / 2 + side_mouth / 2
    return [Pocket("C0", "corner", ((a, 0.0), (0.0, a)), ("y0", "x0")),
            Pocket("C1", "corner", ((L - a, 0.0), (L, a)), ("y0", "xL")),
            Pocket("C2", "corner", ((L - a, W), (L, W - a)), ("yW", "xL")),
            Pocket("C3", "corner", ((a, W), (0.0, W - a)), ("yW", "x0")),
            Pocket("S-near", "side", ((lo, 0.0), (hi, 0.0)), ("y0", "y0")),
            Pocket("S-far", "side", ((lo, W), (hi, W)), ("yW", "yW"))]


def pockets_from_config(cfg: dict) -> list:
    """The 6 pockets from a loaded config (pool.io.load_config(): needs cfg['L'], cfg['W'] and the mouth widths
    of cfg['pockets'])."""
    p = cfg["pockets"]
    return make_pockets(cfg["L"], cfg["W"], float(p["corner_mouth_width"]), float(p["side_mouth_width"]))
