"""Pocket geometry (src/pool/table.py): pooltool's standard pocket placed on our playing area."""
import numpy as np
import pytest

from pool import table as tb
from pool.io import load_config

L, W = 2.15, 1.02


def test_config_mouths_are_pooltool_standard_pocket():
    """The widths of config/table.yaml = distance between the tangent points of pooltool's jaw circles."""
    from pooltool.objects.table.specs import PocketTableSpecs
    s = PocketTableSpecs()
    dc = s.corner_jaw_radius / np.tan((np.pi / 2 + np.radians(s.corner_pocket_angle + 45)) / 2)
    ds = s.side_jaw_radius / np.tan((np.pi / 2 + np.radians(s.side_pocket_angle)) / 2)
    p = load_config()["pockets"]
    assert p["corner_mouth_width"] == pytest.approx(s.corner_pocket_width + np.sqrt(2) * dc, abs=1e-12)
    assert p["side_mouth_width"] == pytest.approx(s.side_pocket_width + 2 * ds, abs=1e-12)


def test_pockets_are_symmetric_and_centred():
    pk = {p.name: p for p in tb.make_pockets(L, W, 0.1287, 0.1510)}
    assert list(pk) == list(tb.POCKET_NAMES)
    for c in tb.CORNERS:
        assert pk[c].mouth_width == pytest.approx(0.1287, abs=1e-12)
    for s in tb.SIDES:
        assert pk[s].mouth_width == pytest.approx(0.1510, abs=1e-12)
        assert pk[s].centre[0] == pytest.approx(L / 2, abs=1e-12)
    a = 0.1287 / np.sqrt(2)
    assert np.allclose(pk["C0"].jaws, [(a, 0), (0, a)])
    assert np.allclose(pk["C2"].jaws, [(L - a, W), (L, W - a)])
    for p in pk.values():                               # every jaw point lies on the nose line it names
        for (x, y), c in zip(p.jaws, p.cushions):
            assert {"x0": x, "xL": x - L, "y0": y, "yW": y - W}[c] == pytest.approx(0.0, abs=1e-12)


def test_config_pockets():
    cfg = load_config()
    expected = tb.make_pockets(cfg["L"], cfg["W"], cfg["pockets"]["corner_mouth_width"],
                               cfg["pockets"]["side_mouth_width"])
    assert cfg["pocket_geometry"] == expected


def test_capture_disc_has_the_mouth_as_diameter():
    pk = {p.name: p for p in tb.make_pockets(L, W, 0.1287, 0.1510)}
    c0 = pk["C0"]
    for jaw in c0.jaws:
        assert c0.capture_distance(jaw) == pytest.approx(0.0, abs=1e-12)
    assert c0.capture_distance((0.0, 0.0)) == pytest.approx(0.0, abs=1e-12)   # Thales: the corner is on the circle
    assert c0.capture_distance(c0.centre) < 0
    assert pk["S-near"].capture_distance((L / 2, 0.5)) > 0.3
