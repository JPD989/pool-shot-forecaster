"""pockets.black_on_table (the black ball anywhere on the table, against the empty table) on synthetic images."""
import cv2
import numpy as np
import pytest

from pool import detection as det
from pool import geometry as g
from pool import pockets as pk

L, W = 2.15, 1.02
R_OBJ = 0.0254
SHAPE = (900, 1600)

# BGR colours whose CIE Lab values are close to those of the match
# (session 2026-11-27_redyellow_tripod; see pockets.BlackParams)
CLOTH = (205, 160, 110)      # L* 64, b* -28
RED = (45, 45, 215)
BLACK = (95, 95, 95)         # L* 40, neutral
SHADOW = (150, 95, 45)       # dark blue: L* 40, b* -35
SLEEVE = (90, 92, 98)        # as dark and neutral as the black ball: only the ring test can refuse it


def camera_and_pose():
    """Overhead camera 1.5 m above the table centre, f = 1000 px, no distortion: a ball has ~17 px radius."""
    cam = g.CameraModel(K=np.array([[1000.0, 0, 800], [0, 1000.0, 450], [0, 0, 1]]), dist=np.zeros(5),
                        image_size=(SHAPE[1], SHAPE[0]))
    pose = g.TablePose(R=np.diag([1.0, -1.0, -1.0]), t=np.array([-L / 2, W / 2, 1.5]), length=L, width=W)
    return cam, pose


def cloth(seed=0):
    rng = np.random.default_rng(seed)
    img = np.empty((*SHAPE, 3), np.uint8)
    img[:] = CLOTH
    return np.clip(img + rng.normal(0, 1.5, img.shape), 0, 255).astype(np.uint8)


def table_px(x, y, cam, pose, z=R_OBJ):
    return g.table_to_pixel(np.array([[x, y]]), cam, pose, z)[0]


def radius_px(uv, cam, pose, R=R_OBJ):
    return float(det.expected_radius([uv], cam, pose, R)[0])


def disc(img, uv, r, colour, glint=False):
    """Draw a ball (anti-aliased disc, sub-pixel centre) with an optional small specular glint (black_on_table
    requires one: core_glint_min)."""
    s = 16
    cv2.circle(img, (int(round(uv[0] * s)), int(round(uv[1] * s))), int(round(r * s)), colour, -1, cv2.LINE_AA, shift=4)
    if glint:
        cv2.circle(img, (int(round((uv[0] - 0.3 * r) * s)), int(round((uv[1] - 0.3 * r) * s))), int(0.15 * r * s),
                   (235, 235, 235), -1, cv2.LINE_AA, shift=4)


def soften(img):
    return cv2.GaussianBlur(img, (0, 0), 0.8)


@pytest.fixture(scope="module")
def scene():
    cam, pose = camera_and_pose()
    return cam, pose, pk.EmptyTable(image=soften(cloth(10)), cam=cam, pose=pose)


def frame_with(draw, seed=12):
    """A frame of the same table (new sensor noise) plus what `draw(img)` paints."""
    img = cloth(seed)
    draw(img)
    return soften(img)


def black(scene, img):
    cam, pose, empty = scene
    return pk.black_on_table(img, empty, None, R_OBJ, frame=7, t=0.1)


def test_dark_neutral_disc_is_found_within_one_pixel(scene):
    cam, pose, _ = scene
    uv = table_px(0.71, 0.33, cam, pose) + [0.4, 0.3]
    r = radius_px(uv, cam, pose)
    dets, diag = black(scene, frame_with(lambda im: disc(im, uv, r, BLACK, glint=True)))
    assert len(dets) == 1, diag
    d = dets[0]
    assert d.cls == "black" and d.frame == 7 and np.hypot(d.u - uv[0], d.v - uv[1]) < 1.0
    assert 0.5 <= d.score <= 1.0 and diag["method"] == "ransac" and diag["accepted"]


def test_partly_hidden_by_a_touching_red_ball(scene):
    cam, pose, _ = scene
    uv = table_px(1.3, 0.55, cam, pose)
    r = radius_px(uv, cam, pose)
    red = uv + 1.9 * r * np.array([0.2, 0.98])                 # nearer the camera, overlapping the black ball

    def draw(im):
        disc(im, uv, r, BLACK, glint=True)
        disc(im, red, r, RED)
    dets, diag = black(scene, frame_with(draw))
    assert len(dets) == 1, diag
    assert np.hypot(dets[0].u - uv[0], dets[0].v - uv[1]) < 1.5


def test_dark_blue_shadow_does_not_move_the_centre(scene):
    cam, pose, _ = scene
    uv = table_px(1.6, 0.4, cam, pose)
    r = radius_px(uv, cam, pose)

    def draw(im):
        c = uv + [0.6 * r, 0.7 * r]
        cv2.ellipse(im, (int(c[0]), int(c[1])), (int(1.3 * r), int(0.8 * r)), 35, 0, 360, SHADOW, -1, cv2.LINE_AA)
        disc(im, uv, r, BLACK, glint=True)
    dets, diag = black(scene, frame_with(draw))
    assert len(dets) == 1, diag
    assert np.hypot(dets[0].u - uv[0], dets[0].v - uv[1]) < 1.0


def test_black_disc_without_a_glint_is_refused(scene):
    """A dark neutral disc with no specular highlight (a hole, a dark patch) is not the black ball."""
    cam, pose, _ = scene
    uv = table_px(0.9, 0.6, cam, pose)
    dets, diag = black(scene, frame_with(lambda im: disc(im, uv, radius_px(uv, cam, pose), BLACK)))
    assert dets == [] and diag["reason"] == "no glint"


def test_large_dark_blob_alone_is_not_a_ball(scene):
    cam, pose, _ = scene
    uv = table_px(1.0, 0.5, cam, pose)

    def draw(im):
        cv2.rectangle(im, (int(uv[0]) - 110, int(uv[1]) - 60), (int(uv[0]) + 110, int(uv[1]) + 60), SLEEVE, -1)
    dets, diag = black(scene, frame_with(draw))
    assert dets == [], diag


def test_empty_table_gives_nothing(scene):
    dets, diag = black(scene, soften(cloth(11)))
    assert dets == [] and not diag["accepted"] and diag["disc"] < 0.1


def test_fast_warp_matches_the_exact_warp(scene):
    """warped_fast (one warpPerspective, distortion dropped) against EmptyTable.warped on a moved camera, and the
    pixel-centre convention of warp_matrix at half resolution."""
    cam, pose, empty = scene
    rng = np.random.default_rng(0)
    texture = cv2.GaussianBlur(rng.integers(0, 255, (*SHAPE, 3)).astype(np.uint8), (0, 0), 3)
    cam_d = g.CameraModel(K=cam.K, dist=np.array([0.014, 0, 0, 0, 0]), image_size=cam.image_size)
    e = pk.EmptyTable(image=texture, cam=cam_d, pose=pose)
    G = np.array([[1.0, 0.002, 6.0], [-0.001, 1.0, -4.0], [1e-6, 0, 1.0]])
    box = (500, 300, 700, 420)
    a = e.warped(G, box).astype(float)
    b = pk.warped_fast(e, G, box, 1.0).astype(float)
    assert np.abs(a - b).mean() < 0.5
    M = pk.warp_matrix(G, box, 0.5)                  # half resolution: output pixel (0, 0) is raw (x0 + 0.5, y0 + 0.5)
    p = M @ [0, 0, 1]
    raw = np.linalg.inv(G) @ [box[0] + 0.5, box[1] + 0.5, 1]
    assert np.allclose(p[:2] / p[2], (raw[:2] / raw[2] + 0.5) * 0.5 - 0.5)


def test_blurred_disc_without_outline_needs_allow_peak(scene):
    """A disc with no sharp outline (strong blur) gives only a matched-filter peak: refused by default
    (allow_peak=False), accepted near the right place when allowed."""
    cam, pose, empty = scene
    uv = table_px(1.1, 0.45, cam, pose)
    r = radius_px(uv, cam, pose)
    img = cloth(12)
    disc(img, uv, r, (60, 60, 60))
    img = cv2.GaussianBlur(img, (0, 0), 5)
    cv2.circle(img, (int(uv[0] - 0.3 * r), int(uv[1] - 0.3 * r)), 3, (150, 150, 150), -1)    # a (dim) glint survives
    dets, diag = pk.black_on_table(img, empty, None, R_OBJ)
    assert dets == [] and diag["reason"] == "no outline circle" and diag["method"] == "peak"
    dets, diag = pk.black_on_table(img, empty, None, R_OBJ, params=pk.BlackParams(allow_peak=True))
    assert len(dets) == 1 and np.hypot(dets[0].u - uv[0], dets[0].v - uv[1]) < 3 and dets[0].score <= 0.7


def test_max_detections_returns_distinct_candidates_best_first(scene):
    cam, pose, empty = scene
    a, b = table_px(0.6, 0.3, cam, pose), table_px(1.6, 0.7, cam, pose)

    def draw(im):
        disc(im, a, radius_px(a, cam, pose), BLACK, glint=True)
        disc(im, b, radius_px(b, cam, pose), BLACK, glint=True)
    img = frame_with(draw)
    one, _ = pk.black_on_table(img, empty, None, R_OBJ)
    many, diag = pk.black_on_table(img, empty, None, R_OBJ, params=pk.BlackParams(max_detections=3))
    assert len(one) == 1 and len(many) == 2
    assert (one[0].u, one[0].v) == (many[0].u, many[0].v)
    assert many[0].score >= many[1].score
    found = sorted(min(np.hypot(d.u - c[0], d.v - c[1]) for c in (a, b)) for d in many)
    assert found[-1] < 1.0
    assert np.hypot(many[0].u - many[1].u, many[0].v - many[1].v) > 2 * many[0].r_px


@pytest.mark.parametrize("shadow", [(85, 75, 65), (110, 85, 60), (70, 66, 62)])
def test_ball_with_an_attached_dark_shadow_is_not_mis_centred(scene, shadow):
    """A dark shadow joined to the ball (the room's shadow makes it nearly neutral, so part of it is black-like):
    the circle must stay on the ball (within 1.5 px) or be refused, never land between the ball and the shadow."""
    cam, pose, _ = scene
    uv = table_px(1.25, 0.45, cam, pose)
    r = radius_px(uv, cam, pose)

    def draw(im):
        c = uv + [0.7 * r, 0.8 * r]
        cv2.ellipse(im, (int(c[0]), int(c[1])), (int(1.4 * r), int(0.9 * r)), 35, 0, 360, shadow, -1, cv2.LINE_AA)
        disc(im, uv, r, BLACK, glint=True)
    dets, diag = black(scene, frame_with(draw))
    for d in dets:
        assert np.hypot(d.u - uv[0], d.v - uv[1]) < 1.5, diag
