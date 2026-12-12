"""Drawing the forecast on a frame (pool.overlay). Synthetic camera and pose only, no video."""
import cv2
import numpy as np
import pandas as pd
import pytest

from pool import geometry as g
from pool import overlay as ov
from pool import simulation as sim
from pool.table import Pocket

L, W, R_OBJ, R_CUE = 2.15, 1.02, 0.0254, 0.0238
H_CAM = 2.0                                       # camera 2 m above the cloth, over the table centre


def overhead():
    """A pinhole camera looking straight down at the table centre, no distortion, 1920 x 1080.
    Camera axes: x_c = x_table, y_c = -y_table, z_c = down, so R = diag(1, -1, -1); the table centre
    (L/2, W/2, 0) is 2 m in front of the camera: t = -R C with C = (L/2, W/2, H_CAM)."""
    f = 800.0
    cam = g.CameraModel(K=np.array([[f, 0, 960.0], [0, f, 540.0], [0, 0, 1]]), dist=np.zeros(5),
                        image_size=(1920, 1080))
    Rm = np.diag([1.0, -1.0, -1.0])
    C = np.array([L / 2, W / 2, H_CAM])
    return cam, g.TablePose(R=Rm, t=-Rm @ C, length=L, width=W), f


def expected_px(xy, z, f):
    """Pinhole projection by hand: depth H - z, u = cx + f (x - L/2) / depth, v = cy - f (y - W/2) / depth."""
    xy = np.atleast_2d(xy)
    d = H_CAM - z
    return np.column_stack([960 + f * (xy[:, 0] - L / 2) / d, 540 - f * (xy[:, 1] - W / 2) / d])


def forecast(paths, cls, pocketed=None):
    """A forecast made after 32 frames whose balls follow the given paths over 2 s."""
    tau = np.linspace(0.0, 2.0, 21)
    return ov.ForecastPaths(method="state", n_frames=32, tau0=0.0, tau=tau,
                            paths={b: np.asarray(p, float) for b, p in paths.items()},
                            final={b: np.asarray(p, float)[-1] for b, p in paths.items()},
                            pocketed=pocketed or {}, cls=cls)


def line(a, b, n=21):
    s = np.linspace(0, 1, n)[:, None]
    return (1 - s) * np.asarray(a, float) + s * np.asarray(b, float)


def test_projection_at_the_ball_height_lands_on_the_expected_pixels():
    cam, pose, f = overhead()
    seg = line((0.5, 0.3), (1.5, 0.7))
    for z in (0.0, R_OBJ, R_CUE):
        assert np.allclose(ov.project(seg, cam, pose, z), expected_px(seg, z, f), atol=1e-6)
    # a G that shifts the image by (5, -3) px moves the drawing by the same amount
    G = np.array([[1, 0, 5.0], [0, 1, -3.0], [0, 0, 1]])
    assert np.allclose(ov.project(seg, cam, pose, R_OBJ, G), expected_px(seg, R_OBJ, f) + [5, -3], atol=1e-6)
    # the apparent ball radius is f R / sqrt(d^2 - R^2), d = H - R straight below the camera
    assert ov.ball_radius_at((L / 2, W / 2), cam, pose, R_OBJ) == pytest.approx(
        f * R_OBJ / np.sqrt((H_CAM - R_OBJ) ** 2 - R_OBJ ** 2))


def test_path_is_drawn_on_the_projected_pixels_and_input_is_untouched():
    cam, pose, f = overhead()
    img = np.full((1080, 1920, 3), (120, 60, 0), np.uint8)      # blue cloth
    before = img.copy()
    fc = forecast({"1": line((0.5, 0.3), (1.5, 0.7)), "0": line((1.8, 0.8), (1.8, 0.8))},
                  {"1": "red", "0": "cue"})
    out = ov.draw_forecast(img, fc, cam, pose, R_OBJ, R_CUE, tau_now=0.0)
    assert np.array_equal(img, before)                         # pure: the input frame is not modified
    red = (out[..., 2] > 200) & (out[..., 1] < 100) & (out[..., 0] < 100)
    # the middle of the segment is drawn in red, around the pixel predicted by hand (within one dash period)
    u, v = np.round(expected_px((1.0, 0.5), R_OBJ, f)[0]).astype(int)
    half = int(ov.DASH + ov.GAP)
    assert red[v - half:v + half, u - half:u + half].any()
    # and the red pixels are all close to the projected segment (path + rest ring of 1.3 ball radii + 3 px)
    vs, us = np.nonzero(red)
    p0, p1 = expected_px([(0.5, 0.3), (1.5, 0.7)], R_OBJ, f)
    d = p1 - p0
    s = np.clip(((np.column_stack([us, vs]) - p0) @ d) / (d @ d), 0, 1)
    dist = np.linalg.norm(np.column_stack([us, vs]) - (p0 + s[:, None] * d), axis=1)
    assert dist.max() < 1.3 * f * R_OBJ / (H_CAM - R_OBJ) + 3 + 5


def test_nothing_is_drawn_for_balls_that_do_not_move():
    cam, pose, _ = overhead()
    img = np.zeros((1080, 1920, 3), np.uint8)
    fc = forecast({"0": line((1.0, 0.5), (1.0 + 0.005, 0.5)), "2": line((0.4, 0.4), (0.4, 0.4))},
                  {"0": "cue", "2": "yellow"})
    assert fc.moving() == []
    assert np.array_equal(ov.draw_forecast(img, fc, cam, pose, R_OBJ, R_CUE), img)


def test_a_pocketed_ball_gets_the_pocket_marker_not_a_rest_ring():
    cam, pose, f = overhead()
    pocket = Pocket(name="C2", kind="corner", jaws=((L - 0.08, W), (L, W - 0.08)), cushions=("yW", "xL"))
    img = np.zeros((1080, 1920, 3), np.uint8)
    path = line((1.5, 0.6), (L - 0.03, W - 0.03))
    fc = forecast({"6": path}, {"6": "yellow"}, pocketed={"6": "C2"})
    out = ov.draw_forecast(img, fc, cam, pose, R_OBJ, R_CUE, tau_now=0.0, pockets=[pocket])
    yellow = (out[..., 1] > 180) & (out[..., 2] > 180) & (out[..., 0] < 80)
    # the marker's cross passes through the pocket centre (projected on the cloth, z = 0)
    u, v = np.round(expected_px(pocket.centre, 0.0, f)[0]).astype(int)
    assert yellow[v - 2:v + 3, u - 2:u + 3].any()
    # without the pocket, the same path ends with a hollow rest ring around its last point instead
    out2 = ov.draw_forecast(img, forecast({"6": path}, {"6": "yellow"}), cam, pose, R_OBJ, R_CUE, tau_now=0.0)
    c2 = expected_px(path[-1], R_OBJ, f)[0]
    rr = 1.3 * f * R_OBJ / (H_CAM - R_OBJ) + 3
    ring = (out2[..., 1] > 180) & (out2[..., 2] > 180) & (out2[..., 0] < 80)
    vs, us = np.nonzero(ring)
    d = np.hypot(us - c2[0], vs - c2[1])
    beyond = (d < 2 * rr) & (us > c2[0] + rr / 2)          # the side of the ring the path does not come from
    assert beyond.sum() > 10 and np.abs(d[beyond] - rr).max() < 5                # pixels on the ring
    assert not ring[int(round(c2[1])), int(round(c2[0] + rr / 2))]              # hollow (the path ends at the centre)
    assert not np.array_equal(out, out2)


def test_the_path_starts_at_the_current_time():
    cam, pose, f = overhead()
    img = np.zeros((1080, 1920, 3), np.uint8)
    fc = forecast({"1": line((0.3, 0.5), (1.9, 0.5))}, {"1": "red"})     # 1.6 m in 2 s along y = 0.5
    out = ov.draw_forecast(img, fc, cam, pose, R_OBJ, R_CUE, tau_now=1.0)
    red = (out[..., 2] > 200) & (out[..., 1] < 100)
    behind = np.round(expected_px((0.6, 0.5), R_OBJ, f)[0]).astype(int)   # where the ball was at tau = 0.375
    ahead = np.round(expected_px((1.5, 0.5), R_OBJ, f)[0]).astype(int)    # still to come
    assert not red[behind[1] - 3:behind[1] + 4, behind[0] - 3:behind[0] + 4].any()
    assert red[ahead[1] - 1:ahead[1] + 2, ahead[0] - 1:ahead[0] + 2].any()


def test_tracks_truth_caption_legend_are_pure_and_json_round_trip():
    cam, pose, _ = overhead()
    img = np.zeros((1080, 1920, 3), np.uint8)
    tracks = pd.DataFrame({"track": [1] * 5, "frame": range(5), "x": np.linspace(0.5, 1.0, 5), "y": 0.5,
                           "cls": "red"})
    out = ov.draw_tracks(img, tracks, 4, cam, pose, R_OBJ, R_CUE)
    assert out.any() and not img.any()
    fc = forecast({"1": line((0.5, 0.5), (1.0, 0.5))}, {"1": "red"})
    fc.errors = {"1": 0.12}
    fc.shot = sim.Shot(speed=2.0, angle=10.0, roll=0.5)
    out = ov.draw_truth(img, fc, {"1": (1.1, 0.5)}, cam, pose, R_OBJ, R_CUE)
    assert out.any() and not img.any()
    assert ov.draw_caption(img, ["N = 32"]).any() and not img.any()
    assert ov.draw_legend(img, truth=True).any() and not img.any()
    assert fc.tau_made == pytest.approx(32 / 60)
    back = ov.ForecastPaths.from_json(fc.to_json())
    assert back.moving() == fc.moving() and np.allclose(back.paths["1"], fc.paths["1"])
    assert back.errors == pytest.approx(fc.errors) and back.shot == fc.shot and back.cls == fc.cls


def test_forecast_is_dashed_and_reality_is_solid():
    """The style that tells them apart: along the same straight segment, the forecast path has gaps, the real
    path (tracks) does not."""
    cam, pose, f = overhead()
    img = np.zeros((1080, 1920, 3), np.uint8)
    a, b = (0.3, 0.5), (1.5, 0.5)
    fc = forecast({"1": line(a, b)}, {"1": "red"})
    dashed = ov.draw_forecast(img, fc, cam, pose, R_OBJ, R_CUE, tau_now=0.0)
    tracks = pd.DataFrame({"track": 1, "frame": range(21), "x": line(a, b)[:, 0], "y": 0.5, "cls": "red"})
    solid = ov.draw_tracks(img, tracks, 20, cam, pose, R_OBJ, R_CUE, opacity=1.0)
    (u0, v), (u1, _) = np.round(expected_px([a, b], R_OBJ, f)).astype(int)
    cols = slice(u0 + 30, u1 - 30)                      # away from the rest ring
    on = lambda im: ((im[v - 1:v + 2, cols, 2] > 200) & (im[v - 1:v + 2, cols, 1] < 100)).any(axis=0)
    assert on(solid).mean() > 0.99
    assert 0.4 < on(dashed).mean() < 0.85


def test_an_absent_ball_is_not_drawn_and_survives_json():
    cam, pose, _ = overhead()
    img = np.zeros((1080, 1920, 3), np.uint8)
    fc = forecast({"4": line((2.07, 0.97), (2.05, 0.43))}, {"4": "yellow"})
    assert fc.moving() == ["4"]
    fc.absent = ["4"]
    assert fc.moving() == []
    assert np.array_equal(ov.draw_forecast(img, fc, cam, pose, R_OBJ, R_CUE), img)
    assert ov.ForecastPaths.from_json(fc.to_json()).absent == ["4"]


def test_forecast_paths_of_a_tracked_shot():
    """overlay.forecast_paths on the synthetic shot of test_potted_state: after 1 s, method B simulates from the
    tracked state; the yellow already in C2 is not simulated, the lost black is in the state but absent from the
    drawing, and the re-simulated rest positions equal the forecast's own."""
    from test_potted_state import FPS, H, R, shot
    rec = shot()
    table = sim.make_table(L, W, H)
    fc = ov.forecast_paths(rec, int(1.0 * FPS), "state", sim.Physics(), table, R, FPS)
    assert fc.tau0 == pytest.approx(1.0) and fc.tau[0] == pytest.approx(1.0)
    assert "2" not in fc.paths and "4" in fc.paths
    assert fc.absent == ["4"] and "4" not in fc.moving()
    assert fc.cls == {"1": "cue", "3": "red", "4": "black"}
    assert fc.resim_check_m < 1e-6


def test_topview_camera_is_the_plan_of_the_table():
    """The virtual camera straight above: table (x, y) -> ((x + margin) ppm - 0.5, (W + margin - y) ppm - 0.5)
    at any ball height (to 0.1 px), a ball of radius R is ppm R pixels, and the background warp of a synthetic
    'raw' frame seen by that same camera gives that frame back."""
    ppm, margin = 500.0, 0.1
    cam, pose, (w, h) = ov.topview_camera(L, W, ppm, margin)
    assert (w, h) == (round((L + 2 * margin) * ppm), round((W + 2 * margin) * ppm))
    xy = np.array([[0.0, 0.0], [L, W], [0.7, 0.2]])
    want = np.column_stack([(xy[:, 0] + margin) * ppm - 0.5, (W + margin - xy[:, 1]) * ppm - 0.5])
    for z in (0.0, R_OBJ):
        assert np.allclose(ov.project(xy, cam, pose, z), want, atol=0.1)
    assert ov.ball_radius_at((0.7, 0.2), cam, pose, R_OBJ) == pytest.approx(ppm * R_OBJ, rel=1e-3)
    rng = np.random.default_rng(0)
    frame = cv2.GaussianBlur(rng.integers(0, 255, (h, w, 3)).astype(np.uint8), (0, 0), 3)
    back = ov.topview_background(frame, cam, pose, ppm, margin)
    assert np.abs(back[5:-5, 5:-5].astype(int) - frame[5:-5, 5:-5].astype(int)).max() <= 2


def test_side_by_side_keeps_the_left_height():
    left = np.zeros((108, 192, 3), np.uint8)
    right = np.full((60, 240, 3), 255, np.uint8)
    out = ov.side_by_side(left, right, gap=8)
    assert out.shape == (108, 192 * 2 + 8, 3)
    assert out[:, :200].max() == 0 and out[54, 200 + 96].min() == 255     # the right picture, centred
