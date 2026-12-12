"""Geometry (src/pool/geometry.py) and the Kalman filter (src/pool/tracking.py) against OpenCV, synthetic data only."""
import cv2
import numpy as np
import pytest

from pool import geometry as g
from pool import tracking as tk

L, W, R = 2.15, 1.02, 0.0254


def synthetic_camera():
    """Our calibrated ultra-wide camera (K, k1) looking down at the table from 1.2 m in front of the near cushion."""
    cam = g.CameraModel(K=np.array([[1572.5, 0, 1911.0], [0, 1573.3, 1050.0], [0, 0, 1]]),
                        dist=np.array([0.014, 0, 0, 0, 0]), image_size=(3840, 2160))
    centre = np.array([L / 2, -0.7, 1.2])                     # camera centre in the table frame
    z = np.array([L / 2, W / 2, 0.0]) - centre                 # optical axis towards the middle of the table
    z /= np.linalg.norm(z)
    x = np.array([1.0, 0.0, 0.0])                              # image u along the table's x
    y = np.cross(z, x)
    Rot = np.vstack([x, y, z])                                 # rows: camera axes in the table frame
    pose = g.TablePose(R=Rot, t=-Rot @ centre, length=L, width=W)
    return cam, pose


@pytest.mark.parametrize("z", [0.0, R])
def test_pixel_table_round_trip_with_distortion(z):
    cam, pose = synthetic_camera()
    xy = np.column_stack([np.random.default_rng(0).uniform(0, L, 50), np.random.default_rng(1).uniform(0, W, 50)])
    uv = g.table_to_pixel(xy, cam, pose, z)
    # the projection agrees with OpenCV's (distortion included)
    ref, _ = cv2.projectPoints(np.column_stack([xy, np.full(len(xy), z)]), cv2.Rodrigues(pose.R)[0], pose.t,
                               cam.K, cam.dist)
    assert np.allclose(uv, ref.reshape(-1, 2), atol=1e-6)
    assert np.allclose(g.pixel_to_table(uv, cam, pose, z), xy, atol=1e-6)


def test_ball_centre_height_matters():
    """A ball centre mapped with the cloth plane (z = 0) instead of z = R lands farther from the camera."""
    cam, pose = synthetic_camera()
    xy = np.array([[L / 2, 0.8]])
    uv = g.table_to_pixel(xy, cam, pose, R)
    assert g.pixel_to_table(uv, cam, pose, 0.0)[0, 1] > xy[0, 1] + 0.005


def test_homography_dlt_matches_opencv():
    rng = np.random.default_rng(2)
    H = np.array([[1.2, 0.1, 30.0], [-0.05, 0.9, 12.0], [1e-4, 2e-4, 1.0]])
    src = rng.uniform(0, 1000, (20, 2))
    exact = g.apply_homography(H, src)
    ours = g.homography_dlt(src, exact)                        # exact correspondences: the same matrix
    ref, _ = cv2.findHomography(src, exact, 0)
    assert np.allclose(ours / ours[2, 2], ref / ref[2, 2], rtol=1e-6, atol=1e-9)
    noisy = exact + rng.normal(0, 0.3, (20, 2))                # 0.3 px noise: OpenCV refines the DLT by
    ours = g.homography_dlt(src, noisy)                        # Levenberg-Marquardt, so compare the mappings
    ref, _ = cv2.findHomography(src, noisy, 0)
    assert np.abs(g.apply_homography(ours, src) - g.apply_homography(ref, src)).max() < 0.1


def test_ransac_line_ignores_outliers():
    rng = np.random.default_rng(3)
    t = rng.uniform(0, 500, 60)
    pts = np.column_stack([t, 0.3 * t + 40 + rng.normal(0, 0.5, 60)])
    pts[:20] = rng.uniform(0, 500, (20, 2))                    # a third of the points are outliers
    line, inliers = g.fit_line_ransac(pts, threshold=2.0)
    a, b, c = line                                             # a u + b v + c = 0
    assert -a / b == pytest.approx(0.3, abs=0.01) and -c / b == pytest.approx(40, abs=1.0)
    assert inliers[20:].mean() > 0.9 and inliers[:20].mean() < 0.3


def test_kalman_step_matches_opencv():
    dt, sigma_z, sigma_a, sigma_v0 = 1 / 60, 0.002, 0.3, 2.0
    ours = tk.KalmanCV((0.5, 0.4), sigma_z, sigma_a, sigma_v0)
    cv = cv2.KalmanFilter(4, 2)
    cv.transitionMatrix = tk.transition(dt)
    cv.measurementMatrix = tk.H_POS.copy()
    cv.processNoiseCov = tk.process_noise(dt, sigma_a)
    cv.measurementNoiseCov = sigma_z ** 2 * np.eye(2)
    cv.statePost = ours.s.reshape(4, 1).copy()
    cv.errorCovPost = ours.P.copy()
    for k in range(1, 30):
        z = np.array([0.5 + 1.2 * k * dt, 0.4 - 0.3 * k * dt]) + np.random.default_rng(k).normal(0, sigma_z, 2)
        ours.predict(dt)
        cv.predict()
        ours.update(z)
        cv.correct(z.reshape(2, 1))
        assert np.allclose(ours.s, cv.statePost.ravel(), atol=1e-12)
        assert np.allclose(ours.P, cv.errorCovPost, atol=1e-12)
