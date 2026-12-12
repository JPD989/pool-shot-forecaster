"""Camera-motion compensation.

The phone is never perfectly still (handheld, it drifted by up to ~130 px during a shot), and the
cushion fit fails on too many single frames to redo the pose on each one. But points on ONE plane
seen from two camera positions are related EXACTLY by a homography G, whatever the motion:
    p_frame ~ G p_ref        (undistorted pixels).
G is estimated per frame from ORB features on the table (cushions, rails, diamonds, pockets: all
close to one plane) matched to the pose frame, with RANSAC (moving balls and hands are outliers).
The table -> frame mapping at height z is then G H_z, followed by the lens distortion.
"""
from __future__ import annotations

import cv2
import numpy as np

from pool import geometry as g

FEAT_SCALE = 0.5          # ORB on a half-resolution (1920 x 1080) frame: fast, still ~2 px accurate at 4K
MIN_INLIERS = 40


class Registrar:
    """Homography G (pose-frame undistorted px -> current-frame undistorted px) from table features."""

    def __init__(self, ref_img, mask, cam):
        self.cam = cam
        self.orb = cv2.ORB_create(nfeatures=4000, fastThreshold=10)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.mask = cv2.resize(mask.astype(np.uint8) * 255, None, fx=FEAT_SCALE, fy=FEAT_SCALE,
                               interpolation=cv2.INTER_NEAREST)
        self.kp_ref, self.des_ref = self._features(ref_img)
        self.last = None              # (src, dst, inlier mask) of the last call, for figures

    def _features(self, img):
        gray = cv2.cvtColor(cv2.resize(img, None, fx=FEAT_SCALE, fy=FEAT_SCALE, interpolation=cv2.INTER_AREA),
                            cv2.COLOR_BGR2GRAY)
        kp, des = self.orb.detectAndCompute(gray, self.mask)
        pts = np.array([k.pt for k in kp], float) / FEAT_SCALE if kp else np.zeros((0, 2))
        return (g.undistort_px(pts, self.cam) if len(pts) else pts), des

    def __call__(self, img):
        """Returns (G, n_inliers), or (None, n) if the registration is not trustworthy."""
        pts, des = self._features(img)
        if des is None or len(pts) < MIN_INLIERS:
            return None, 0
        pairs = self.matcher.knnMatch(self.des_ref, des, k=2)
        good = [m for m, *rest in pairs if rest and m.distance < 0.8 * rest[0].distance]  # Lowe ratio test
        if len(good) < MIN_INLIERS:
            return None, len(good)
        src = self.kp_ref[[m.queryIdx for m in good]]
        dst = pts[[m.trainIdx for m in good]]
        G, inl = cv2.findHomography(src, dst, cv2.RANSAC, ransacReprojThreshold=4.0)
        n_inl = int(inl.sum()) if inl is not None else 0
        self.last = (src, dst, inl.ravel().astype(bool) if inl is not None else np.zeros(len(src), bool))
        return (G if n_inl >= MIN_INLIERS else None), n_inl


def pixel_to_table_moved(uv: np.ndarray, cam, pose, z: float, G: np.ndarray | None) -> np.ndarray:
    """pixel_to_table for a frame taken after the camera moved a little (tripod settling, someone bumping it).
    G (from Registrar) maps pose-frame undistorted pixels to this frame's undistorted pixels, so
        table (z) -> pose frame:  H_z,   pose frame -> this frame:  G,   i.e.  this frame ~ G H_z (x, y, 1).
    Invert: undistort, apply (G H_z)^-1. G = None means no correction (G = identity)."""
    Hz = g.homography_at_height(cam, pose, z)
    M = Hz if G is None else G @ Hz
    return g.apply_homography(np.linalg.inv(M), g.undistort_px(np.atleast_2d(uv), cam))

