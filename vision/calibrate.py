"""Intrinsic camera calibration with Zhang's method (cv2.calibrateCamera)."""
from __future__ import annotations

import cv2
import numpy as np


def calibrate_from_images(images, objp, pattern_size):
    obj_pts, img_pts = [], []
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4)
    for img in images:
        found, corners = cv2.findChessboardCorners(img, pattern_size)
        if not found:
            continue
        # Sub-pixel refinement: corners are found to ~1 px, refined to ~0.1 px.
        corners = cv2.cornerSubPix(img, corners, (7, 7), (-1, -1), criteria)
        obj_pts.append(objp)
        img_pts.append(corners)
    h, w = images[0].shape
    # Fix k3: with mild distortion it is poorly observable and just trades off
    # against k2 (overfitting). Fewer parameters = more stable estimates.
    rms, K, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, (w, h), None, None,
                                             flags=cv2.CALIB_FIX_K3)
    return {"K": K, "dist": dist.ravel(), "rms_px": rms, "n_used": len(obj_pts)}
