"""Detect ArUco markers and estimate poses.

Two uses:
  * marker_poses(): pose of each marker relative to the camera (e.g. "where is the
    docking station?") using only that marker's 4 corners.
  * localize():     pose of the CAMERA in the world, using every visible marker whose
    world position is known (a "marker map"). This is how many warehouse robots and
    drones localize indoors.
"""
from __future__ import annotations

import cv2
import numpy as np

from .render import ARUCO_DICT


class MarkerLocalizer:
    def __init__(self, K, dist, marker_size, marker_map=None):
        """marker_map: {id: (4, 3) world corners in the order TL, TR, BR, BL}."""
        self.K, self.dist = np.asarray(K, float), np.asarray(dist, float)
        self.marker_size = marker_size
        self.marker_map = marker_map or {}
        params = cv2.aruco.DetectorParameters()
        # Refine corners to sub-pixel accuracy: the single biggest accuracy lever.
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(ARUCO_DICT, params)
        h = marker_size / 2
        # Corner coordinates in the marker's own frame (z = 0 plane), same order OpenCV
        # returns them: top-left, top-right, bottom-right, bottom-left.
        self.marker_obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float32)

    def detect(self, gray):
        corners, ids, _ = self.detector.detectMarkers(gray)
        if ids is None:
            return {}
        return {int(i): c.reshape(4, 2) for i, c in zip(ids.ravel(), corners)}

    def marker_poses(self, detections):
        """{id: (R, t)} marker-in-camera poses. IPPE_SQUARE is a PnP solver specialised
        for the 4 corners of a square; it's exact and fast."""
        out = {}
        for mid, c in detections.items():
            ok, rvec, tvec = cv2.solvePnP(self.marker_obj, c.astype(np.float32), self.K, self.dist,
                                          flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if ok:
                out[mid] = (cv2.Rodrigues(rvec)[0], tvec.ravel())
        return out

    def localize(self, detections):
        """Camera pose from all mapped markers at once. Returns (R, t, info) with
        world->camera R, t (camera position = -R^T t), or None if no mapped marker is seen."""
        ids = [m for m in detections if m in self.marker_map]
        if not ids:
            return None
        obj = np.vstack([self.marker_map[m] for m in ids]).astype(np.float32)
        img = np.vstack([detections[m] for m in ids]).astype(np.float32)
        # SQPnP: globally optimal PnP for any number (>= 3) of points.
        ok, rvec, tvec = cv2.solvePnP(obj, img, self.K, self.dist, flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            return None
        # Polish with Levenberg-Marquardt (minimises reprojection error).
        rvec, tvec = cv2.solvePnPRefineLM(obj, img, self.K, self.dist, rvec, tvec)
        proj, _ = cv2.projectPoints(obj, rvec, tvec, self.K, self.dist)
        reproj = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, axis=1))))
        return cv2.Rodrigues(rvec)[0], tvec.ravel(), {"ids": ids, "reproj_px": reproj}


def rotation_angle_deg(R1, R2):
    """Angle of the rotation between two rotation matrices."""
    c = (np.trace(R1 @ R2.T) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))
