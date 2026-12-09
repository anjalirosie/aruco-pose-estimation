"""Pinhole camera model with lens distortion (OpenCV conventions).

A world point X maps to a pixel by:
  1. extrinsics:  X_cam = R X + t                 (world -> camera frame)
  2. projection:  (x, y) = (X_cam / Z_cam, Y_cam / Z_cam)
  3. distortion:  radial (k1, k2, k3) and tangential (p1, p2) terms bend (x, y)
  4. intrinsics:  u = fx * x + cx,  v = fy * y + cy

Camera frame: x right, y down, z forward (out of the lens).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Camera:
    width: int = 960
    height: int = 720
    fx: float = 800.0
    fy: float = 800.0
    cx: float = 480.0
    cy: float = 360.0
    # k1, k2, p1, p2, k3: a mild barrel distortion like a typical webcam
    dist: np.ndarray = field(default_factory=lambda: np.array([-0.18, 0.06, 0.0008, -0.0005, 0.0]))

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])

    def project(self, pts_world, R, t, distorted=True):
        rvec, _ = cv2.Rodrigues(R)
        d = self.dist if distorted else np.zeros(5)
        px, _ = cv2.projectPoints(np.asarray(pts_world, float).reshape(-1, 1, 3), rvec,
                                  np.asarray(t, float), self.K, d)
        return px.reshape(-1, 2)


def look_at(cam_pos, target, up=(0.0, 0.0, 1.0)):
    """World->camera rotation R and translation t for a camera at cam_pos looking at target."""
    cam_pos, target, up = (np.asarray(v, float) for v in (cam_pos, target, up))
    z = target - cam_pos
    z /= np.linalg.norm(z)                    # camera forward
    x = np.cross(z, up)
    x /= np.linalg.norm(x)                    # camera right
    y = np.cross(z, x)                        # camera down
    R = np.vstack([x, y, z])                  # rows = camera axes expressed in world
    t = -R @ cam_pos
    return R, t
