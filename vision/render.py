"""A tiny synthetic renderer: flat textured squares (markers, chessboards) seen by a
distorted pinhole camera. Because we choose the camera pose, every image comes with
exact ground truth, which is what lets us *measure* accuracy instead of eyeballing it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .camera import Camera, look_at

ARUCO_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


def marker_texture(marker_id, px=200, border_bits=1):
    """Marker image with a white quiet zone around it (detectors need the contrast)."""
    inner = cv2.aruco.generateImageMarker(ARUCO_DICT, marker_id, px)
    pad = px // 6 * border_bits
    return cv2.copyMakeBorder(inner, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255), pad / (px + 2 * pad)


def chessboard_texture(cols=10, rows=7, sq=60):
    img = np.zeros((rows * sq, cols * sq), np.uint8)
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                img[r * sq:(r + 1) * sq, c * sq:(c + 1) * sq] = 255
    return cv2.copyMakeBorder(img, sq, sq, sq, sq, cv2.BORDER_CONSTANT, value=255)


@dataclass
class Plane:
    """A textured rectangle in the world, given by its 4 corners (TL, TR, BR, BL)."""
    texture: np.ndarray
    corners: np.ndarray


def wall_marker(marker_id, center, size, normal_axis="y"):
    """Marker on a vertical wall facing -y (toward a camera in front of it).
    Returns (Plane including quiet zone, the 4 true corners of the black marker square)."""
    tex, margin_frac = marker_texture(marker_id)
    cx, cy, cz = center
    full = size / (1 - 2 * margin_frac)       # physical size including the white border
    def corners(s):
        h = s / 2
        return np.array([[cx - h, cy, cz + h], [cx + h, cy, cz + h],
                         [cx + h, cy, cz - h], [cx - h, cy, cz - h]])
    return Plane(tex, corners(full)), corners(size)


@dataclass
class Scene:
    camera: Camera = field(default_factory=Camera)
    planes: list = field(default_factory=list)
    background: int = 140
    noise_std: float = 3.0
    blur: float = 0.8
    seed: int = 0

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)
        self._build_distortion_map()

    def _build_distortion_map(self):
        """For each pixel of the *distorted* output image, find where it comes from in an
        ideal (undistorted) render. cv2.undistortPoints does exactly that inversion."""
        c = self.camera
        u, v = np.meshgrid(np.arange(c.width, dtype=np.float32), np.arange(c.height, dtype=np.float32))
        pts = np.stack([u.ravel(), v.ravel()], axis=1).reshape(-1, 1, 2)
        und = cv2.undistortPoints(pts, c.K, c.dist, P=c.K).reshape(c.height, c.width, 2)
        self.map_x, self.map_y = und[..., 0].astype(np.float32), und[..., 1].astype(np.float32)

    def render(self, R, t):
        c = self.camera
        canvas = np.full((c.height, c.width), self.background, np.float32)
        # Painter's algorithm: draw far planes first.
        depth = [np.mean((R @ p.corners.T + t[:, None])[2]) for p in self.planes]
        for i in np.argsort(depth)[::-1]:
            p = self.planes[i]
            cam_pts = R @ p.corners.T + t[:, None]
            if np.any(cam_pts[2] <= 0.05):
                continue                                  # behind the camera
            dst = c.project(p.corners, R, t, distorted=False).astype(np.float32)
            h, w = p.texture.shape
            src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
            H = cv2.getPerspectiveTransform(src, dst)
            warped = cv2.warpPerspective(p.texture.astype(np.float32), H, (c.width, c.height),
                                         flags=cv2.INTER_LINEAR, borderValue=-1)
            mask = cv2.warpPerspective(np.ones((h, w), np.float32), H, (c.width, c.height))
            canvas = np.where(mask > 0.5, warped, canvas)
        img = cv2.remap(canvas, self.map_x, self.map_y, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=self.background)
        if self.blur > 0:
            img = cv2.GaussianBlur(img, (0, 0), self.blur)
        img = img + self.rng.normal(0, self.noise_std, img.shape)
        return np.clip(img, 0, 255).astype(np.uint8)


def render_chessboard_views(camera: Camera, n_views=15, cols=10, rows=7, square=0.03, seed=0):
    """Images of a chessboard from varied viewpoints, for calibration.
    Returns (images, object_points of the inner corners on the board plane z=0)."""
    rng = np.random.default_rng(seed)
    tex = chessboard_texture(cols, rows)
    W, H = (cols + 2) * square, (rows + 2) * square      # board incl. white border
    board = Plane(tex, np.array([[0, H, 0], [W, H, 0], [W, 0, 0], [0, 0, 0]], float))
    scene = Scene(camera, [board], background=90, seed=seed)
    center = np.array([W / 2, H / 2, 0])
    images = []
    for _ in range(n_views):
        # Random viewpoint in front of the board, tilted up to ~35 degrees.
        dist = rng.uniform(0.35, 0.6)
        az, el = rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6)
        pos = center + dist * np.array([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)])
        target = center + rng.uniform(-0.04, 0.04, 3) * [1, 1, 0]
        R, t = look_at(pos, target, up=(0, 1, 0))
        images.append(scene.render(R, t))
    # Inner corners: (cols-1) x (rows-1) grid, ordered row by row from the top-left.
    objp = np.array([[(1 + c) * square, H - (1 + r) * square, 0]
                     for r in range(1, rows) for c in range(1, cols)], np.float32)
    return images, objp, (cols - 1, rows - 1)
