"""Ready-made scenes used by the demo, the experiments and the tests."""
from __future__ import annotations

import numpy as np

from .camera import Camera
from .render import Scene, wall_marker

MARKER_SIZE = 0.15  # metres (black square edge)
WALL_LAYOUT = [(-0.8, 2.0, 1.4), (0.0, 2.0, 1.6), (0.8, 2.0, 1.4),
               (-0.8, 2.0, 0.7), (0.0, 2.0, 0.9), (0.8, 2.0, 0.7)]


def marker_wall(camera: Camera | None = None, seed=0, **scene_kw):
    """Six markers on a wall at y = 2 m. Returns (scene, marker_map)."""
    planes, marker_map = [], {}
    for i, center in enumerate(WALL_LAYOUT):
        plane, corners = wall_marker(i, center, MARKER_SIZE)
        planes.append(plane)
        marker_map[i] = corners
    return Scene(camera or Camera(), planes, seed=seed, **scene_kw), marker_map


def single_marker(camera: Camera | None = None, seed=0, **scene_kw):
    plane, corners = wall_marker(0, (0.0, 0.0, 0.0), MARKER_SIZE)
    return Scene(camera or Camera(), [plane], seed=seed, **scene_kw), {0: corners}


def camera_path(n=40):
    """A camera sweeping across the room while looking at the wall."""
    s = np.linspace(0, 1, n)
    x = -1.0 + 2.0 * s
    y = 0.2 * np.sin(2 * np.pi * s)
    z = 1.1 + 0.25 * np.sin(4 * np.pi * s)
    return np.column_stack([x, y, z])
