"""Generate media/: calibration views, and a GIF of a camera localizing itself from a
wall of ArUco markers (estimated vs true path). Prints localization accuracy.

Run:  python demo.py
"""
from __future__ import annotations

import io

import cv2
import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from vision import Camera, MarkerLocalizer, calibrate_from_images, look_at, render_chessboard_views
from vision.markers import rotation_angle_deg
from vision.scenes import MARKER_SIZE, WALL_LAYOUT, camera_path, marker_wall


def calibration_figure(images, pattern, path="media/calibration.png"):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
    for ax, img in zip(axes, images[:3]):
        found, corners = cv2.findChessboardCorners(img, pattern)
        vis = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        cv2.drawChessboardCorners(vis, pattern, corners, found)
        ax.imshow(vis); ax.axis("off")
    fig.suptitle("Synthetic calibration views (detected corners drawn). Note the barrel distortion.")
    fig.tight_layout(); fig.savefig(path, dpi=70); plt.close(fig)
    print("wrote", path)


def localization_gif(cam, calib, path="media/localization.gif"):
    scene, marker_map = marker_wall(cam, seed=3)
    loc = MarkerLocalizer(calib["K"], calib["dist"], MARKER_SIZE, marker_map)
    true_pos, est_pos, frames, pos_err, rot_err = [], [], [], [], []
    for p in camera_path(40):
        R, t = look_at(p, (0.0, 2.0, 1.1))
        img = scene.render(R, t)
        det = loc.detect(img)
        res = loc.localize(det)
        true_pos.append(p)
        Re, te, info = res
        est = -Re.T @ te
        est_pos.append(est)
        pos_err.append(np.linalg.norm(est - p)); rot_err.append(rotation_angle_deg(Re, R))

        vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        cv2.aruco.drawDetectedMarkers(vis, [c.reshape(1, 4, 2) for c in det.values()],
                                      np.array(list(det.keys())))
        for mid, (Rm, tm) in loc.marker_poses(det).items():
            cv2.drawFrameAxes(vis, loc.K, loc.dist, cv2.Rodrigues(Rm)[0], tm, MARKER_SIZE * 0.6, 3)
        vis = cv2.cvtColor(cv2.resize(vis, (480, 360)), cv2.COLOR_BGR2RGB)

        fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw={"width_ratios": [1.25, 1]})
        a1.imshow(vis); a1.axis("off"); a1.set_title(f"camera view: {len(det)} markers detected")
        T, E = np.array(true_pos), np.array(est_pos)
        wall = np.array(WALL_LAYOUT)
        a2.scatter(wall[:, 0], wall[:, 1], marker="s", c="k", s=40, label="markers (on wall)")
        a2.plot(T[:, 0], T[:, 1], "k-", lw=2, label="true camera path")
        a2.plot(E[:, 0], E[:, 1], "r--", lw=2, label="estimated")
        a2.set_xlim(-1.3, 1.3); a2.set_ylim(-0.5, 2.3); a2.set_aspect("equal")
        a2.set_xlabel("x (m)"); a2.set_ylabel("y (m)")
        a2.set_title(f"top view. error now: {1000 * pos_err[-1]:.1f} mm, {rot_err[-1]:.2f}°", fontsize=10)
        a2.legend(fontsize=7, loc="center right")
        fig.tight_layout()
        buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=70); plt.close(fig)
        buf.seek(0); frames.append(imageio.imread(buf))
    imageio.mimsave(path, frames + [frames[-1]] * 8, duration=0.12, loop=0)
    print("wrote", path)
    pe, re = 1000 * np.array(pos_err), np.array(rot_err)
    print(f"camera localization over {len(pe)} frames: position error mean {pe.mean():.1f} mm, "
          f"max {pe.max():.1f} mm; rotation error mean {re.mean():.3f} deg, max {re.max():.3f} deg")


if __name__ == "__main__":
    cam = Camera()
    images, objp, pattern = render_chessboard_views(cam, n_views=15)
    calib = calibrate_from_images(images, objp, pattern)
    calibration_figure(images, pattern)
    localization_gif(cam, calib)
