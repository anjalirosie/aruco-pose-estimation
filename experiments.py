"""Measure accuracy against ground truth. Prints the tables used in the README.

Run:  python experiments.py
"""
from __future__ import annotations

import numpy as np

from vision import Camera, MarkerLocalizer, calibrate_from_images, look_at, render_chessboard_views
from vision.markers import rotation_angle_deg
from vision.scenes import MARKER_SIZE, single_marker


def calibration_experiment(cam):
    images, objp, pattern = render_chessboard_views(cam, n_views=15)
    res = calibrate_from_images(images, objp, pattern)
    K = res["K"]
    print("## Calibration (15 synthetic chessboard views)")
    print(f"reprojection RMS: {res['rms_px']:.3f} px, views used: {res['n_used']}")
    for name, true, est in [("fx", cam.fx, K[0, 0]), ("fy", cam.fy, K[1, 1]),
                            ("cx", cam.cx, K[0, 2]), ("cy", cam.cy, K[1, 2]),
                            ("k1", cam.dist[0], res["dist"][0]), ("k2", cam.dist[1], res["dist"][1])]:
        print(f"  {name}: true {true:9.4f}   estimated {est:9.4f}")
    return res


def single_marker_vs_distance(cam, calib, distances=(0.5, 1.0, 2.0, 3.0, 4.0), trials=12):
    """Pose error of ONE marker vs distance, with and without distortion correction
    and sub-pixel corner refinement (an ablation study)."""
    import cv2
    scene, _ = single_marker(cam, seed=1)
    rng = np.random.default_rng(0)
    variants = {
        "calibrated + subpix": (calib["K"], calib["dist"], True),
        "no distortion model": (calib["K"], np.zeros(5), True),
        "no subpix refinement": (calib["K"], calib["dist"], False),
    }
    print("\n## Single-marker pose error vs distance (median of", trials, "random views)")
    print(f"{'distance':>9} | " + " | ".join(f"{v:>26}" for v in variants))
    table = {}
    for d in distances:
        errs = {v: [] for v in variants}
        for _ in range(trials):
            # Random viewpoint at distance d, up to ~30 deg off-axis, marker anywhere in view.
            az, el = rng.uniform(-0.5, 0.5, 2)
            pos = d * np.array([np.sin(az), -np.cos(az) * np.cos(el), np.sin(el)])
            R, t = look_at(pos, rng.uniform(-0.15, 0.15, 3) * d * [1, 0, 1])
            img = scene.render(R, t)
            for v, (K, dist, subpix) in variants.items():
                loc = MarkerLocalizer(K, dist, MARKER_SIZE)
                if not subpix:
                    p = cv2.aruco.DetectorParameters()
                    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_NONE
                    loc.detector = cv2.aruco.ArucoDetector(loc.detector.getDictionary(), p)
                poses = loc.marker_poses(loc.detect(img))
                if 0 not in poses:
                    errs[v].append(np.nan)
                    continue
                # Marker frame (x right, y up, z out of the wall toward -y world)
                # -> true marker position in camera = R @ 0 + t
                errs[v].append(np.linalg.norm(poses[0][1] - t) * 1000)
        table[d] = {v: float(np.nanmedian(e)) for v, e in errs.items()}
        print(f"{d:8.1f}m | " + " | ".join(f"{table[d][v]:23.1f} mm" for v in variants))
    return table


if __name__ == "__main__":
    cam = Camera()
    calib = calibration_experiment(cam)
    single_marker_vs_distance(cam, calib)
