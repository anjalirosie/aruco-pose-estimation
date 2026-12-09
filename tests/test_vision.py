import numpy as np
import pytest

from vision import Camera, MarkerLocalizer, calibrate_from_images, look_at, render_chessboard_views
from vision.markers import rotation_angle_deg
from vision.scenes import MARKER_SIZE, marker_wall, single_marker


@pytest.fixture(scope="module")
def cam():
    return Camera()


@pytest.fixture(scope="module")
def calib(cam):
    images, objp, pattern = render_chessboard_views(cam, n_views=12)
    return calibrate_from_images(images, objp, pattern)


def test_look_at_points_camera_at_target():
    R, t = look_at((0, 0, 0), (0, 5, 0))
    target_cam = R @ np.array([0, 5, 0]) + t
    assert target_cam[:2] == pytest.approx([0, 0], abs=1e-12)   # centred
    assert target_cam[2] == pytest.approx(5.0)                  # in front (z forward)
    assert np.linalg.det(R) == pytest.approx(1.0)               # proper rotation


def test_projection_of_point_on_optical_axis_hits_principal_point(cam):
    px = cam.project([[0, 0, 2.0]], np.eye(3), np.zeros(3))
    assert px[0] == pytest.approx([cam.cx, cam.cy])


def test_calibration_recovers_intrinsics(cam, calib):
    K = calib["K"]
    assert calib["rms_px"] < 0.3
    assert K[0, 0] == pytest.approx(cam.fx, rel=0.005)
    assert K[1, 1] == pytest.approx(cam.fy, rel=0.005)
    assert K[0, 2] == pytest.approx(cam.cx, abs=2.0)
    assert calib["dist"][0] == pytest.approx(cam.dist[0], abs=0.02)


def test_single_marker_pose_close_range(cam, calib):
    scene, _ = single_marker(cam, seed=2)
    R, t = look_at((0.1, -0.8, 0.05), (0, 0, 0))
    loc = MarkerLocalizer(calib["K"], calib["dist"], MARKER_SIZE)
    poses = loc.marker_poses(loc.detect(scene.render(R, t)))
    assert 0 in poses
    assert np.linalg.norm(poses[0][1] - t) < 0.01           # < 1 cm at 0.8 m


def test_camera_localization_from_marker_map(cam, calib):
    scene, mmap = marker_wall(cam, seed=4)
    loc = MarkerLocalizer(calib["K"], calib["dist"], MARKER_SIZE, mmap)
    for p in [(-0.5, 0.0, 1.0), (0.3, 0.2, 1.3), (0.7, -0.1, 0.9)]:
        R, t = look_at(p, (0, 2, 1.1))
        Re, te, info = loc.localize(loc.detect(scene.render(R, t)))
        assert len(info["ids"]) == 6
        assert np.linalg.norm(-Re.T @ te - np.array(p)) < 0.01   # < 1 cm
        assert rotation_angle_deg(Re, R) < 0.3
        assert info["reproj_px"] < 1.0


def test_ignoring_distortion_hurts_accuracy(cam, calib):
    """Ablation: the same image, with and without the distortion model."""
    scene, mmap = marker_wall(cam, seed=5)
    R, t = look_at((-0.6, 0.1, 1.2), (0, 2, 1.1))
    img = scene.render(R, t)
    errs = []
    for dist in (calib["dist"], np.zeros(5)):
        loc = MarkerLocalizer(calib["K"], dist, MARKER_SIZE, mmap)
        Re, te, _ = loc.localize(loc.detect(img))
        errs.append(np.linalg.norm(-Re.T @ te - np.array([-0.6, 0.1, 1.2])))
    assert errs[0] < errs[1]


def test_no_markers_returns_none(cam, calib):
    loc = MarkerLocalizer(calib["K"], calib["dist"], MARKER_SIZE, {})
    blank = np.full((cam.height, cam.width), 128, np.uint8)
    assert loc.detect(blank) == {}
    assert loc.localize({}) is None
