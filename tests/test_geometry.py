import numpy as np
import pytest

from handtrack.camera import Intrinsics
from handtrack.geometry import deproject, keypoints_to_3d, project, sample_depth

INTR = Intrinsics(fx=516.06, fy=516.16, cx=325.45, cy=241.12, width=640, height=480)


def test_deproject_principal_point_is_on_axis():
    np.testing.assert_allclose(deproject(INTR.cx, INTR.cy, 500.0, INTR), [0, 0, 500])


def test_deproject_known_offset():
    # 100 px right of centre at 516 mm depth -> ~100 mm right
    p = deproject(INTR.cx + 100, INTR.cy, INTR.fx, INTR)
    np.testing.assert_allclose(p, [100, 0, INTR.fx])


def test_project_roundtrip():
    rng = np.random.default_rng(0)
    uv = rng.uniform([0, 0], [640, 480], (50, 2))
    z = rng.uniform(200, 1500, 50)
    np.testing.assert_allclose(project(deproject(uv[:, 0], uv[:, 1], z, INTR), INTR), uv, atol=1e-9)


def finger_scene():
    """Wall at 1500 mm with a 6 px-wide vertical 'finger' at 500 mm ending at row 240."""
    d = np.full((480, 640), 1500, np.uint16)
    d[240:, 317:323] = 500
    return d


def test_foreground_picks_finger_at_tip():
    d = finger_scene()
    # At the fingertip the 9x9 window is mostly wall: a plain median picks the wall.
    assert sample_depth(d, 320, 241, method="median") == 1500
    assert sample_depth(d, 320, 241, method="foreground") == 500


def test_missing_depth_ignored_and_nan_when_empty():
    d = np.zeros((480, 640), np.uint16)
    assert np.isnan(sample_depth(d, 100, 100))
    d[98:103, 98:103] = 700
    assert sample_depth(d, 100, 100) == 700


def test_out_of_image_is_nan():
    assert np.isnan(sample_depth(finger_scene(), -5, 10))
    assert np.isnan(sample_depth(finger_scene(), 10, 480))


def test_depth_scale_applied():
    d = np.full((480, 640), 1000, np.uint16)
    assert sample_depth(d, 50, 50, depth_scale=0.5) == pytest.approx(500)


def test_palm_fallback_for_missing_fingertip():
    d = np.full((480, 640), 600, np.uint16)
    xy = np.tile([[320.0, 240.0]], (21, 1))
    xy[8] = [100, 100]           # index tip over a hole in the depth image
    d[90:111, 90:111] = 0
    pts, measured = keypoints_to_3d(xy, d, INTR)
    assert not measured[8] and measured[0]
    assert pts[8, 2] == 600
    # X, Y still come from the keypoint's own pixel
    np.testing.assert_allclose(pts[8, :2], deproject(100, 100, 600, INTR)[:2])


def test_palm_fallback_for_outlier_depth():
    d = np.full((480, 640), 600, np.uint16)
    d[90:111, 90:111] = 1400     # fingertip landed on the wall behind the hand
    xy = np.tile([[320.0, 240.0]], (21, 1))
    xy[4] = [100, 100]
    pts, measured = keypoints_to_3d(xy, d, INTR)
    assert not measured[4] and pts[4, 2] == 600


def test_indices_subset():
    d = np.full((480, 640), 600, np.uint16)
    xy = np.tile([[320.0, 240.0]], (21, 1))
    pts, measured = keypoints_to_3d(xy, d, INTR, indices=[4, 8])
    assert np.isfinite(pts[[4, 8]]).all()
    assert np.isnan(pts[0]).all() and not measured[0]
