import numpy as np

from handtrack.geometry import palm_frame
from handtrack.hand_pose import INDEX_MCP, MIDDLE_MCP, PINKY_MCP, WRIST
from handtrack.interaction import HandMapping, Interaction, Obj


def rot(axis, deg):
    a = np.radians(deg)
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


def hand_points(r=np.eye(3), center=(0, 0, 500)):
    p = np.full((21, 3), np.nan)
    local = {WRIST: (0, -80, 0), INDEX_MCP: (35, 0, 0), MIDDLE_MCP: (10, 5, 0), PINKY_MCP: (-35, -10, 0)}
    for i, v in local.items():
        p[i] = r @ np.array(v, float) + center
    return p


def test_palm_frame_is_rotation_and_tracks_hand_rotation():
    r0 = palm_frame(hand_points())
    np.testing.assert_allclose(r0 @ r0.T, np.eye(3), atol=1e-9)
    assert np.isclose(np.linalg.det(r0), 1)
    q = rot([0.3, 1, 0.2], 40)
    r1 = palm_frame(hand_points(q))
    np.testing.assert_allclose(r1 @ r0.T, q, atol=1e-9)        # relative rotation recovered


def test_palm_frame_missing_points():
    p = hand_points()
    p[PINKY_MCP] = np.nan
    assert palm_frame(p) is None


def test_rotation_to_world_consistent_with_point_mapping():
    for invert in (False, True):
        # uniform gain: the position map's per-axis gains are not part of orientation, which
        # follows the physical hand rigidly
        m = HandMapping(invert_z=invert, mm_per_unit=np.array([130.0, 130.0, 130.0]))
        q = rot([1, 2, 3], 30)
        v = np.array([10.0, -20, 30])
        # rotating a displacement in the camera frame then mapping == mapping then rotating in the world
        a = m.to_world(m.center_mm + q @ v) - m.center_world
        b = m.rotation_to_world(q) @ (m.to_world(m.center_mm + v) - m.center_world)
        np.testing.assert_allclose(a, b, atol=1e-12)


def test_grabbed_object_turns_with_hand_only_when_enabled():
    for enabled in (True, False):
        cube = Obj("c", (1, 0, 0), np.array([0, 0.5, 0.0]))
        it = Interaction([cube], rotate=enabled)
        r0 = rot([0, 1, 0], 10)
        it.update(True, False, cube.pos.copy(), r0)
        it.update(True, True, cube.pos.copy(), r0)
        q = rot([0, 1, 0], 45)
        it.update(True, True, cube.pos.copy(), q @ r0)
        np.testing.assert_allclose(cube.rot, q if enabled else np.eye(3), atol=1e-12)
