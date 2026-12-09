import numpy as np

from handtrack.interaction import GRABBED, HOVER, NO_HAND, OPEN, HandMapping, Interaction, Obj


def test_mapping_directions():
    m = HandMapping()
    c = m.to_world(m.center_mm)
    np.testing.assert_allclose(c, m.center_world)
    # user's hand to THEIR right = camera's left (X decreases) -> world +X
    assert m.to_world(m.center_mm + [-150, 0, 0])[0] == c[0] + 1
    # hand up = camera Y decreases -> world +Y
    assert m.to_world(m.center_mm + [0, -130, 0])[1] == c[1] + 1
    # hand pushed toward the camera (Z decreases) -> into the scene (world -Z)
    assert m.to_world(m.center_mm + [0, 0, -130])[2] == c[2] - 1
    assert HandMapping(invert_z=True).to_world(m.center_mm + [0, 0, -130])[2] == c[2] + 1


def test_recenter():
    m = HandMapping()
    m.recenter([30, -20, 480])
    np.testing.assert_allclose(m.to_world([30, -20, 480]), m.center_world)


def scene():
    cube = Obj("red", (1, 0, 0), np.array([0.0, 0.5, 0.0]), target=np.array([0.6, 1.0, -0.5]))
    return cube, Interaction([cube])


def test_states_and_grab_needs_rising_edge():
    cube, it = scene()
    assert it.update(False, False, None) == [] and it.state == NO_HAND
    it.update(True, False, np.array([1.0, 1.0, 1.0]))
    assert it.state == OPEN
    # arriving already pinched does not grab
    it.update(True, True, np.array([1.0, 1.0, 1.0]))
    it.update(True, True, cube.pos.copy())
    assert it.state == HOVER and it.grabbed is None
    it.update(True, False, cube.pos.copy())
    ev = it.update(True, True, cube.pos.copy())
    assert ev == [("grab", "red")] and it.state == GRABBED


def test_translation_is_hand_delta():
    cube, it = scene()
    hand0 = cube.pos + [0.1, 0.05, 0.0]          # grab slightly off-centre
    it.update(True, False, hand0)
    it.update(True, True, hand0)
    it.update(True, True, hand0 + [0.3, 0.2, -0.4])
    np.testing.assert_allclose(cube.pos, [0.3, 0.7, -0.4])


def test_object_stays_above_floor():
    cube, it = scene()
    it.update(True, False, cube.pos.copy())
    it.update(True, True, cube.pos.copy())
    it.update(True, True, cube.pos + [0, -5, 0])
    assert cube.pos[1] == cube.size / 2


def test_place_on_target_snaps_and_completes():
    cube, it = scene()
    h = cube.pos.copy()
    it.update(True, False, h)
    it.update(True, True, h)
    # move in X, Y and Z to within tolerance of the target
    move = np.array([0.65, 0.45, -0.45])         # target offset is (0.6, 0.5, -0.5): within tolerance
    for s in np.linspace(0, 1, 20):
        it.update(True, True, h + s * move)
    ev = it.update(True, False, h + move)
    assert ("release", "red") in ev and ("place", "red") in ev and ("complete", None) in ev
    np.testing.assert_allclose(cube.pos, cube.target)
    assert cube.placed
    # placed objects cannot be hovered / grabbed again
    it.update(True, False, cube.pos.copy())
    assert it.update(True, True, cube.pos.copy()) == [] and it.state == OPEN


def test_release_away_from_target_leaves_object():
    cube, it = scene()
    h = cube.pos.copy()
    it.update(True, False, h)
    it.update(True, True, h)
    it.update(True, True, h + [0.3, 0, 0])
    ev = it.update(True, False, h + [0.3, 0, 0])
    assert ev == [("release", "red")] and not cube.placed
    np.testing.assert_allclose(cube.pos, [0.3, 0.5, 0.0])


def test_hand_lost_releases():
    cube, it = scene()
    it.update(True, False, cube.pos.copy())
    it.update(True, True, cube.pos.copy())
    ev = it.update(False, False, None)
    assert ev == [("release", "red")] and it.grabbed is None and it.state == NO_HAND


def test_hover_grace_survives_small_jump_at_pinch():
    cube, it = scene()
    it.update(True, False, cube.pos.copy())
    jumped = cube.pos + [0.5, 0, 0]                # hand jerks out of range as fingers close
    ev = it.update(True, True, jumped)
    assert ev == [("grab", "red")]
