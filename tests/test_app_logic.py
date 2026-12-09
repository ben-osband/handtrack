"""Headless: the scripted virtual hand completes the tasks through the real interaction logic."""
import numpy as np

from handtrack.app import PLACE_TOL, Autopilot, ManipulationTask
from handtrack.interaction import Bounds, Interaction


def run(task, seconds=120, fps=30):
    it = Interaction(task.objects, Bounds(), place_tol=PLACE_TOL)
    pilot = Autopilot(task, it, seed=0)
    task.reset(0.0)
    for i in range(int(seconds * fps)):
        t = i / fps
        tracking, pinched, hand = pilot.step(1 / fps)
        task.on_frame(t, it, it.update(tracking, pinched, hand))
        if task.done:
            return it
    raise AssertionError("task not finished")


def test_manipulation_task_all_trials_succeed():
    task = ManipulationTask(trials=4, seed=3)
    it = run(task)
    r = task.results()
    assert r["successes"] == 4 and r["all_axes_moved_in_successes"]
    assert it.counts["placements"] == 4
    for rec in r["trials"]:
        assert all(abs(v) >= 0.15 for v in rec["target_offset"])     # every trial needs X, Y and Z motion


def test_manipulation_timeout_counts_as_failure():
    task = ManipulationTask(trials=1, time_limit=2.0, seed=0)
    it = Interaction(task.objects, Bounds(), place_tol=PLACE_TOL)
    task.reset(0.0)
    for i in range(100):                       # hand never shows up
        task.on_frame(i / 30, it, it.update(False, False, None))
    assert task.done and task.results()["successes"] == 0


def test_cube_grabbed_during_pause_is_dropped_at_next_trial():
    task = ManipulationTask(trials=2, time_limit=1.0, seed=0)
    it = Interaction(task.objects, Bounds(), place_tol=PLACE_TOL)
    task.reset(0.0)
    t = 0.0
    while task.trial == 0:                     # let trial 1 time out
        task.on_frame(t, it, it.update(False, False, None))
        t += 1 / 30
    p = task.cube.pos.copy()
    it.update(True, False, p)                  # grab during the pause
    it.update(True, True, p)
    assert it.grabbed is task.cube
    while task.pause_until:
        t += 1 / 30
        task.on_frame(t, it, it.update(True, True, p))
    assert it.grabbed is None
    np.testing.assert_allclose(task.cube.pos, ManipulationTask.START)


def test_assembly_task_completes_all_three():
    from handtrack.app import AssemblyTask
    task = AssemblyTask()
    it = run(task)
    r = task.results()
    assert r["completed"] and r["targets_registered"] == 3
    assert set(r["placed_at_s"]) == {"blue", "green", "red"}
    assert it.counts["placements"] == 3


def test_assembly_targets_need_xyz_motion_and_do_not_overlap():
    from handtrack.app import AssemblyTask
    tg = [np.array(t) for *_, t in AssemblyTask.LAYOUT]
    for (_, _, s, t) in AssemblyTask.LAYOUT:
        d = np.abs(np.array(t) - np.array(s))
        assert d[0] > 0.5 and d[2] > 0.5 and d[1] > 0.2
    for i in range(3):
        for j in range(i + 1, 3):
            assert np.max(np.abs(tg[i] - tg[j])) >= 0.25        # cubes are 0.25 wide
