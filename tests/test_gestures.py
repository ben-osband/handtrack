import numpy as np
import pytest

from handtrack.gestures import PinchDetector, pinch_distance, run_detector


def test_hysteresis():
    d = PinchDetector(enter_mm=30, exit_mm=50)
    assert not d.update(40)          # between thresholds, starting released
    assert d.update(29)              # below enter -> pinched
    assert d.update(45)              # between thresholds -> stays pinched
    assert not d.update(51)          # above exit -> released
    assert not d.update(35)          # between -> stays released


def test_noise_around_single_threshold_does_not_chatter():
    rng = np.random.default_rng(0)
    trace = 30 + rng.normal(0, 4, 300)            # hovering at the enter threshold
    states = run_detector(trace, 30, 50)
    assert np.count_nonzero(np.diff(states.astype(int))) == 1   # enters once, never leaves


def test_confirm_frames_debounce():
    d = PinchDetector(30, 50, confirm_frames=3)
    assert not d.update(10) and not d.update(10)
    assert d.update(10)
    assert d.update(60) and d.update(60) and not d.update(60)
    # an isolated spike does not switch
    d = PinchDetector(30, 50, confirm_frames=2)
    assert not d.update(10) and not d.update(80) and not d.update(10)


def test_nan_keeps_state_and_reset_releases():
    d = PinchDetector()
    d.update(5)
    assert d.update(float("nan"))
    d.reset()
    assert not d.pinched


def test_invalid_thresholds():
    with pytest.raises(ValueError):
        PinchDetector(50, 30)


def test_pinch_distance():
    assert pinch_distance([0, 0, 500], [30, 40, 500]) == 50
