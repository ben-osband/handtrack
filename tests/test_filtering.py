import numpy as np
import pytest

from handtrack.filtering import ExpFilter, OneEuroFilter, lag_frames, peak_to_peak


def test_ema_matches_formula():
    f = ExpFilter(alpha=0.25)
    assert f(np.array([0.0, 0, 0]))[0] == 0
    assert f(np.array([100.0, 0, 0]))[0] == pytest.approx(25)
    assert f(np.array([100.0, 0, 0]))[0] == pytest.approx(25 + 0.25 * 75)


def test_ema_alpha_one_is_passthrough():
    f = ExpFilter(alpha=1.0)
    for x in (1.0, 5.0, -3.0):
        assert f(np.array([x, x, x]))[0] == x


def test_ema_reduces_noise_by_expected_factor():
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 5, (5000, 3))
    a = 0.2
    f = ExpFilter(alpha=a)
    out = np.array([f(p) for p in noise])[100:]
    # white noise variance through an EMA scales by a / (2 - a)
    assert out.std() == pytest.approx(5 * np.sqrt(a / (2 - a)), rel=0.08)


def test_nan_holds_previous_and_new_points_start_fresh():
    f = ExpFilter(alpha=0.5)
    f(np.array([[10.0, 0, 0], [np.nan] * 3]))
    out = f(np.array([[np.nan] * 3, [50.0, 0, 0]]))
    assert out[0, 0] == 10          # held
    assert out[1, 0] == 50          # first measurement of this point: no blending with NaN


def test_reset():
    f = ExpFilter(alpha=0.1)
    f(np.array([0.0, 0, 0]))
    f.reset()
    assert f(np.array([100.0, 0, 0]))[0] == 100


def test_dead_zone_holds_small_moves():
    f = ExpFilter(alpha=1.0, dead_zone_mm=3.0)
    f(np.array([0.0, 0, 0]))
    assert f(np.array([2.0, 0, 0]))[0] == 0
    assert f(np.array([5.0, 0, 0]))[0] == 5


def test_lag_frames():
    assert lag_frames(1.0) == 0
    # EMA with a=0.5 covers 63 % of a step in ~1.44 frames
    assert lag_frames(0.5) == pytest.approx(1.44, abs=0.01)


def test_one_euro_smooths_at_rest_and_tracks_motion():
    rng = np.random.default_rng(1)
    f = OneEuroFilter(min_cutoff=0.5, beta=0.01)
    still = [f(np.array([0, 0, 500.0]) + rng.normal(0, 3, 3), t=i / 30) for i in range(300)]
    assert np.std(np.array(still)[30:, 0]) < 1.2          # raw std is 3
    # fast ramp (300 mm/s): lag should be small once moving
    out = [f(np.array([10.0 * i, 0, 500]), t=(300 + i) / 30) for i in range(60)]
    assert 10.0 * 59 - out[-1][0] < 40                    # < 40 mm behind at 300 mm/s


def test_peak_to_peak():
    tr = np.array([[0, 1, 2], [3, -1, 2], [np.nan, 0, 2]], float)
    np.testing.assert_allclose(peak_to_peak(tr), [3, 2, 0])
