import numpy as np

from handtrack.gestures import run_detector
from verification.req5_pinch_trials import score, summarize

FPS, PHASE, EVAL = 30, 2.5, 1.0


def synthetic(trials=10, reaction_s=0.6, miss_trial=None):
    """Distance trace of a user following PINCH/RELEASE prompts with a reaction delay."""
    n = int(2 * trials * PHASE * FPS)
    t = np.arange(n) / FPS
    phase_id = (t // PHASE).astype(int)
    expected = phase_id % 2 == 0
    in_phase = t - phase_id * PHASE
    # the hand follows the prompt after reaction_s
    follow = np.where(in_phase >= reaction_s, expected, ~expected)
    follow[:int(reaction_s * FPS)] = False
    if miss_trial is not None:            # user (or detector) misses this pinch entirely
        follow[phase_id == 2 * miss_trial] = False
    rng = np.random.default_rng(0)
    dist = np.where(follow, 15.0, 90.0) + rng.normal(0, 3, n)
    return t, dist, expected, phase_id


def test_perfect_user_scores_100pct():
    t, dist, expected, phase_id = synthetic()
    s = summarize(score(run_detector(dist, 30, 50), expected, phase_id, t, PHASE, EVAL))
    assert s["trial_accuracy"] == 1.0 and s["trials"] == 10


def test_slow_reaction_beyond_allowance_fails():
    t, dist, expected, phase_id = synthetic(reaction_s=1.8)     # past the 1.5 s allowance
    s = summarize(score(run_detector(dist, 30, 50), expected, phase_id, t, PHASE, EVAL))
    assert s["trial_accuracy"] < 0.5


def test_one_missed_pinch():
    t, dist, expected, phase_id = synthetic(miss_trial=3)
    s = summarize(score(run_detector(dist, 30, 50), expected, phase_id, t, PHASE, EVAL))
    assert s["trials_correct"] == 9 and s["pinch_correct"] == 9 and s["release_correct"] == 10
