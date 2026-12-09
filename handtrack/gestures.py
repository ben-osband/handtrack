"""Pinch detection with hysteresis (Requirement 5).

The pinch signal is the 3D Euclidean distance between the (filtered) thumb
tip and index fingertip. Two thresholds give hysteresis:

    released --(distance < enter_mm)--> pinched
    pinched  --(distance > exit_mm)---> released        (exit_mm > enter_mm)

so noise around a single threshold cannot toggle the state every frame.
`confirm_frames` optionally requires the condition on several consecutive
frames before switching (debounce). A missing measurement (NaN) keeps the
current state; losing the hand releases.

The thresholds are starting values, to be tuned from verification/req5_pinch_trials.py
recordings (it sweeps them offline and prints the best pair).
"""

import numpy as np

ENTER_MM = 30.0
EXIT_MM = 50.0


class PinchDetector:
    def __init__(self, enter_mm: float = ENTER_MM, exit_mm: float = EXIT_MM, confirm_frames: int = 1):
        if exit_mm <= enter_mm:
            raise ValueError("exit_mm must be larger than enter_mm (hysteresis)")
        self.enter_mm = enter_mm
        self.exit_mm = exit_mm
        self.confirm_frames = confirm_frames
        self.pinched = False
        self._count = 0

    def reset(self):
        self.pinched = False
        self._count = 0

    def update(self, distance_mm: float) -> bool:
        if not np.isfinite(distance_mm):
            self._count = 0
            return self.pinched
        want_switch = (distance_mm > self.exit_mm) if self.pinched else (distance_mm < self.enter_mm)
        self._count = self._count + 1 if want_switch else 0
        if self._count >= self.confirm_frames:
            self.pinched = not self.pinched
            self._count = 0
        return self.pinched


def pinch_distance(thumb_tip: np.ndarray, index_tip: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(thumb_tip) - np.asarray(index_tip)))


def run_detector(distances: np.ndarray, enter_mm: float, exit_mm: float, confirm_frames: int = 1) -> np.ndarray:
    """Pinch state for a recorded distance trace (offline threshold tuning)."""
    d = PinchDetector(enter_mm, exit_mm, confirm_frames)
    return np.array([d.update(x) for x in distances], bool)
