"""Hand-tracking pipeline: RGB-D frame -> filtered 3D hand state.

    camera frame ─► HandPoseModel (GPU) ─► keypoints_to_3d ─► filter ─► pinch ─► HandState

Only the key landmarks (hand_pose.KEY_LANDMARKS) are reconstructed in 3D;
the others stay NaN in the arrays.

Brief detection dropouts (up to `max_missing` frames) hold the last filtered
state; after that the hand counts as lost and the filter resets.
"""

import warnings
from dataclasses import dataclass, field

import numpy as np

from handtrack.camera import Intrinsics, RGBDFrame
from handtrack.filtering import DEFAULT_FILTER, make_filter
from handtrack.geometry import PALM, keypoints_to_3d, palm_frame
from handtrack.gestures import PinchDetector, pinch_distance
from handtrack.hand_pose import INDEX_TIP, KEY_LANDMARKS, THUMB_TIP, Hand, HandPoseModel

warnings.filterwarnings("ignore", "Mean of empty slice")   # palm points can all be NaN for a frame


@dataclass
class HandState:
    t: float                                  # seconds (device color timestamp)
    detected: bool = False                    # hand found in this frame
    tracking: bool = False                    # a filtered estimate exists (detected or held)
    hand: Hand | None = None                  # 2D keypoints of this frame
    raw: np.ndarray = field(default_factory=lambda: np.full((21, 3), np.nan))   # mm, unfiltered
    filt: np.ndarray = field(default_factory=lambda: np.full((21, 3), np.nan))  # mm, filtered
    measured: np.ndarray = field(default_factory=lambda: np.zeros(21, bool))    # own depth (not palm)
    pinch_mm: float = float("nan")            # filtered thumb-tip to index-tip distance
    pinched: bool = False

    @property
    def palm(self) -> np.ndarray:
        """Filtered palm centre (mean of wrist and index/middle/pinky MCP), mm."""
        return np.nanmean(self.filt[list(PALM)], axis=0) if self.tracking else np.full(3, np.nan)

    @property
    def palm_rotation(self) -> np.ndarray | None:
        """Filtered palm orientation (3x3, camera frame), or None (optional rotation feature)."""
        return palm_frame(self.filt) if self.tracking else None

    @property
    def pinch_point(self) -> np.ndarray:
        """Filtered midpoint of the thumb and index fingertips, mm."""
        return (self.filt[THUMB_TIP] + self.filt[INDEX_TIP]) / 2


class HandTracker:
    def __init__(self, intrinsics: Intrinsics, depth_scale: float = 1.0, model: HandPoseModel | None = None,
                 filter_kind: str = DEFAULT_FILTER, filter_kw: dict | None = None, max_missing: int = 5,
                 depth_radius: int = 4, pinch: PinchDetector | None = None):
        self.intr = intrinsics
        self.depth_scale = depth_scale
        self.model = model or HandPoseModel()
        self.filter = make_filter(filter_kind, **(filter_kw or {}))
        self.pinch = pinch or PinchDetector()
        self.max_missing = max_missing
        self.depth_radius = depth_radius
        self.missing = max_missing + 1
        self.last: HandState | None = None

    def update(self, frame: RGBDFrame) -> HandState:
        t = frame.color_ts_us / 1e6
        hand = self.model.detect(frame.color)
        return self.update_from_hand(hand, frame.depth, t)

    def update_from_hand(self, hand: Hand | None, depth: np.ndarray, t: float) -> HandState:
        """Everything after the network; separate so it can be driven by recorded/synthetic data."""
        if hand is None:
            self.missing += 1
            if self.missing > self.max_missing or self.last is None:
                self.filter.reset()
                self.pinch.reset()
                self.last = HandState(t=t)
                return self.last
            held = self.last
            self.last = HandState(t=t, detected=False, tracking=held.tracking, hand=None,
                                  raw=np.full((21, 3), np.nan), filt=held.filt, measured=np.zeros(21, bool),
                                  pinch_mm=held.pinch_mm, pinched=held.pinched)
            return self.last

        self.missing = 0
        raw, measured = keypoints_to_3d(hand.xy, depth, self.intr, self.depth_scale,
                                        radius=self.depth_radius, indices=KEY_LANDMARKS)
        filt = self.filter(raw, t)
        dist = pinch_distance(filt[THUMB_TIP], filt[INDEX_TIP])
        pinched = self.pinch.update(dist)
        self.last = HandState(t=t, detected=True, tracking=bool(np.isfinite(filt[list(PALM)]).any()),
                              hand=hand, raw=raw, filt=filt, measured=measured,
                              pinch_mm=dist, pinched=pinched)
        return self.last
