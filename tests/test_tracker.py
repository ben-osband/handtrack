import numpy as np

from handtrack.camera import Intrinsics
from handtrack.hand_pose import INDEX_TIP, THUMB_TIP, Hand
from handtrack.tracker import HandTracker

INTR = Intrinsics(fx=516.06, fy=516.16, cx=325.45, cy=241.12, width=640, height=480)


class NoModel:
    """Stands in for HandPoseModel; the tests call update_from_hand directly."""


def make_hand(u=320.0, v=240.0):
    rng = np.random.default_rng(0)
    xy = np.array([u, v]) + rng.uniform(-40, 40, (21, 2))
    return Hand(xy=xy.astype(np.float32), conf=np.ones(21, np.float32), box=np.zeros(4), score=0.9)


def test_tracker_reconstructs_and_filters():
    depth = np.full((480, 640), 500, np.uint16)
    tr = HandTracker(INTR, model=NoModel(), filter_kind="ema", filter_kw={"alpha": 0.5})
    st = tr.update_from_hand(make_hand(), depth, 0.0)
    assert st.detected and st.tracking
    assert st.raw[INDEX_TIP, 2] == 500 and st.raw[THUMB_TIP, 2] == 500
    assert np.isnan(st.raw[12]).all()                 # not a key landmark
    np.testing.assert_allclose(st.palm[2], 500)
    depth[:] = 600
    st = tr.update_from_hand(make_hand(), depth, 1 / 30)
    np.testing.assert_allclose(st.filt[INDEX_TIP, 2], 550)   # alpha 0.5 blend


def test_short_dropout_holds_long_dropout_resets():
    depth = np.full((480, 640), 500, np.uint16)
    tr = HandTracker(INTR, model=NoModel(), max_missing=3)
    tr.update_from_hand(make_hand(), depth, 0.0)
    for i in range(3):
        st = tr.update_from_hand(None, depth, (i + 1) / 30)
        assert st.tracking and not st.detected
        assert st.filt[INDEX_TIP, 2] == 500
    st = tr.update_from_hand(None, depth, 4 / 30)
    assert not st.tracking
    depth[:] = 800                                     # new hand: no blending with the old one
    st = tr.update_from_hand(make_hand(), depth, 5 / 30)
    assert st.filt[INDEX_TIP, 2] == 800


def test_tracker_pinch_state():
    depth = np.full((480, 640), 500, np.uint16)
    tr = HandTracker(INTR, model=NoModel(), filter_kind="ema", filter_kw={"alpha": 1.0})
    h = make_hand()
    h.xy[THUMB_TIP] = [300, 240]
    h.xy[INDEX_TIP] = [400, 240]                  # 100 px apart at 500 mm ~ 97 mm
    st = tr.update_from_hand(h, depth, 0.0)
    assert not st.pinched and st.pinch_mm == np.float64(st.pinch_mm) and 90 < st.pinch_mm < 100
    h.xy[INDEX_TIP] = [310, 240]                  # ~10 mm
    st = tr.update_from_hand(h, depth, 1 / 30)
    assert st.pinched
    for i in range(10):                           # hand lost -> released
        st = tr.update_from_hand(None, depth, (2 + i) / 30)
    assert not st.pinched
