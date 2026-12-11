"""Requirement 5 verification: pinch detection reliability.

Guided trials: the screen alternates between "PINCH" and "RELEASE" prompts
(2.5 s each by default). Follow the prompts with one hand in view. Each
phase is scored over its last second (the first 1.5 s allow for reaction
time and the filter): it counts as correct when the detector's state matches
the prompt in >= 90 % of those frames.

Pass criterion (proposal): >= 90 % of deliberate pinch/release trials
classified correctly. Each trial = one pinch phase + one release phase, both
must be correct for the trial to count. Pinch and release accuracy are also
reported separately, with the number of state changes (ideal: 2 per trial).

The distance trace is saved, and the thresholds are swept offline on the
same recording; the best (enter, exit) pair is printed for gestures.py.

Output: results/req5_<time>.json, .png, .npz

Usage:
  python verification/req5_pinch_trials.py                     # 20 trials (~1m40s)
  python verification/req5_pinch_trials.py --trials 30 --enter 25 --exit 45
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for `import handtrack`

from handtrack import RESULTS_DIR  # noqa: E402
from handtrack.camera import RGBDCamera
from handtrack.filtering import add_filter_args, filter_from_args
from handtrack.gestures import ENTER_MM, EXIT_MM, PinchDetector, run_detector
from handtrack.hand_pose import INDEX_TIP, THUMB_TIP, HandPoseModel, draw_hand
from handtrack.tracker import HandTracker
from handtrack.viz import draw_panel


def score(states, expected, phase_id, t, phase_s, eval_s, ok_frac=0.9):
    """Per-phase correctness. expected/phase_id per frame; phase_id -1 = lead-in."""
    out = []
    for p in range(phase_id.max() + 1):
        m = phase_id == p
        if not m.any():
            continue
        t_end = t[m][0] + phase_s     # phase end (independent of dropped frames)
        w = m & (t >= t_end - eval_s)
        if not w.any():
            out.append((p, bool(expected[m][0]), False))
            continue
        out.append((p, bool(expected[m][0]), bool(np.mean(states[w] == expected[w]) >= ok_frac)))
    return out


def summarize(phases):
    pin = [ok for _, e, ok in phases if e]
    rel = [ok for _, e, ok in phases if not e]
    trials = [a and b for a, b in zip(pin, rel)]
    return {"pinch_correct": int(sum(pin)), "pinch_phases": len(pin),
            "release_correct": int(sum(rel)), "release_phases": len(rel),
            "trials_correct": int(sum(trials)), "trials": len(trials),
            "trial_accuracy": round(float(np.mean(trials)), 3) if trials else None,
            "phase_accuracy": round(float(np.mean(pin + rel)), 3) if pin + rel else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--phase", type=float, default=2.5, help="seconds per PINCH / RELEASE prompt")
    ap.add_argument("--eval", type=float, default=1.0, help="scored seconds at the end of each phase")
    ap.add_argument("--enter", type=float, default=ENTER_MM)
    ap.add_argument("--exit", type=float, default=EXIT_MM)
    add_filter_args(ap)
    ap.add_argument("--auto", action="store_true", help="start without SPACE (unattended smoke test)")
    args = ap.parse_args()

    model = HandPoseModel()
    model.warmup()
    cam = RGBDCamera()
    cam.start()
    tracker = HandTracker(cam.intrinsics, cam.depth_scale, model, *filter_from_args(args),
                          pinch=PinchDetector(args.enter, args.exit))

    lead_in = 3.0
    n_phases = 2 * args.trials
    t0 = None
    rec = []          # t, dist, pinched, expected, phase_id, detected
    window = "Req 5: pinch trials  |  SPACE = start, Q = quit"
    try:
        while True:
            f = cam.read()
            if f is None:
                continue
            st = tracker.update(f)
            now = time.monotonic()
            view = f.color
            if st.hand is not None:
                draw_hand(view, st.hand, label=False)
                a, b = st.hand.xy[THUMB_TIP].astype(int), st.hand.xy[INDEX_TIP].astype(int)
                cv2.line(view, tuple(a), tuple(b), (0, 255, 0) if st.pinched else (0, 200, 255), 2)

            if t0 is None:
                prompt, color, info = "press SPACE to start", (255, 255, 255), ""
            else:
                el = now - t0 - lead_in
                if el < 0:
                    phase, expected = -1, False
                    prompt, color = f"get ready ... {-el:3.1f}  (hand open)", (255, 255, 255)
                else:
                    phase = int(el // args.phase)
                    if phase >= n_phases:
                        break
                    expected = phase % 2 == 0
                    prompt = "PINCH" if expected else "RELEASE"
                    color = (0, 255, 0) if expected else (255, 255, 255)
                rec.append((st.t, st.pinch_mm, st.pinched, expected, phase, st.detected))
                info = f"trial {max(phase, 0) // 2 + 1}/{args.trials}"

            cv2.putText(view, prompt, (20, 460), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 0), 8, cv2.LINE_AA)
            cv2.putText(view, prompt, (20, 460), cv2.FONT_HERSHEY_SIMPLEX, 1.6, color, 3, cv2.LINE_AA)
            dist = f"{st.pinch_mm:5.0f} mm" if np.isfinite(st.pinch_mm) else "  --- "
            draw_panel(view, [info, f"thumb-index {dist}",
                              f"state: {'PINCHED' if st.pinched else 'released'}",
                              f"enter < {args.enter:.0f}  exit > {args.exit:.0f}"])
            cv2.circle(view, (610, 30), 16, (0, 255, 0), -1 if st.pinched else 2)
            cv2.imshow(window, view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if t0 is None and (key == ord(" ") or args.auto):
                t0 = now
    finally:
        cam.stop()
        cv2.destroyAllWindows()

    if not rec:
        print("Not started.")
        return
    r = np.array(rec, dtype=np.float64)
    t, dist, states, expected, phase_id, det = r[:, 0] - r[0, 0], r[:, 1], r[:, 2] > 0, r[:, 3] > 0, r[:, 4].astype(int), r[:, 5] > 0
    phases = score(states, expected, phase_id, t, args.phase, args.eval)
    summ = summarize(phases)
    transitions = int(np.count_nonzero(np.diff(states[phase_id >= 0].astype(int))))

    # Offline threshold sweep on the same distance trace
    sweep = []
    for enter in range(15, 65, 5):
        for gap in (5, 10, 15, 20, 30):
            s = run_detector(dist, enter, enter + gap)
            sm = summarize(score(s, expected, phase_id, t, args.phase, args.eval))
            sweep.append({"enter": enter, "exit": enter + gap, "trial_accuracy": sm["trial_accuracy"],
                          "transitions": int(np.count_nonzero(np.diff(s[phase_id >= 0].astype(int))))})
    best = max(sweep, key=lambda s: (s["trial_accuracy"] or 0, -abs(s["transitions"] - n_phases), s["exit"] - s["enter"]))

    # Distance distributions inside the scored windows, by prompt
    in_eval = np.zeros(len(t), bool)
    for p in range(phase_id.max() + 1):
        m = phase_id == p
        if m.any():
            in_eval |= m & (t >= t[m][0] + args.phase - args.eval)
    pct = lambda x: [round(float(v), 1) for v in np.nanpercentile(x, [5, 50, 95])] if np.isfinite(x).any() else None

    results = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "enter_mm": args.enter, "exit_mm": args.exit, "filter": args.filter, "filter_params": filter_from_args(args)[1],
        "phase_s": args.phase, "eval_s": args.eval,
        **summ,
        "state_changes": transitions, "ideal_state_changes": n_phases,
        "hand_detected_frac": round(float(det[phase_id >= 0].mean()), 3),
        "pass": bool(summ["trial_accuracy"] is not None and summ["trial_accuracy"] >= 0.9),
        "distance_mm_p5_p50_p95": {"pinch_prompt": pct(dist[in_eval & expected]),
                                   "release_prompt": pct(dist[in_eval & ~expected])},
        "best_thresholds": best,
        "sweep": sweep,
    }
    print("\n===== Requirement 5 results =====")
    for k in ("trials_correct", "trials", "trial_accuracy", "pinch_correct", "pinch_phases", "release_correct",
              "release_phases", "state_changes", "ideal_state_changes", "hand_detected_frac", "pass",
              "distance_mm_p5_p50_p95", "best_thresholds"):
        print(f"{k:24s} {results[k]}")

    out_dir = RESULTS_DIR
    out_dir.mkdir(exist_ok=True)
    stem = out_dir / f"req5_{datetime.now():%Y%m%d_%H%M%S}"
    stem.with_suffix(".json").write_text(json.dumps(results, indent=2))
    np.savez_compressed(stem.with_suffix(".npz"), t=t, dist=dist, states=states, expected=expected,
                        phase_id=phase_id, detected=det)
    plot(t, dist, states, expected, phase_id, args, results, stem.with_suffix(".png"))
    print(f"\nSaved {stem}.json / .png / .npz")


def plot(t, dist, states, expected, phase_id, args, results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(12, 4))
    for p in range(phase_id.max() + 1):
        m = phase_id == p
        if m.any() and expected[m][0]:
            ax.axvspan(t[m][0], t[m][0] + args.phase, color="#dff3df", lw=0)
    ax.plot(t, dist, color="#2a6fdb", lw=1.2, label="thumb–index distance")
    ax.axhline(args.enter, color="#d62728", ls="--", lw=1, label=f"enter {args.enter:.0f} mm")
    ax.axhline(args.exit, color="#ff7f0e", ls="--", lw=1, label=f"exit {args.exit:.0f} mm")
    top = np.nanpercentile(dist, 99) * 1.1 if np.isfinite(dist).any() else 150
    ax.fill_between(t, 0, top * 0.04, where=states, color="#2ca02c", step="post", label="detected pinched")
    ax.set(xlabel="time (s)", ylabel="mm", ylim=(0, top),
           title=f"Requirement 5: {results['trials_correct']}/{results['trials']} trials correct "
                 f"(green bands = PINCH prompt)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=110)


if __name__ == "__main__":
    main()
