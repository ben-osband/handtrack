"""Requirement 4 verification: stable hand position.

Hold the hand still in the interaction region and record the filtered XYZ of
the key landmarks for 10 s; report the peak-to-peak variation per axis.

Flow: live view -> press SPACE -> 3 s countdown (get still) -> 10 s recording.

Reported for the palm centre, index tip, thumb tip and wrist:
  * peak-to-peak (max - min) of X, Y, Z: raw and filtered
  * standard deviation, raw and filtered

The raw trace is saved, and the same recording is re-filtered offline with
a range of EMA alphas (and a One-Euro filter), so one 10 s recording gives
the stability side of the tuning table; lag for each alpha is from the
filter's time constant at the measured frame rate.

Output: results/req4_<time>.json, .png (traces), .npz (raw trace).

Usage:
  python verification/req4_stationary.py                       # EMA, alpha 0.4
  python verification/req4_stationary.py --alpha 0.2
  python verification/req4_stationary.py --filter one_euro
"""

import argparse
import json
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for `import handtrack`

from handtrack import RESULTS_DIR  # noqa: E402
from handtrack.camera import RGBDCamera
from handtrack.filtering import ExpFilter, OneEuroFilter, lag_frames, peak_to_peak
from handtrack.geometry import PALM
from handtrack.hand_pose import INDEX_TIP, THUMB_TIP, WRIST, HandPoseModel, draw_hand
from handtrack.tracker import HandTracker
from handtrack.viz import draw_panel

warnings.filterwarnings("ignore", "Mean of empty slice")   # NaN rows = detection dropouts
POINTS = {"palm": None, "index_tip": INDEX_TIP, "thumb_tip": THUMB_TIP, "wrist": WRIST}
SWEEP_ALPHAS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]


def point_trace(pts: np.ndarray, name: str) -> np.ndarray:
    """(T, 21, 3) -> (T, 3) trace of one named point (palm = mean of palm landmarks)."""
    if POINTS[name] is None:
        return np.nanmean(pts[:, list(PALM)], axis=1)
    return pts[:, POINTS[name]]


def jitter(trace: np.ndarray, win: int = 31) -> np.ndarray:
    """Per-axis std of the trace minus its ~1 s centred moving average.

    A person cannot hold a hand perfectly still: it drifts a few mm over 10 s.
    That slow drift is real motion the filter should follow; the residual
    after removing it is the frame-to-frame jitter the filter should remove.
    """
    out = []
    for c in trace.T:
        ok = np.isfinite(c)
        if ok.sum() < win:
            out.append(np.nan)
            continue
        x = np.interp(np.arange(len(c)), np.flatnonzero(ok), c[ok])
        ma = np.convolve(np.pad(x, win // 2, mode="edge"), np.ones(win) / win, mode="valid")
        out.append(float(np.std((x - ma)[ok])))
    return np.array(out)


def stats(trace: np.ndarray) -> dict:
    pp = peak_to_peak(trace)
    return {"pp_xyz_mm": [round(float(v), 2) for v in pp], "pp_max_mm": round(float(pp.max()), 2),
            "std_xyz_mm": [round(float(v), 2) for v in np.nanstd(trace, axis=0)],
            "jitter_xyz_mm": [round(float(v), 2) for v in jitter(trace)]}


def refilter(raw: np.ndarray, t: np.ndarray, filt) -> np.ndarray:
    return np.array([filt(p, ti) for p, ti in zip(raw, t)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=10.0)
    ap.add_argument("--countdown", type=float, default=3.0)
    ap.add_argument("--filter", choices=["ema", "one_euro"], default="ema")
    ap.add_argument("--alpha", type=float, default=0.4, help="EMA alpha")
    ap.add_argument("--dead-zone", type=float, default=0.0, help="mm")
    ap.add_argument("--auto", action="store_true", help="start without SPACE (unattended smoke test)")
    args = ap.parse_args()

    fkw = {"alpha": args.alpha} if args.filter == "ema" else {}
    fkw["dead_zone_mm"] = args.dead_zone

    model = HandPoseModel()
    model.warmup()
    cam = RGBDCamera()
    cam.start()
    tracker = HandTracker(cam.intrinsics, cam.depth_scale, model, args.filter, fkw)

    t_rec0 = None                 # host time recording starts (after countdown)
    rec_t, rec_raw, rec_filt, rec_det = [], [], [], []
    window = "Req 4: stationary test  |  SPACE = start, Q = quit"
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

            if t_rec0 is not None and now >= t_rec0:
                rec_t.append(st.t)
                rec_raw.append(st.raw)
                rec_filt.append(st.filt)
                rec_det.append(st.detected)
                if now - t_rec0 >= args.duration:
                    break

            if t_rec0 is None:
                status = "hold your hand still, then press SPACE"
            elif now < t_rec0:
                status = f"get still ... {t_rec0 - now:3.1f}"
            else:
                status = f"RECORDING {now - t_rec0:4.1f} / {args.duration:.0f} s - don't move"
            palm = st.palm
            lines = [status,
                     "palm  " + ("  ".join(f"{v:6.0f}" for v in palm) if np.isfinite(palm).all() else "no hand"),
                     f"filter {args.filter} " + (f"a={args.alpha}" if args.filter == "ema" else "")]
            draw_panel(view, lines, color=(0, 0, 255) if t_rec0 and now >= t_rec0 else (255, 255, 255))
            cv2.imshow(window, view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if t_rec0 is None and (key == ord(" ") or args.auto):
                t_rec0 = now + (0 if args.auto else args.countdown)
    finally:
        cam.stop()
        cv2.destroyAllWindows()

    if len(rec_t) < 10:
        print("Recording too short / not completed.")
        return
    t = np.array(rec_t)
    t -= t[0]
    raw, filt, det = np.array(rec_raw), np.array(rec_filt), np.array(rec_det)
    fps = (len(t) - 1) / t[-1]

    results = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "filter": args.filter, "filter_params": fkw,
        "duration_s": round(float(t[-1]), 2), "frames": len(t), "fps": round(fps, 1),
        "detected_frac": round(float(det.mean()), 3),
        "points": {},
        "sweep": [],
    }
    if not det.any():
        print("No hand detected during the recording.")
    for name in POINTS:
        results["points"][name] = {"raw": stats(point_trace(raw, name)),
                                   "filtered": stats(point_trace(filt, name))}

    # Offline sweep on the same raw data (NaN rows = detection dropouts, held by the filter)
    for a in SWEEP_ALPHAS:
        ft = refilter(raw, t, ExpFilter(alpha=a))[15:]      # skip the first 0.5 s (filter warm-up)
        results["sweep"].append({"filter": f"ema a={a}", "lag_ms": round(lag_frames(a) / fps * 1000),
                                 **{n: stats(point_trace(ft, n))["pp_max_mm"] for n in POINTS}})
    ft = refilter(raw, t, OneEuroFilter())[15:]
    results["sweep"].append({"filter": "one_euro (0.5 Hz, beta 0.01)", "lag_ms": None,
                             **{n: stats(point_trace(ft, n))["pp_max_mm"] for n in POINTS}})

    print("\n===== Requirement 4 results =====")
    print(f"{results['frames']} frames, {results['fps']} FPS, hand detected {results['detected_frac'] * 100:.0f} %")
    print(f"{'point':10s} {'raw p-p X/Y/Z (mm)':>24s} {'filtered p-p X/Y/Z (mm)':>26s} "
          f"{'raw jitter':>20s} {'filtered jitter':>20s}")
    for n, r in results["points"].items():
        print(f"{n:10s} {str(r['raw']['pp_xyz_mm']):>24s} {str(r['filtered']['pp_xyz_mm']):>26s} "
              f"{str(r['raw']['jitter_xyz_mm']):>20s} {str(r['filtered']['jitter_xyz_mm']):>20s}")
    print("\nOffline sweep: max-axis peak-to-peak (mm) after filtering, same recording")
    print(f"{'filter':30s} {'lag':>6s} " + " ".join(f"{n:>9s}" for n in POINTS))
    for s in results["sweep"]:
        lag = f"{s['lag_ms']}ms" if s["lag_ms"] is not None else "adapt"
        print(f"{s['filter']:30s} {lag:>6s} " + " ".join(f"{s[n]:9.1f}" for n in POINTS))

    out_dir = RESULTS_DIR
    out_dir.mkdir(exist_ok=True)
    stem = out_dir / f"req4_{datetime.now():%Y%m%d_%H%M%S}"
    stem.with_suffix(".json").write_text(json.dumps(results, indent=2))
    np.savez_compressed(stem.with_suffix(".npz"), t=t, raw=raw, filt=filt, detected=det)
    plot(t, raw, filt, stem.with_suffix(".png"), results)
    print(f"\nSaved {stem}.json / .png / .npz")


def plot(t, raw, filt, path, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 2, figsize=(11, 7), sharex=True)
    for col, name in enumerate(["palm", "index_tip"]):
        r, fl = point_trace(raw, name), point_trace(filt, name)
        for row, axis in enumerate("XYZ"):
            ax = axes[row, col]
            m = np.nanmean(fl[:, row])
            ax.plot(t, r[:, row] - m, color="#bbbbbb", lw=1, label="raw")
            ax.plot(t, fl[:, row] - m, color="#2a6fdb", lw=1.6, label="filtered")
            pp = results["points"][name]["filtered"]["pp_xyz_mm"][row]
            ax.set_ylabel(f"{axis} − mean (mm)")
            ax.set_title(f"{name} {axis}: filtered p-p {pp:.1f} mm", fontsize=9)
            ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(frameon=False, fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("time (s)")
    fp = results["filter_params"]
    fig.suptitle(f"Requirement 4: stationary hand, {results['filter']} {fp}")
    fig.tight_layout()
    fig.savefig(path, dpi=110)


if __name__ == "__main__":
    main()
