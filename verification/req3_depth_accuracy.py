"""Requirement 3 verification: 3D landmark reconstruction.

Place the index fingertip (or a flat target) at several distances measured
with a tape measure from the FRONT GLASS of the camera, and compare the
measured Z with the known distance.

The live view shows the skeleton and the live XYZ (mm) of the key landmarks.
For each distance in --distances:
  1. hold the fingertip / target at that distance (the prompt says which)
  2. press SPACE: the next --frames frames are averaged
  3. R redoes the previous distance, Q/ESC finishes early

Modes:
  --mode finger   (default) measure at the detected index fingertip (keypoint 8)
  --mode center   measure at the image centre (crosshair); use a flat card or
                  box face, to separate camera depth error from fingertip error

Output: table of known vs measured Z, results/req3_<time>.json and a plot
results/req3_<time>.png.

Usage:
  python verification/req3_depth_accuracy.py --distances 300 400 500 600 700 800
  python verification/req3_depth_accuracy.py --mode center --distances 400 600 800 1000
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
from handtrack.camera import RGBDCamera, colorize_depth
from handtrack.geometry import keypoints_to_3d, sample_depth
from handtrack.hand_pose import INDEX_TIP, KEY_LANDMARKS, NAMES, HandPoseModel, draw_hand
from handtrack.viz import draw_panel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--distances", type=float, nargs="+", default=[300, 400, 500, 600, 700, 800],
                    help="known distances in mm, in the order you will place the target")
    ap.add_argument("--mode", choices=["finger", "center"], default="finger")
    ap.add_argument("--frames", type=int, default=30, help="frames averaged per distance")
    ap.add_argument("--method", default="foreground", choices=["foreground", "median", "pixel"],
                    help="depth estimator (geometry.sample_depth)")
    ap.add_argument("--radius", type=int, default=4, help="depth window half-size, px")
    ap.add_argument("--auto", action="store_true", help="press SPACE automatically (unattended smoke test)")
    args = ap.parse_args()

    model = HandPoseModel()
    model.warmup()
    cam = RGBDCamera()
    cam.start()
    intr = cam.intrinsics

    rows = []                       # one dict per completed distance
    k = 0                           # index into args.distances
    collecting: list[float] = []
    window = "Req 3: 3D reconstruction  |  SPACE = measure, R = redo, Q = quit"
    try:
        while k < len(args.distances):
            f = cam.read()
            if f is None:
                continue
            hand = model.detect(f.color)
            view = f.color

            z = float("nan")
            lines = []
            if hand is not None:
                draw_hand(view, hand)
                pts, measured = keypoints_to_3d(hand.xy, f.depth, intr, cam.depth_scale,
                                                radius=args.radius, method=args.method,
                                                indices=KEY_LANDMARKS)
                for i in KEY_LANDMARKS:
                    flag = "" if measured[i] else " *"
                    lines.append(f"{NAMES[i]:10s} {pts[i, 0]:6.0f} {pts[i, 1]:6.0f} {pts[i, 2]:6.0f}{flag}")
                if args.mode == "finger":
                    u, v = hand.xy[INDEX_TIP]
                    # Raw (no palm fallback) depth at the fingertip, so the test measures it honestly
                    z = sample_depth(f.depth, u, v, cam.depth_scale, args.radius, args.method)
                    cv2.circle(view, (int(u), int(v)), args.radius + 6, (0, 255, 255), 2)
            if args.mode == "center":
                u, v = intr.width / 2, intr.height / 2
                z = sample_depth(f.depth, u, v, cam.depth_scale, args.radius, args.method)
                cv2.drawMarker(view, (int(u), int(v)), (0, 255, 255), cv2.MARKER_CROSS, 30, 2)

            if collecting:
                if np.isfinite(z):
                    collecting.append(z)
                if len(collecting) > args.frames:
                    vals = np.array(collecting[1:])
                    rows.append({"known_mm": args.distances[k], "measured_mm": round(float(vals.mean()), 1),
                                 "std_mm": round(float(vals.std()), 2), "n": len(vals),
                                 "error_mm": round(float(vals.mean() - args.distances[k]), 1),
                                 "error_pct": round(float((vals.mean() / args.distances[k] - 1) * 100), 2)})
                    print(f"{args.distances[k]:6.0f} mm -> {vals.mean():7.1f} mm  (std {vals.std():.1f}, n={len(vals)})")
                    collecting = []
                    k += 1
                    if k == len(args.distances):
                        break

            target = args.distances[k]
            status = (f"measuring {len(collecting) - 1}/{args.frames}" if collecting
                      else f"place {'fingertip' if args.mode == 'finger' else 'target'} at {target:.0f} mm -> SPACE")
            head = [f"[{k + 1}/{len(args.distances)}] {status}",
                    f"Z here: {z:6.0f} mm" if np.isfinite(z) else "Z here:  ---",
                    "", "landmark      X      Y      Z  (mm)"]
            draw_panel(view, head + lines + (["* = palm depth used"] if any("*" in s for s in lines) else []))
            depth_small = cv2.resize(colorize_depth(f.depth, cam.depth_scale), (213, 160))
            view[-160:, -213:] = depth_small
            cv2.imshow(window, view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if (key == ord(" ") or args.auto) and not collecting:
                collecting = [float("nan")]   # placeholder: frames are appended after it
            if key == ord("r") and not collecting and rows:
                rows.pop()
                k -= 1
    finally:
        cam.stop()
        cv2.destroyAllWindows()

    if not rows:
        print("No distances measured.")
        return
    err = np.array([r["error_mm"] for r in rows])
    results = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "mode": args.mode, "method": args.method, "radius_px": args.radius,
        "frames_per_distance": args.frames,
        "rows": rows,
        "mean_abs_error_mm": round(float(np.abs(err).mean()), 1),
        "max_abs_error_mm": round(float(np.abs(err).max()), 1),
        "mean_abs_error_pct": round(float(np.mean([abs(r["error_pct"]) for r in rows])), 2),
    }
    print("\n===== Requirement 3 results =====")
    print(f"{'known':>8} {'measured':>9} {'error':>7} {'err%':>6} {'std':>5}")
    for r in rows:
        print(f"{r['known_mm']:8.0f} {r['measured_mm']:9.1f} {r['error_mm']:7.1f} {r['error_pct']:6.2f} {r['std_mm']:5.1f}")
    print(f"mean |error| {results['mean_abs_error_mm']} mm ({results['mean_abs_error_pct']} %), "
          f"max {results['max_abs_error_mm']} mm")

    out_dir = RESULTS_DIR
    out_dir.mkdir(exist_ok=True)
    stem = out_dir / f"req3_{datetime.now():%Y%m%d_%H%M%S}"
    stem.with_suffix(".json").write_text(json.dumps(results, indent=2))
    plot(rows, stem.with_suffix(".png"), f"{args.mode} / {args.method}")
    print(f"Saved {stem}.json and .png")


def plot(rows, path, subtitle):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    known = np.array([r["known_mm"] for r in rows])
    meas = np.array([r["measured_mm"] for r in rows])
    std = np.array([r["std_mm"] for r in rows])
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
    lim = [known.min() * 0.9, known.max() * 1.1]
    a.plot(lim, lim, color="#999", lw=1, label="ideal")
    a.errorbar(known, meas, yerr=std, fmt="o", color="#2a6fdb", label="measured")
    a.set(xlabel="known distance (mm)", ylabel="measured Z (mm)", title="Measured vs known Z")
    a.legend(frameon=False)
    b.axhline(0, color="#999", lw=1)
    b.errorbar(known, meas - known, yerr=std, fmt="o", color="#2a6fdb")
    b.set(xlabel="known distance (mm)", ylabel="error (mm)", title="Error")
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"Requirement 3: depth accuracy ({subtitle})")
    fig.tight_layout()
    fig.savefig(path, dpi=120)


if __name__ == "__main__":
    main()
