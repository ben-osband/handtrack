"""Requirement 1 verification: standalone RGB-D acquisition.

Runs the camera subsystem for a fixed duration and reports:
  * average acquisition FPS (host wall clock, and from device timestamps)
  * dropped frames: gaps in each stream's hardware frame counter
  * timeouts: wait_for_frames returned nothing within 1 s
  * worst-case and 99th-percentile interval between frames
  * color/depth timestamp skew (how well the streams are synchronized)
  * processing time of read() after the frame arrives (our overhead)

Results are printed and saved as JSON in results/.

Usage:
  python verification/req1_acquisition.py                  # 60 s with live view
  python verification/req1_acquisition.py --duration 30
  python verification/req1_acquisition.py --no-display     # measure acquisition alone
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


def count_gaps(indices: np.ndarray) -> int:
    """Frames missing between consecutive counters (e.g. 5 -> 8 means 2 dropped)."""
    return int(np.clip(np.diff(indices) - 1, 0, None).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=60.0, help="seconds to record")
    ap.add_argument("--no-display", action="store_true", help="skip the live window")
    ap.add_argument("--warmup", type=float, default=2.0, help="seconds discarded at start")
    args = ap.parse_args()

    cam = RGBDCamera()
    cam.start()
    print("Device:", cam.device_info)
    print("Intrinsics:", cam.intrinsics, " depth_scale:", cam.depth_scale)

    t_end = time.monotonic() + args.warmup
    while time.monotonic() < t_end:
        cam.read()

    # Preallocate logs so recording itself doesn't grow lists every frame.
    cap = int(args.duration * cam.fps * 1.5) + 10
    log = np.zeros((cap, 6), dtype=np.int64)  # host_ns, c_idx, d_idx, c_ts, d_ts, read_ns
    n = 0
    timeouts = 0
    window = "Req 1: RGB-D acquisition  |  Q/ESC = stop early"

    print(f"Recording for {args.duration:.0f} s ...")
    t0 = time.monotonic_ns()
    t_stop = t0 + int(args.duration * 1e9)
    try:
        while n < cap and time.monotonic_ns() < t_stop:
            frames_wait_start = time.monotonic_ns()
            f = cam.read(timeout_ms=1000)
            t = time.monotonic_ns()
            if f is None:
                timeouts += 1
                continue
            log[n] = (t, f.color_index, f.depth_index, f.color_ts_us, f.depth_ts_us, t - frames_wait_start)
            n += 1

            if not args.no_display:
                fps = (n - 1) * 1e9 / (t - log[0, 0]) if n > 1 else 0.0
                view = np.hstack([f.color, colorize_depth(f.depth, cam.depth_scale)])
                cv2.putText(view, f"{fps:5.1f} FPS  t={(t - t0) / 1e9:4.1f}s  frames={n}",
                            (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.imshow(window, view)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    print("Stopped early by user.")
                    break
    finally:
        cam.stop()
        cv2.destroyAllWindows()

    if n < 2:
        print("Too few frames captured to compute statistics.")
        return

    log = log[:n]
    host_s = (log[:, 0] - log[0, 0]) / 1e9
    span = host_s[-1]
    host_dt_ms = np.diff(host_s) * 1e3
    dev_span = (log[-1, 3] - log[0, 3]) / 1e6
    skew_ms = np.abs(log[:, 3] - log[:, 4]) / 1e3

    results = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "device": cam.device_info,
        "config": {
            "color": f"{cam.color_size[0]}x{cam.color_size[1]} RGB @ {cam.fps}",
            "depth": f"{cam.depth_size[0]}x{cam.depth_size[1]} Y16 @ {cam.fps}, HW D2C -> color res",
            "frame_sync": True,
            "display": not args.no_display,
        },
        "intrinsics": vars(cam.intrinsics),
        "depth_scale": cam.depth_scale,
        "duration_s": round(span, 3),
        "frames": n,
        "expected_frames": int(round(span * cam.fps)) + 1,
        "avg_fps_host": round((n - 1) / span, 2),
        "avg_fps_device": round((n - 1) / dev_span, 2) if dev_span > 0 else None,
        "dropped_color": count_gaps(log[:, 1]),
        "dropped_depth": count_gaps(log[:, 2]),
        "timeouts": timeouts,
        "frame_interval_ms_max": round(float(host_dt_ms.max()), 1),
        "frame_interval_ms_p99": round(float(np.percentile(host_dt_ms, 99)), 1),
        "color_depth_skew_ms_mean": round(float(skew_ms.mean()), 2),
        "color_depth_skew_ms_max": round(float(skew_ms.max()), 2),
        # read() time includes waiting for the next frame, so its minimum
        # approximates our pure processing overhead per frame.
        "read_ms_min": round(log[:, 5].min() / 1e6, 2),
        "read_ms_median": round(float(np.median(log[:, 5])) / 1e6, 2),
    }

    print("\n===== Requirement 1 results =====")
    for k, v in results.items():
        print(f"{k:26s} {v}")

    out_dir = RESULTS_DIR
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"req1_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
