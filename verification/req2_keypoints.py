"""Requirement 2 verification: GPU hand-keypoint detection.

Runs camera -> hand-pose model (GPU) -> skeleton display for a fixed
duration (default 60 s, per the proposal) and reports:
  * software frame rate of the full loop (capture + inference + display)
  * model timing (preprocess / inference / postprocess, from Ultralytics)
  * fraction of frames in which a hand was detected, mean detection score
  * fraction of frames with two hands (all detected hands are drawn)
  * dropped camera frames (gaps in the hardware frame counter)

Success criterion (proposal): hand-keypoint inference at >= 15 FPS.
Keep one hand in view (~30-80 cm from the camera) during the test; a second
hand is detected and drawn too.

Results are printed and saved as JSON in results/.

Usage:
  python verification/req2_keypoints.py                    # 60 s with live view
  python verification/req2_keypoints.py --no-display
  python verification/req2_keypoints.py --weights models/hand_v8n/weights/best.pt   # the v1 model, for comparison
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for `import handtrack`

from handtrack import RESULTS_DIR, ROOT  # noqa: E402
from handtrack.camera import RGBDCamera
from handtrack.hand_pose import HandPoseModel, draw_hand
from req1_acquisition import count_gaps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--weights", default=None, help="default: TensorRT engine if built, else best.pt")
    ap.add_argument("--warmup", type=float, default=2.0)
    args = ap.parse_args()

    model = HandPoseModel(args.weights)
    model.warmup()
    print(f"Model: {model.weights}  (TensorRT: {model.is_engine})  GPU: {torch.cuda.get_device_name(0)}")

    cam = RGBDCamera()
    cam.start()
    t_end = time.monotonic() + args.warmup
    while time.monotonic() < t_end:
        f = cam.read()
        if f is not None:
            model.detect(f.color)

    cap = int(args.duration * cam.fps * 1.5) + 10
    # host_ns, color_idx, detected, score, pre_ms, inf_ms, post_ms, loop_ms, n_hands
    log = np.zeros((cap, 9), dtype=np.float64)
    n = 0
    window = "Req 2: hand keypoints  |  Q/ESC = stop early"
    print(f"Recording for {args.duration:.0f} s ...")
    t0 = time.monotonic_ns()
    t_stop = t0 + int(args.duration * 1e9)
    try:
        while n < cap and time.monotonic_ns() < t_stop:
            t_loop = time.monotonic_ns()
            f = cam.read(timeout_ms=1000)
            if f is None:
                continue
            hands = model.detect_all(f.color, max_hands=2)
            hand = hands[0] if hands else None
            sp = model.last_speed_ms

            if not args.no_display:
                view = f.color
                for h in hands:
                    draw_hand(view, h)
                fps = (n - 1) * 1e9 / (log[n - 1, 0] - log[0, 0]) if n > 2 else 0.0
                cv2.putText(view, f"{fps:5.1f} FPS  infer {sp.get('inference', 0):4.1f} ms  "
                                  f"t={(t_loop - t0) / 1e9:4.1f}s",
                            (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.imshow(window, view)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    print("Stopped early by user.")
                    break

            t = time.monotonic_ns()
            log[n] = (t, f.color_index, hand is not None, hand.score if hand else 0.0,
                      sp.get("preprocess", 0), sp.get("inference", 0), sp.get("postprocess", 0),
                      (t - t_loop) / 1e6, len(hands))
            n += 1
    finally:
        cam.stop()
        cv2.destroyAllWindows()

    if n < 2:
        print("Too few frames.")
        return
    log = log[:n]
    span = (log[-1, 0] - log[0, 0]) / 1e9
    det = log[:, 2] > 0
    model_ms = log[:, 4] + log[:, 5] + log[:, 6]
    results = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "weights": str(model.weights.relative_to(ROOT)),
        "tensorrt": model.is_engine,
        "gpu": torch.cuda.get_device_name(0),
        "display": not args.no_display,
        "duration_s": round(span, 2),
        "frames": n,
        "avg_fps": round((n - 1) / span, 2),
        "dropped_camera_frames": count_gaps(log[:, 1].astype(np.int64)),
        "hand_detected_frac": round(float(det.mean()), 3),
        "two_hands_frac": round(float((log[:, 8] >= 2).mean()), 3),
        "mean_score_when_detected": round(float(log[det, 3].mean()), 3) if det.any() else None,
        "model_ms_mean": round(float(model_ms.mean()), 2),
        "model_ms_p95": round(float(np.percentile(model_ms, 95)), 2),
        "inference_ms_mean": round(float(log[:, 5].mean()), 2),
        "model_only_fps": round(1000.0 / float(model_ms.mean()), 1),
        "loop_ms_mean": round(float(log[:, 7].mean()), 2),
        "requirement_fps_min": 15,
        "pass_fps": bool((n - 1) / span >= 15),
    }
    print("\n===== Requirement 2 results =====")
    for k, v in results.items():
        print(f"{k:26s} {v}")
    out_dir = RESULTS_DIR
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"req2_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
