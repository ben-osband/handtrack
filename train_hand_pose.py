"""Fine-tune YOLOv8n-pose for 21-keypoint hand pose (Requirement 2).

Starts from yolov8n-pose.pt (COCO body pose, 17 keypoints). The backbone and
neck weights transfer; the pose head is rebuilt for the 21 keypoints declared
in Ultralytics' hand-keypoints.yaml and learned from that dataset
(18,776 train / 7,992 val images, ~370 MB, downloaded on first run into
the Ultralytics datasets_dir).

Keypoint order (MediaPipe convention):
   0 wrist
   1-4  thumb  (cmc, mcp, ip, tip)        -> 4 = thumb tip
   5-8  index  (mcp, pip, dip, tip)       -> 5 = index joint, 8 = index tip
   9-12 middle (mcp, pip, dip, tip)       -> 9 = middle joint
  13-16 ring   (mcp, pip, dip, tip)
  17-20 pinky  (mcp, pip, dip, tip)       -> 17 = pinky joint

Usage:
  python train_hand_pose.py --pilot          # 1 epoch, to time training on this machine
  python train_hand_pose.py                  # full run (default 100 epochs)
  python train_hand_pose.py --resume         # continue an interrupted run

Defaults suit the Jetson Orin Nano (8 GB memory shared by CPU and GPU).
On an HPC GPU node, raise --batch (e.g. 64) and --workers (e.g. 8).
"""

import argparse
import json
import time
from pathlib import Path

from ultralytics import YOLO

RUNS_DIR = Path(__file__).parent / "runs" / "pose"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolov8n-pose.pt", help="starting weights")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--workers", type=int, default=4, help="data-loading processes")
    ap.add_argument("--device", default="0", help="GPU index, or 'cpu'")
    ap.add_argument("--name", default=None, help="run name (default: pilot / hand_v8n)")
    ap.add_argument("--pilot", action="store_true", help="1 epoch, for timing")
    ap.add_argument("--resume", action="store_true", help="resume the run named --name")
    args = ap.parse_args()

    name = args.name or ("pilot" if args.pilot else "hand_v8n")

    if args.resume:
        last = RUNS_DIR / name / "weights" / "last.pt"
        YOLO(str(last)).train(resume=True)
        return

    model = YOLO(args.model)
    t0 = time.time()
    model.train(
        data="hand-keypoints.yaml",
        epochs=1 if args.pilot else args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        workers=args.workers,
        device=args.device,
        project=str(RUNS_DIR),
        name=name,
        exist_ok=args.pilot,   # re-running the pilot overwrites it; real runs get a new folder
        cache=False,           # caching 18k images in RAM would not fit in 8 GB
        patience=20,           # stop early if validation stops improving for 20 epochs
        plots=True,
    )
    elapsed = time.time() - t0

    save_dir = Path(model.trainer.save_dir)
    summary = {
        "model": args.model,
        "epochs_run": model.trainer.epoch + 1,
        "batch": args.batch,
        "imgsz": args.imgsz,
        "workers": args.workers,
        "wall_time_s": round(elapsed),
        "wall_time_per_epoch_min": round(elapsed / (model.trainer.epoch + 1) / 60, 1),
        "best_weights": str(save_dir / "weights" / "best.pt"),
    }
    (save_dir / "timing.json").write_text(json.dumps(summary, indent=2))
    print("\n===== Training summary =====")
    for k, v in summary.items():
        print(f"{k:24s} {v}")
    if args.pilot:
        print(f"\nEstimated full run ({args.epochs} epochs): "
              f"{summary['wall_time_per_epoch_min'] * args.epochs / 60:.1f} h "
              "(includes the dataset download on first run, so slightly pessimistic)")


if __name__ == "__main__":
    main()
