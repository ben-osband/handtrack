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
  python training/train_hand_pose.py --pilot          # 1 epoch, to time training on this machine
  python training/train_hand_pose.py                  # full run (default 100 epochs)
  python training/train_hand_pose.py --resume         # continue an interrupted run

Model v2 (adds FreiHAND's curled fingers, pinches and grasps):
  python training/train_hand_pose.py --v2 --batch 64 --workers 8
  python training/train_hand_pose.py --v2 --resume
  --v2 = yolov8n-pose on datasets/hand-v2.yaml (hand-keypoints + FreiHAND,
  from prepare_freihand.py), 640 px full-frame input as before, 50 epochs,
  name hand_v2, plus two augmentations:
    scale 0.75: images are resized 0.25x-1.75x. Both datasets are 224 px
      hand crops, so with the default 0.5 the smallest training hands are
      still larger than a hand in the 640x480 camera frame (~100-200 px),
      where the first model lost finger detail.
    degrees 30: +-30 deg rotation, for tilted hands.

Defaults suit the Jetson Orin Nano (8 GB memory shared by CPU and GPU).
On an HPC GPU node, raise --batch (e.g. 64) and --workers (e.g. 8).
"""

import argparse
import json
import time
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]   # repo root: runs/ and datasets/ live there
RUNS_DIR = ROOT / "runs" / "pose"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2", action="store_true", help="crop-model preset (see docstring)")
    ap.add_argument("--model", default=None, help="starting weights (default yolov8n-pose.pt)")
    ap.add_argument("--data", default=None, help="dataset YAML (default hand-keypoints.yaml; --v2: datasets/hand-v2.yaml)")
    ap.add_argument("--epochs", type=int, default=None, help="default 100; --v2: 50")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=None, help="default 640")
    ap.add_argument("--scale", type=float, default=None, help="scale augmentation (+-gain); default 0.5; --v2: 0.75")
    ap.add_argument("--degrees", type=float, default=None, help="rotation augmentation; default 0; --v2: 30")
    ap.add_argument("--workers", type=int, default=4, help="data-loading processes")
    ap.add_argument("--device", default="0", help="GPU index, or 'cpu'")
    ap.add_argument("--name", default=None, help="run name (default: pilot / hand_v8n / hand_v2)")
    ap.add_argument("--pilot", action="store_true", help="1 epoch, for timing")
    ap.add_argument("--resume", action="store_true", help="resume the run named --name")
    args = ap.parse_args()

    preset = ({"model": "yolov8n-pose.pt", "data": str(ROOT / "datasets" / "hand-v2.yaml"),
               "epochs": 50, "imgsz": 640, "scale": 0.75, "degrees": 30.0} if args.v2 else
              {"model": "yolov8n-pose.pt", "data": "hand-keypoints.yaml",
               "epochs": 100, "imgsz": 640, "scale": 0.5, "degrees": 0.0})
    for k, v in preset.items():
        if getattr(args, k) is None:
            setattr(args, k, v)

    name = args.name or ("pilot" if args.pilot else ("hand_v2" if args.v2 else "hand_v8n"))

    if args.resume:
        last = RUNS_DIR / name / "weights" / "last.pt"
        YOLO(str(last)).train(resume=True)
        return

    model = YOLO(args.model)
    t0 = time.time()
    model.train(
        data=args.data,
        epochs=1 if args.pilot else args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        workers=args.workers,
        device=args.device,
        project=str(RUNS_DIR),
        name=name,
        exist_ok=args.pilot,   # re-running the pilot overwrites it; real runs get a new folder
        scale=args.scale,
        degrees=args.degrees,
        cache=False,           # caching 18k images in RAM would not fit in 8 GB
        patience=20,           # stop early if validation stops improving for 20 epochs
        plots=True,
    )
    elapsed = time.time() - t0

    save_dir = Path(model.trainer.save_dir)
    summary = {
        "model": args.model,
        "data": args.data,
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
