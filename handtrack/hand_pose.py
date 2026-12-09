"""GPU hand-keypoint detection (Requirement 2).

Wraps the fine-tuned YOLOv8n-pose model (21 hand keypoints). detect() keeps
only the most confident hand, since the interaction supports one hand at a
time; detect_all() returns every hand (used by the req2 display).

The TensorRT engine (models/hand_v2/weights/best.engine) is used when it
exists: on the Orin Nano it runs at ~66 FPS vs ~38 FPS for the PyTorch
weights. The engine is specific to this Jetson + TensorRT version, so it is
not committed; build it once with:

    python -m handtrack.hand_pose --export        # ~8 min

Keypoint order (MediaPipe convention, same as the training data):
   0 wrist
   1-4  thumb  (cmc, mcp, ip, tip)
   5-8  index  (mcp, pip, dip, tip)
   9-12 middle (mcp, pip, dip, tip)
  13-16 ring   (mcp, pip, dip, tip)
  17-20 pinky  (mcp, pip, dip, tip)
"""

import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# Standalone operation (Requirement 8): no Ultralytics analytics, update or
# download checks. Set before ultralytics is first imported.
os.environ.setdefault("YOLO_OFFLINE", "1")

MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "hand_v2" / "weights"
ENGINE_IMGSZ = (480, 640)   # (h, w): camera resolution, so no letterbox padding is wasted

# Landmarks named in the proposal
WRIST = 0
THUMB_TIP = 4
INDEX_MCP = 5      # "index joint"
INDEX_TIP = 8
MIDDLE_MCP = 9     # "middle joint"
PINKY_MCP = 17     # "pinky joint"
KEY_LANDMARKS = (WRIST, THUMB_TIP, INDEX_MCP, INDEX_TIP, MIDDLE_MCP, PINKY_MCP)

NAMES = ["wrist",
         "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip",
         "index_mcp", "index_pip", "index_dip", "index_tip",
         "middle_mcp", "middle_pip", "middle_dip", "middle_tip",
         "ring_mcp", "ring_pip", "ring_dip", "ring_tip",
         "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip"]

# Bones for drawing the skeleton, with one color (BGR) per finger.
_FINGERS = [(0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (0, 17, 18, 19, 20)]
_FINGER_COLORS = [(0, 128, 255), (0, 220, 0), (255, 160, 0), (255, 0, 200), (0, 0, 255)]
BONES = [(f[i], f[i + 1], c) for f, c in zip(_FINGERS, _FINGER_COLORS) for i in range(len(f) - 1)]
BONES += [(5, 9, (200, 200, 200)), (9, 13, (200, 200, 200)), (13, 17, (200, 200, 200))]  # palm


@dataclass
class Hand:
    xy: np.ndarray       # (21, 2) float32 pixel coordinates in the color image
    conf: np.ndarray     # (21,) float32 per-keypoint confidence
    box: np.ndarray      # (4,) x1, y1, x2, y2
    score: float         # detection confidence


class HandPoseModel:
    def __init__(self, weights: str | Path | None = None, conf: float = 0.35):
        from ultralytics import YOLO  # imported here so tests that do not need it stay light

        if weights is None:
            engine = MODEL_DIR / "best.engine"
            weights = engine if engine.exists() else MODEL_DIR / "best.pt"
        self.weights = Path(weights).resolve()
        self.is_engine = self.weights.suffix == ".engine"
        self.model = YOLO(str(self.weights), task="pose")
        self.conf = conf
        self.imgsz = ENGINE_IMGSZ if self.is_engine else 640
        self.last_speed_ms: dict = {}

    def warmup(self, n: int = 5):
        blank = np.zeros((ENGINE_IMGSZ[0], ENGINE_IMGSZ[1], 3), np.uint8)
        for _ in range(n):
            self.detect(blank)

    def detect_all(self, bgr: np.ndarray, max_hands: int = 2) -> list[Hand]:
        """Hands in a BGR image, most confident first (at most max_hands)."""
        r = self.model.predict(bgr, imgsz=self.imgsz, conf=self.conf, max_det=max(max_hands, 1),
                               device=0, verbose=False)[0]
        self.last_speed_ms = r.speed
        if len(r.boxes) == 0:
            return []
        xy = r.keypoints.xy.cpu().numpy().astype(np.float32)
        kc = r.keypoints.conf.cpu().numpy().astype(np.float32)
        boxes = r.boxes.xyxy.cpu().numpy()
        scores = r.boxes.conf.cpu().numpy()
        return [Hand(xy=xy[i], conf=kc[i], box=boxes[i], score=float(scores[i]))
                for i in np.argsort(-scores)[:max_hands]]

    def detect(self, bgr: np.ndarray) -> Hand | None:
        """Most confident hand in a BGR image, or None."""
        hands = self.detect_all(bgr, max_hands=1)
        return hands[0] if hands else None


def draw_hand(img: np.ndarray, hand: Hand, kp_conf_min: float = 0.3, label: bool = True):
    """Draw the 21-point skeleton in place. Low-confidence points are hollow."""
    pts = hand.xy.astype(int)
    for a, b, color in BONES:
        if hand.conf[a] >= kp_conf_min and hand.conf[b] >= kp_conf_min:
            cv2.line(img, tuple(pts[a]), tuple(pts[b]), color, 2, cv2.LINE_AA)
    for i, (p, c) in enumerate(zip(pts, hand.conf)):
        r = 5 if i in KEY_LANDMARKS else 3
        if c >= kp_conf_min:   # white with a dark rim: visible on skin and on dark backgrounds
            cv2.circle(img, tuple(p), r + 1, (30, 30, 30), -1, cv2.LINE_AA)
            cv2.circle(img, tuple(p), r, (255, 255, 255), -1, cv2.LINE_AA)
        else:                  # low confidence: hollow ring
            cv2.circle(img, tuple(p), r, (255, 255, 255), 1, cv2.LINE_AA)
    if label:
        x1, y1 = hand.box[:2].astype(int)
        cv2.rectangle(img, tuple(hand.box[:2].astype(int)), tuple(hand.box[2:].astype(int)), (0, 255, 255), 1)
        cv2.putText(img, f"hand {hand.score:.2f}", (x1, max(y1 - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)


def export_engine(weights: Path = MODEL_DIR / "best.pt", imgsz=ENGINE_IMGSZ, name: str = "best.engine"):
    """Build a FP16 TensorRT engine `name` next to `weights` (needs tensorrt, onnx, onnxslim).

    Ultralytics names the engine after the weights file, so for any other
    name the weights are exported from a temporary copy named like the target
    (otherwise exporting best.pt at another size would overwrite best.engine).
    """
    import shutil
    from ultralytics import YOLO
    weights = Path(weights)
    src = weights.with_name(Path(name).stem + ".pt")
    tmp = src != weights
    if tmp:
        shutil.copy(weights, src)
    try:
        out = YOLO(str(src)).export(format="engine", imgsz=imgsz, half=True, device=0, workspace=2,
                                    simplify=True)
    finally:
        if tmp:
            src.unlink(missing_ok=True)
            src.with_suffix(".onnx").unlink(missing_ok=True)
    print("Engine written to", out)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", action="store_true", help="build the TensorRT engine")
    ap.add_argument("--weights", type=Path, default=MODEL_DIR / "best.pt",
                    help="weights to export (engine is written next to them as best.engine)")
    a = ap.parse_args()
    if a.export:
        export_engine(a.weights)
    else:
        ap.print_help()
