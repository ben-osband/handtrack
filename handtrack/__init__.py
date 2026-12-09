"""3D hand interaction on a Jetson Orin Nano with an Orbbec Gemini 2.

Library modules, in pipeline order:
  camera       color + aligned depth frames from the Gemini 2 (Req 1)
  hand_pose    21-keypoint hand detection on the GPU, YOLOv8n-pose (Req 2)
  geometry     pixel + depth -> 3D points in mm, palm frame (Req 3)
  filtering    EMA and One-Euro smoothing (Req 4)
  tracker      per-frame pipeline: detect -> 3D -> filter -> pinch (Req 3-5)
  gestures     pinch detection with hysteresis (Req 5)
  interaction  hand -> scene mapping, grab / move / release (Req 6)
  renderer     OpenGL scene (Req 6-7)
  viz          small OpenCV text-panel helper
  app          the interactive demo: manipulation and assembly tasks (Req 6-8)
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
