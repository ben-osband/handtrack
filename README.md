# handtrack

Stereo-vision 3D hand interaction on an NVIDIA Jetson Orin Nano with an
Orbbec Gemini 2 RGB-D camera (ECE 1895). Pinch a virtual cube with your
thumb and index finger, move it in 3D, and release it. The demo is to
assemble three cubes onto their targets.

Run everything from the repository root, with the `handtrack` conda env
active:

```bash
./run_demo.sh                                   # the demo (fullscreen, offline)
python -m handtrack.app --sim                   # the demo with a scripted hand, no camera
python verification/req2_keypoints.py           # one requirement test (see below)
python -m pytest                                # unit tests, no camera needed
```

## Layout

```
handtrack/      the library and the app (import as `handtrack.<module>`)
verification/   one test script per proposal requirement; results go to results/
training/       hand-pose model training (runs on the Pitt CRC)
models/         trained models: hand_v2 (in use), hand_v8n (first model)
results/        JSON results of the requirement tests
tests/          unit tests
deploy/         desktop icon and clock boot service for the standalone demo
docs/           report and screenshots
run_demo.sh     standalone launcher (Requirement 8)
```

**`handtrack/`**, in pipeline order:

| Module | Purpose |
|---|---|
| `camera.py` | `RGBDCamera`: 640x480 RGB + depth at 30 fps, hardware depth-to-color alignment |
| `hand_pose.py` | `HandPoseModel`: 21 hand keypoints on the GPU (TensorRT); `detect()` = most confident hand, `detect_all()` = every hand; skeleton drawing; `python -m handtrack.hand_pose --export` builds the TensorRT engine |
| `geometry.py` | Keypoint → 3D (mm): robust "foreground" depth window, deprojection, palm-depth fallback, palm orientation |
| `filtering.py` | Exponential (EMA) filter from the proposal, optional dead zone; One-Euro alternative |
| `gestures.py` | `PinchDetector`: thumb–index 3D distance with hysteresis (enter < 30 mm, exit > 50 mm) |
| `tracker.py` | `HandTracker`: frame → keypoints → 3D → filter → pinch → `HandState` (palm centre, pinch point) |
| `interaction.py` | Hand → scene mapping, grab/move/release state machine, placement on targets (no graphics) |
| `renderer.py` | OpenGL scene (PyOpenGL + GLFW): cubes, targets, shadows and drop lines for depth; blits the HUD overlays |
| `hud.py` | The app's on-screen display (Pillow): side panel with camera view, hand status and checklist; task title and timer bar; guide meters while a cube is held; banners |
| `app.py` | The application. Default: Requirement 7 three-cube assembly; `--task manipulation`: Requirement 6 trials; `--sim`: scripted hand, no camera; `--rotation`: turn a grabbed cube with the palm (optional feature) |
| `viz.py` | Shared OpenCV text-panel helper |

**`verification/`**: each script prints its results and saves them as JSON in `results/`.

| Script | Requirement |
|---|---|
| `req1_acquisition.py` | 1: acquisition FPS and dropped frames |
| `req2_keypoints.py` | 2: live skeleton (up to two hands) + 60 s frame-rate log |
| `req3_depth_accuracy.py` | 3: live landmark XYZ; measured vs tape-measured Z (JSON + plot) |
| `req4_stationary.py` | 4: 10 s stationary hand, peak-to-peak XYZ, offline filter sweep |
| `req5_pinch_trials.py` | 5: prompted pinch/release trials, accuracy, offline threshold sweep |
| `python -m handtrack.app --task manipulation` | 6: repeated grab → move X/Y/Z → place trials |
| `python -m handtrack.app` | 7: three-cube assembly |
| `req8_standalone_check.py` | 8: local files, and logs any network attempt while the app runs |
| `results_summary.py` | Newest result of every test in one table → `results/SUMMARY.md` |

**`training/`**: `train_hand_pose.py` (fine-tunes YOLOv8n-pose), `prepare_freihand.py`
and `prepare_hagrid.py` (convert the v2 datasets), `train_v2.sbatch` (CRC job).
See *Training* below.

## Jetson setup

JetPack 6.2 (L4T R36.4), conda env `handtrack` (Python 3.10). PyTorch 2.8 is
used because newer Jetson builds need cuDSS, which JetPack 6 lacks; it was
built against NumPy 1.x, which in turn needs OpenCV ≤ 4.11.

```bash
sudo apt install nvidia-jetpack
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://pypi.jetson-ai-lab.io/jp6/cu126
pip install "numpy<2" "opencv-python==4.11.0.86" ultralytics
# plus pyorbbecsdk (Orbbec Python SDK)
```

**TensorRT.** JetPack's TensorRT is installed for the system Python 3.10,
which matches the conda env, so it is linked in rather than reinstalled.
`onnx`/`onnxslim` are needed for the export; the `numpy<2` constraint stops
pip from upgrading NumPy underneath PyTorch.

```bash
SP=$(python -c "import site; print(site.getsitepackages()[0])")
for d in tensorrt tensorrt-10.3.0.dist-info tensorrt_dispatch tensorrt_lean; do
  ln -sfn /usr/lib/python3.10/dist-packages/$d $SP/$d
done
echo "numpy<2" > /tmp/np.txt && pip install -c /tmp/np.txt onnx onnxslim PyOpenGL glfw pytest
python -m handtrack.hand_pose --export     # ~8 min; writes models/hand_v2/weights/best.engine
```

The engine is tied to this Jetson's TensorRT version, so it is not committed.
Everything falls back to `best.pt` when the engine is missing.

## Standalone demo (no network, no development computer)

```bash
./run_demo.sh                    # assembly demo, fullscreen; ESC quits
./run_demo.sh --task manipulation
cp deploy/handtrack-demo.desktop ~/Desktop/ && chmod +x ~/Desktop/handtrack-demo.desktop   # optional icon
```

`handtrack/hand_pose.py` sets `YOLO_OFFLINE=1`, so Ultralytics makes no analytics,
update or download requests. To check that the app makes no network calls,
and works with no network at all (no sudo needed):

```bash
unshare -rn python verification/req8_standalone_check.py -- --max-seconds 30
```

For the steadiest 30 FPS the clocks are locked at maximum (the Jetson
otherwise scales its GPU clock down between frames). A boot service does this
automatically; install it once:

```bash
sudo cp deploy/jetson-clocks.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now jetson-clocks.service
```

## Training the hand-pose model (Pitt CRC)

The Jetson's 8 GB of shared memory runs out during training, so the model
was trained on CRC and only inference runs on the Jetson. CRC nodes are
x86-64, so they need their own environment (the Jetson's is ARM64).

**Setup (CRC login node, once).** Copy the `training/` folder to
`~/workspace/handtrack/training/` via a machine with GlobalProtect (keep the
folder: the scripts put `datasets/` and `runs/` next to it, in
`~/workspace/handtrack/`); download the
dataset on CRC rather than copying it (~27k small files).

```bash
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh
bash /tmp/miniconda.sh -b -p ~/miniconda3
source ~/miniconda3/bin/activate          # CRC: use source activate, never conda init
conda create -y -n handtrack --override-channels -c conda-forge python=3.10
source activate handtrack
pip install --no-cache-dir ultralytics

cd ~/workspace/handtrack                  # GPU nodes may lack internet: fetch everything now
yolo settings datasets_dir=$HOME/workspace/handtrack/datasets
python -c "from ultralytics.data.utils import check_det_dataset; check_det_dataset('hand-keypoints.yaml')"
python -c "from ultralytics import YOLO; YOLO('yolov8n-pose.pt')"
python -c "from ultralytics.utils.checks import check_font; check_font('Arial.ttf')"
```

**Train.** A batch job survives logging out. `train.sbatch`:

```bash
#!/bin/bash
#SBATCH --job-name=hand-pose
#SBATCH --cluster=gpu
#SBATCH --partition=a100,l40s      # whichever frees up first
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00            # shorter limit starts sooner
#SBATCH --output=train_%j.log

cd ~/workspace/handtrack
source ~/miniconda3/bin/activate handtrack
python training/train_hand_pose.py --batch 64 --workers 8
```

Submit with `sbatch train.sbatch`, monitor with `squeue -M gpu -u <pitt-id>`
and `tail -f train_*.log`. If it stops early, rerun with
`python training/train_hand_pose.py --resume`. Copy `runs/pose/hand_v8n/` back to
`models/hand_v8n/` on the Jetson (via the personal machine).

**First run (Dec 2026):** 100 epochs in 1.4 h on an A100-40GB. Validation
(7,847 images):

| | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Box | 0.979 | 0.983 | 0.987 | 0.893 |
| Pose | 0.936 | 0.903 | 0.912 | 0.765 |

### Model v2: adding FreiHAND and HaGRID (Dec 2026)

The first model places curled fingers as if they were straight: its dataset
is mostly open palms, sideways hands and thumbs up/down. v2 adds two datasets
with many articulated poses (grasps, pinches, curled fingers):

- **FreiHAND** ([project page](https://lmb.informatik.uni-freiburg.de/projects/freihand/);
  research use only): 32,560 close-up hand poses, two background versions used.
- **HaGRIDv2** ([GitHub](https://github.com/hukenovs/hagrid); CC BY-SA 4.0):
  webcam-style frames of 34 gestures, hands at the same size as in our camera
  frame. `training/prepare_hagrid.py` streams only the images it needs (1,000 train +
  60 val per gesture by default) out of the 128 GB 512 px zip with HTTP range
  requests, so nothing large is downloaded. It resumes if interrupted.

v2 also trains with stronger scale augmentation so that small hands keep their
finger detail.

On the CRC login node, in `~/workspace/handtrack` with the env active
(inside `tmux`, as HaGRID takes 30+ minutes):

```bash
wget -c https://lmb.informatik.uni-freiburg.de/data/freihand/FreiHAND_pub_v2.zip -P datasets/
python training/prepare_freihand.py --zip datasets/FreiHAND_pub_v2.zip --out datasets --check 12
python training/prepare_hagrid.py --out datasets
```

Each script rewrites `datasets/hand-v2.yaml` to list every dataset present.

Then submit `sbatch training/train_v2.sbatch`:

```bash
#!/bin/bash
#SBATCH --job-name=hand-v2
#SBATCH --cluster=gpu
#SBATCH --partition=a100,l40s      # whichever frees up first
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00            # ~115k images x 50 epochs, est. 4-6 h
#SBATCH --output=train_v2_%j.log

cd ~/workspace/handtrack
source ~/miniconda3/bin/activate handtrack
python training/train_hand_pose.py --v2 --batch 64 --workers 8
```

If it stops early, rerun with `python training/train_hand_pose.py --v2 --resume`.
The result is in `runs/pose/hand_v2/`; copy it to `models/hand_v2/` on the Jetson.

**v2 run (Dec 2026):** 50 epochs in 3.3 h on the CRC. Validation now
includes FreiHAND and HaGRID, which are harder than hand-keypoints alone, so
these numbers are not comparable with the first run's:

| | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Box | 0.976 | 0.965 | 0.985 | 0.816 |
| Pose | 0.918 | 0.864 | 0.875 | 0.631 |

On the live camera, v2 follows single bent fingers and pinches that v1
missed. It is the model in use (`handtrack/hand_pose.py`: `MODEL_DIR`); run
`python verification/req2_keypoints.py --weights models/hand_v8n/weights/best.pt`
to compare with v1.
