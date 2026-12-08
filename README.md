# handtrack

Stereo-vision 3D hand interaction on an NVIDIA Jetson Orin Nano with an
Orbbec Gemini 2 RGB-D camera (ECE 1895).

| File | Purpose |
|---|---|
| `camera.py` | `RGBDCamera`: 640x480 RGB + depth at 30 fps, hardware depth-to-color alignment |
| `req1_acquisition.py` | Requirement 1 test: acquisition FPS and dropped frames → `results/` |
| `train_hand_pose.py` | Fine-tunes `yolov8n-pose` for 21 hand keypoints |
| `models/hand_v8n/` | Trained model (`weights/best.pt`) and training curves |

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

## Training the hand-pose model (Pitt CRC)

The Jetson's 8 GB of shared memory runs out during training, so the model
was trained on CRC and only inference runs on the Jetson. CRC nodes are
x86-64, so they need their own environment (the Jetson's is ARM64).

**Setup (CRC login node, once).** Copy `train_hand_pose.py` to
`~/workspace/handtrack/` via a machine with GlobalProtect; download the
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
python train_hand_pose.py --batch 64 --workers 8
```

Submit with `sbatch train.sbatch`, monitor with `squeue -M gpu -u <pitt-id>`
and `tail -f train_*.log`. If it stops early, rerun with
`python train_hand_pose.py --resume`. Copy `runs/pose/hand_v8n/` back to
`models/hand_v8n/` on the Jetson (via the personal machine).

**First run (Dec 2026):** 100 epochs in 1.4 h on an A100-40GB. Validation
(7,847 images):

| | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Box | 0.979 | 0.983 | 0.987 | 0.893 |
| Pose | 0.936 | 0.903 | 0.912 | 0.765 |
