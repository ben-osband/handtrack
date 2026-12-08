# Training the hand-pose model on Pitt CRC

The Jetson Orin Nano's 8 GB of shared CPU/GPU memory is not enough to
fine-tune the hand-pose model (the pilot run ran out of memory before the
first batch), so training runs on CRC's GPU cluster. Inference stays on the
Jetson.

What was trained: `yolov8n-pose.pt` (COCO body pose) fine-tuned on the
Ultralytics Hand Keypoints dataset (21 keypoints, 18,776 train / 7,992 val
images) with `train_hand_pose.py`. Result: `models/hand_v8n/` in this repo.

Paths below use `~/workspace/handtrack` on CRC; replace `<pitt-id>` with
your Pitt username.

## 1. Copy the training script to CRC

The Jetson has no GlobalProtect, so it can't reach CRC directly. Copy only
`train_hand_pose.py` via a personal machine (the dataset is downloaded on CRC
in step 4; copying its ~27k small files with scp is very slow):

```bash
# on the personal machine, with GlobalProtect connected
ssh <pitt-id>@h2p.crc.pitt.edu mkdir -p workspace/handtrack
scp train_hand_pose.py <pitt-id>@h2p.crc.pitt.edu:workspace/handtrack/
```

## 2. Install Miniconda on CRC (once)

```bash
ssh <pitt-id>@h2p.crc.pitt.edu

wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh
bash /tmp/miniconda.sh -b -p ~/miniconda3
```

CRC's guidance: use `source activate`, not `conda activate`, and don't run
`conda init`.

## 3. Create the environment (once)

CRC nodes are x86-64, so the Jetson's (ARM64) environment can't be copied;
build a new one. Standard pip PyTorch includes CUDA, so none of the Jetson
version pinning is needed here.

```bash
source ~/miniconda3/bin/activate
conda create -y -n handtrack --override-channels -c conda-forge python=3.10
source activate handtrack
pip install --no-cache-dir ultralytics
```

## 4. Download the dataset and model on the login node (once)

GPU nodes may not have internet access, so fetch everything first:

```bash
cd ~/workspace/handtrack
yolo settings datasets_dir=$HOME/workspace/handtrack/datasets
python -c "from ultralytics.data.utils import check_det_dataset; check_det_dataset('hand-keypoints.yaml')"
python -c "from ultralytics import YOLO; YOLO('yolov8n-pose.pt')"
python -c "from ultralytics.utils.checks import check_font; check_font('Arial.ttf')"
```

## 5. Submit the training job

A batch job keeps running after you log out (an interactive session would
die if SSH dropped). Create `~/workspace/handtrack/train.sbatch`:

```bash
#!/bin/bash
#SBATCH --job-name=hand-pose
#SBATCH --cluster=gpu
#SBATCH --partition=a100,l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=train_%j.log

cd ~/workspace/handtrack
source ~/miniconda3/bin/activate handtrack
nvidia-smi
python train_hand_pose.py --batch 64 --workers 8
```

`--partition=a100,l40s` starts on whichever GPU type frees up first, and a
shorter time limit lets Slurm fit the job into gaps sooner. Add
`#SBATCH --account=<group>` if `sbatch` asks for an account (`crc-usage`
shows it).

```bash
cd ~/workspace/handtrack
sbatch train.sbatch
squeue -M gpu -u <pitt-id>          # PD = waiting for a GPU, R = running
tail -f train_*.log                 # Ctrl-C stops watching, not the job
```

Once epoch progress lines appear, it is safe to log out.

If the job stops early (time limit), change the last line to
`python train_hand_pose.py --resume` and `sbatch` again.

## 6. Bring the results back to the Jetson

Copy the whole run folder CRC → personal machine → Jetson:

```bash
# personal machine, GlobalProtect on
scp -r <pitt-id>@h2p.crc.pitt.edu:workspace/handtrack/runs/pose/hand_v8n .

# personal machine → Jetson
scp -r hand_v8n bosband@<jetson-address>:~/workspace/handtrack/models/
```

`models/hand_v8n/weights/best.pt` is the model used on the Jetson.

## First run (Dec 2026)

- 100 epochs in 1.4 h on an A100-PCIE-40GB (0.9 min/epoch)
- Validation (7,847 images):

| | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Box | 0.979 | 0.983 | 0.987 | 0.893 |
| Pose | 0.936 | 0.903 | 0.912 | 0.765 |

Early stopping did not trigger, so accuracy was still improving slightly at
epoch 100.
