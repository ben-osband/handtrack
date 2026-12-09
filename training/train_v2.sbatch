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
