#!/bin/bash
#SBATCH --account=scavenger
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH --cpus-per-task=4
#SBATCH --requeue
#SBATCH --output=/fs/nexus-scratch/kakhil/trl_outputs/logs/%x_%j.out
#SBATCH --job-name=v4_write
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --mem=32G
#SBATCH --time=24:00:00

source /fs/nexus-scratch/kakhil/envs/trl/bin/activate
export HF_HOME=/fs/nexus-scratch/kakhil/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TRL_TAG=${TRL_TAG:-_v4}
export TRL_LIMIT=${TRL_LIMIT:-0}
cd /fs/nexus-scratch/kakhil/msml610_trl/class_project/msml610/Fall2026/projects/UmdTask757_MSML610_Fall2026_trl_Project2/cluster

TRL_STAGE=write python v4_build_data.py
python hf_delete.py Akhil-Theerthala/Kuvera-8B-qwen3-v0.2.1
