#!/bin/bash
# HTCondor wrapper script for DexDICE-Diffusion training
# Arguments: $1=config_path  $2=seed  $3=guidance_scale
set -e

CONFIG=$1
SEED=$2
GUIDANCE_SCALE=$3

# Use NFS-hosted conda env with PyTorch
PYTHON=/mnt/nfs/conda_envs/dexdice_diffusion/bin/python

cd /mnt/nfs/dexdice_rebuttal/DiffusionDICE-Pytorch
export PYTHONPATH=/mnt/nfs/dexdice_rebuttal/DiffusionDICE-Pytorch:${PYTHONPATH:-}

PYTHONPATH=/mnt/nfs/dexdice_rebuttal/DiffusionDICE-Pytorch:${PYTHONPATH:-} $PYTHON main_dex_diffusion_DICE.py \
    --config "$CONFIG" \
    --pid "$SEED" \
    --guidance_scale "$GUIDANCE_SCALE"
