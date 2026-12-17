#!/bin/bash
# Build the job env on node-local /tmp and conda-pack it to scratch.  Submit: sbatch ~/a/c/build_env.sh
#SBATCH --job-name=A000
#SBATCH --partition=sharing
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=d3233,d4042
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH --output=/home/ghosh.anik/a/l/%j.out
set -eo pipefail   # no -u: conda's activate scripts reference unset vars
umask 077
B=/tmp/$USER-abuild-$SLURM_JOB_ID
trap 'rm -rf "$B"' EXIT
export CONDA_PKGS_DIRS=$B/pkgs PIP_CACHE_DIR=$B/pip PYTHONNOUSERSITE=1
source /shared/EL9/explorer/anaconda3/2024.06/etc/profile.d/conda.sh
conda create -y -p "$B/env" -c conda-forge --override-channels python=3.12
conda activate "$B/env"
# driver is CUDA 12.3 -> cu126 wheels; hub<1.0 must be in the same install as transformers
pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu126
pip install transformers==4.57.6 "huggingface_hub<1.0" accelerate safetensors sentencepiece protobuf conda-pack
python -c "import torch, transformers; print(torch.__version__, transformers.__version__); assert torch.cuda.is_available()"
pip freeze > ~/a/c/freeze.txt
conda-pack -p "$B/env" -o "$B/env.tar.gz"
mkdir -p /scratch/ghosh.anik/a
mv "$B/env.tar.gz" /scratch/ghosh.anik/a/env.tar.gz
echo "packed $(du -h /scratch/ghosh.anik/a/env.tar.gz)"
