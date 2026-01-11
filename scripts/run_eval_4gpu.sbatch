#!/bin/bash
#SBATCH -A bfld-delta-gpu
#SBATCH -p gpuA100x4
#SBATCH --gpus=4
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=16
#SBATCH --mem=256g
#SBATCH -t 02:00:00
#SBATCH -J omniret_4gpu
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.out

set -euo pipefail

# ============================================================================
# Environment Setup
# ============================================================================
export LD_PRELOAD=""
export PYTORCH_ALLOC_CONF=expandable_segments:True

# Keep HF downloads/cache off $HOME
export HF_HOME=/projects/bfln/abasu2/cache/hf
export HF_HUB_ENABLE_HF_TRANSFER=0

# ============================================================================
# Paths - MODIFY THESE
# ============================================================================
OMNIRET_ROOT=/u/abasu2/omniret
PY=/projects/bfln/abasu2/conda_envs/omni_vlm2vec/bin/python

DATA_BASEDIR="/work/nvme/bfln/abasu2/MMEB-V2"
OUT_BASE="/work/nvme/bfln/abasu2/omni_outputs/omni-embed-nemotron-3b"

# Add parent of omniret to Python path so "import omniret" works
export PYTHONPATH="$(dirname $OMNIRET_ROOT):${PYTHONPATH:-}"

# ============================================================================
# Run Evaluation with 4 GPUs
# ============================================================================
cd "$OMNIRET_ROOT"

CONFIG="configs/visdoc.yaml"
OUTPUT_DIR="${OUT_BASE}/visdoc_4gpu_${SLURM_JOB_ID}"

mkdir -p "$OUTPUT_DIR"
mkdir -p logs

echo "Running 4-GPU evaluation"
echo "SLURM_JOB_ID: $SLURM_JOB_ID"
echo "SLURM_NTASKS: $SLURM_NTASKS"

srun $PY -m omniret.evaluate \
    --config "$CONFIG" \
    --output_dir "$OUTPUT_DIR" \
    --data_basedir "$DATA_BASEDIR" \
    --batch_size 1 \
    --skip_existing

echo "Done. Results in: $OUTPUT_DIR"
