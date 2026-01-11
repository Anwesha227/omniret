#!/bin/bash
#SBATCH -A bfld-delta-gpu
#SBATCH -p gpuA100x4
#SBATCH --gpus=1                    # Change to 4 for multi-GPU
#SBATCH --ntasks=1                  # Change to 4 for multi-GPU (must match --gpus)
#SBATCH --cpus-per-task=16
#SBATCH --mem=64g
#SBATCH -t 04:00:00
#SBATCH -J omniret
#SBATCH -o /u/abasu2/omniret/logs/%x-%j.out
#SBATCH -e /u/abasu2/omniret/logs/%x-%j.out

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
OMNIRET_ROOT=/u/abasu2/omniret          # Path to omniret repo
PY=/projects/bfln/abasu2/conda_envs/omni_vlm2vec/bin/python

DATA_BASEDIR="/work/nvme/bfln/abasu2/MMEB-V2"
OUT_BASE="/work/nvme/bfln/abasu2/omni_outputs/omni-embed-nemotron-3b"

# Add parent of omniret to Python path so "import omniret" works
export PYTHONPATH="$(dirname $OMNIRET_ROOT):${PYTHONPATH:-}"

# ============================================================================
# Run Evaluation
# ============================================================================
cd "$OMNIRET_ROOT"

# Choose config: visdoc.yaml or image.yaml
CONFIG="configs/visdoc.yaml"
OUTPUT_DIR="${OUT_BASE}/visdoc_${SLURM_JOB_ID}"

mkdir -p "$OUTPUT_DIR"
mkdir -p "${OMNIRET_ROOT}/logs"

NUM_GPUS=${SLURM_GPUS:-1}

if [ "$NUM_GPUS" -eq 1 ]; then
    # Single GPU - direct python
    echo "Running single GPU evaluation"
    $PY -m omniret.evaluate \
        --config "$CONFIG" \
        --output_dir "$OUTPUT_DIR" \
        --data_basedir "$DATA_BASEDIR" \
        --batch_size 1 \
        --skip_existing
else
    # Multi-GPU - use srun
    echo "Running multi-GPU evaluation with $NUM_GPUS GPUs"
    srun $PY -m omniret.evaluate \
        --config "$CONFIG" \
        --output_dir "$OUTPUT_DIR" \
        --data_basedir "$DATA_BASEDIR" \
        --batch_size 1 \
        --skip_existing
fi

echo "Done. Results in: $OUTPUT_DIR"
