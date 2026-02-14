#!/bin/bash
# Full Omni-Embed training: image + visdoc
# Mirrors VLM2Vec-V2's training setup (minus video).
#
# Run from omniret repo root:
#   bash training/scripts/train_omni_embed.sh
#
# Adjust paths, GPU count, and env vars for your setup.

set -e

# ---- Environment (adjust these) ----
# export LD_LIBRARY_PATH=...
# export HF_DATASETS_CACHE=...
# export HF_HOME=...
# export WANDB_API_KEY=...
# export HUGGING_FACE_HUB_TOKEN=...

NGPUS=${1:-4}
MASTER_PORT=${MASTER_PORT:-2207}

export EXP_NAME=OmniEmbed_3B.image+visdoc.autoresize.lora16.BS$((128*NGPUS)).IB64.GCq8p8.NormTemp002.lr5e5.step5kwarm100.${NGPUS}A100
export EXP_DIR=./output/${EXP_NAME}

export WANDB_NAME=$EXP_NAME
export WANDB_DIR=$EXP_DIR

echo "Experiment: ${EXP_NAME}"
echo "Output dir: ${EXP_DIR}"

mkdir -p ${EXP_DIR}/wandb
rm -rf ${EXP_DIR}/wandb/*

# ---- Launch ----
cmd="CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun \
    --nproc_per_node=${NGPUS} \
    --master_port=${MASTER_PORT} \
    --max_restarts=0 \
    -m training.train \
    --lora \
    --lora_r 16 \
    --lora_alpha 64 \
    --lora_dropout 0.1 \
    --model_name nvidia/omni-embed-nemotron-3b \
    --bf16 \
    --pooling mean \
    --normalize True \
    --temperature 0.02 \
    --dataloader_num_workers 8 \
    --dataset_config training/configs/train_image_visdoc.yaml \
    --run_name ${EXP_NAME} \
    --output_dir ${EXP_DIR} \
    --grad_cache True \
    --per_device_train_batch_size 128 \
    --gc_q_chunk_size 8 \
    --gc_p_chunk_size 8 \
    --homogeneous_batch_size_per_device 64 \
    --lr_scheduler_type linear \
    --learning_rate 5e-5 \
    --max_steps 5000 \
    --warmup_steps 100 \
    --save_steps 50 \
    --logging_steps 1 \
    --save_safetensors True \
    --remove_unused_columns False \
    --resume_from auto \
    --report_to wandb \
    2>&1 | tee ${EXP_DIR}/train.log"

echo $cmd
eval $cmd
