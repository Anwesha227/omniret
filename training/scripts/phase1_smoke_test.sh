#!/bin/bash
# Phase 1: Single GPU smoke test with image data
# Run from omniret repo root:  bash training/scripts/phase1_smoke_test.sh
#
# Uses just MSCOCO_t2i (1k samples) to verify the full pipeline:
#   dataset loading → collator → processor → forward → loss → backward
#
# What to check: loss should decrease from ~6-7 to ~3-4 in 100 steps.

set -e

OUTPUT_DIR="./output/omni_embed_smoke_test"
mkdir -p ${OUTPUT_DIR}

python -m training.train \
    --model_name nvidia/omni-embed-nemotron-3b \
    --dataset_config training/configs/train_smoke_test.yaml \
    --output_dir ${OUTPUT_DIR} \
    --max_steps 100 \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 1 \
    --learning_rate 5e-5 \
    --lr_scheduler_type linear \
    --warmup_steps 10 \
    --bf16 \
    --gradient_checkpointing true \
    --logging_steps 5 \
    --save_steps 50 \
    --remove_unused_columns False \
    --report_to none \
    --lora \
    --lora_r 16 \
    --lora_alpha 64 \
    --lora_dropout 0.1 \
    --pooling mean \
    --normalize True \
    --temperature 0.02 \
    --max_len 512 \
    --dataloader_num_workers 4 \
    2>&1 | tee ${OUTPUT_DIR}/train.log
