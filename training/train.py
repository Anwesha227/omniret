"""
Entry point for Omni-Embed contrastive fine-tuning.

Usage:
  # Phase 1: single GPU, text-only, no GradCache
  python -m training.train \
      --model_name nvidia/omni-embed-nemotron-3b \
      --dataset_name TIGER-Lab/MMEB --subset_name MSCOCO_t2i \
      --output_dir ./output/phase1 --max_steps 100 \
      --per_device_train_batch_size 4 --lora true --pooling mean

  # Phase 3: multi-GPU with GradCache
  torchrun --nproc_per_node=4 -m training.train \
      --model_name nvidia/omni-embed-nemotron-3b \
      --dataset_config training/configs/train_mmeb_image.yaml \
      --output_dir ./output/phase3 --max_steps 5000 \
      --per_device_train_batch_size 128 \
      --grad_cache true --gc_q_chunk_size 8 --gc_p_chunk_size 8 \
      --lora true --pooling mean
"""

import logging
import os
import sys

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s [%(name)s:%(lineno)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

import torch
import wandb
import yaml
from transformers import HfArgumentParser, AutoProcessor

from src.arguments import ModelArguments, DataArguments, TrainingArguments
from src.utils.basic_utils import print_rank, print_master, find_latest_checkpoint
from training.model import OmniEmbedModel
from training.collator import OmniEmbedCollator
from training.trainer import OmniEmbedTrainer, OmniEmbedGradCacheTrainer


def main():
    # torch.distributed.launch compatibility hack
    for arg in sys.argv:
        if arg.startswith("--local-rank="):
            rank = arg.split("=")[1]
            sys.argv.remove(arg)
            sys.argv.append("--local_rank")
            sys.argv.append(rank)

    parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    model_args: ModelArguments
    data_args: DataArguments
    training_args: TrainingArguments

    # ---- Omni-Embed defaults ----
    # Override defaults that differ from VLM2Vec
    if model_args.pooling == "last":
        print_master("Overriding pooling from 'last' to 'mean' for Omni-Embed")
        model_args.pooling = "mean"
    if not model_args.normalize:
        print_master("Enabling normalize for Omni-Embed")
        model_args.normalize = True

    # Debug prints for distributed
    print(f"RANK={os.environ.get('RANK')}, LOCAL_RANK={os.environ.get('LOCAL_RANK')}, "
          f"WORLD_SIZE={os.environ.get('WORLD_SIZE')}")
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        print(f"dist.rank={torch.distributed.get_rank()}, "
              f"dist.world_size={torch.distributed.get_world_size()}")

    # ---- Resume from checkpoint ----
    resume_checkpoint_dir = None
    if training_args.resume_from == "auto":
        resume_checkpoint_dir = find_latest_checkpoint(training_args.output_dir)
        if resume_checkpoint_dir:
            logger.info(f"Resuming from checkpoint: {resume_checkpoint_dir}")
    elif training_args.resume_from and training_args.resume_from.isdigit():
        candidate = os.path.join(training_args.output_dir, f"checkpoint-{training_args.resume_from}")
        if os.path.exists(candidate):
            resume_checkpoint_dir = candidate
            logger.info(f"Resuming from checkpoint: {resume_checkpoint_dir}")
    else:
        logger.info("No checkpoint found. Starting fresh training.")

    # ---- WandB ----
    if "wandb" in training_args.report_to:
        is_main = (
            (torch.distributed.is_initialized() and torch.distributed.get_rank() == 0)
            or not torch.distributed.is_initialized()
        )
        if is_main:
            print_rank("Initializing WandB")
            wandb.init(
                project=training_args.project_name,
                name=training_args.run_name,
                mode="online",
            )
            wandb.config.update(vars(model_args))
            wandb.config.update(vars(data_args))

    # ---- Model ----
    if resume_checkpoint_dir:
        model_args.checkpoint_path = resume_checkpoint_dir
        model = OmniEmbedModel.load(model_args)
    else:
        model = OmniEmbedModel.build(model_args)

    # ---- Processor ----
    processor = AutoProcessor.from_pretrained(
        model_args.processor_name or model_args.model_name,
        trust_remote_code=True,
        min_pixels=data_args.resize_min_pixels,
        max_pixels=data_args.resize_max_pixels,
    )

    # ---- Dataset ----
    if data_args.dataset_config:
        # VLM2Vec mixed dataset from YAML config
        from src.data.loader.mixed_dataset import init_mixed_dataset

        with open(data_args.dataset_config, "r") as f:
            dataset_config = yaml.safe_load(f)
            if data_args.data_basedir:
                for _, task_config in dataset_config.items():
                    image_dir = task_config.get("image_dir")
                    if image_dir and not os.path.isabs(image_dir):
                        task_config["image_dir"] = os.path.join(
                            data_args.data_basedir, image_dir
                        )
        train_dataset = init_mixed_dataset(dataset_config, model_args, data_args, training_args)
    elif data_args.dataset_name:
        # Simple HuggingFace dataset
        from datasets import load_dataset

        ds_kwargs = {"trust_remote_code": True}
        if data_args.subset_name:
            subset = data_args.subset_name
            if isinstance(subset, list):
                subset = subset[0]
            ds_kwargs["name"] = subset
        train_dataset = load_dataset(
            data_args.dataset_name, split=data_args.dataset_split, **ds_kwargs
        )
    else:
        raise ValueError("Must provide either --dataset_config or --dataset_name")

    # ---- Collator ----
    train_collator = OmniEmbedCollator(
        processor=processor,
        model_args=model_args,
        data_args=data_args,
        training_args=training_args,
    )

    # ---- Trainer ----
    trainer_cls = OmniEmbedGradCacheTrainer if training_args.grad_cache else OmniEmbedTrainer
    print_master(f"Using trainer: {trainer_cls.__name__}")

    trainer = trainer_cls(
        model=model,
        processing_class=processor,
        args=training_args,
        model_args=model_args,
        train_dataset=train_dataset,
        data_collator=train_collator,
        max_length=data_args.max_len or 512,
    )

    # For VLM2Vec mixed datasets that need trainer reference
    if hasattr(train_dataset, "trainer"):
        train_dataset.trainer = trainer

    # ---- Train ----
    trainer.train(resume_from_checkpoint=resume_checkpoint_dir)
    trainer.save_model(training_args.output_dir)

    if trainer.is_world_process_zero():
        processor.save_pretrained(training_args.output_dir)


if __name__ == "__main__":
    main()
