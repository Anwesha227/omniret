"""
Omni-Embed trainer — plugs into src.trainer / src.grad_cache infrastructure.

Two classes:
  OmniEmbedTrainer: Basic contrastive trainer (Phase 1-2, no GradCache)
  OmniEmbedGradCacheTrainer: With gradient caching (Phase 3+)

Both follow the same patterns as src.trainer.MMEBTrainer and
GradCacheLateProcessTrainer, so they work with the existing training loop.
"""

import os
import logging
from typing import Optional

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, RandomSampler
from transformers.trainer import Trainer, TRAINING_ARGS_NAME
from transformers.trainer_utils import has_length, seed_worker

from training.model import OmniEmbedModel
from training.collator import split_omni_embed_inputs
from src.loss import SimpleContrastiveLoss, DistributedContrastiveLoss
from src.grad_cache.grad_cache import GradCache
from src.data.collator.train_collator import get_dense_rep
from src.utils.basic_utils import batch_to_device, print_master

logger = logging.getLogger(__name__)


class OmniEmbedTrainer(Trainer):
    """
    Basic contrastive trainer for Omni-Embed (no GradCache).
    Use for Phase 1-2: small batch, single GPU.
    """

    def __init__(self, *args, **kwargs):
        self.model_args = kwargs.pop("model_args", None)
        self.max_length = kwargs.pop("max_length", 512)
        super().__init__(*args, **kwargs)
        self.is_ddp = dist.is_initialized()
        self._dist_loss_scale_factor = dist.get_world_size() if self.is_ddp else 1

    def compute_loss(self, model, inputs, *args, **kwargs):
        qry_inputs, tgt_inputs = inputs
        return model(qry=qry_inputs, tgt=tgt_inputs)

    def get_train_dataloader(self) -> DataLoader:
        """
        Override to skip accelerator.prepare — tuple outputs (qry, tgt) from
        the collator aren't compatible with DataLoaderDispatcher.
        """
        if self.train_dataset is None:
            raise ValueError("Trainer: training requires a train_dataset.")
        train_dataset = self.train_dataset
        data_collator = self.data_collator
        train_dataset = self._remove_unused_columns(train_dataset, description="training")

        dataloader_params = {
            "batch_size": self._train_batch_size,
            "collate_fn": data_collator,
            "num_workers": self.args.dataloader_num_workers,
            "pin_memory": self.args.dataloader_pin_memory,
            "persistent_workers": self.args.dataloader_persistent_workers,
        }

        if not isinstance(train_dataset, torch.utils.data.IterableDataset):
            dataloader_params["sampler"] = self._get_train_sampler()
            dataloader_params["drop_last"] = self.args.dataloader_drop_last
            dataloader_params["worker_init_fn"] = seed_worker
            dataloader_params["prefetch_factor"] = self.args.dataloader_prefetch_factor
        else:
            dataloader_params["sampler"] = None
            dataloader_params["shuffle"] = False
            dataloader_params["drop_last"] = True
            dataloader_params["prefetch_factor"] = None

        return DataLoader(train_dataset, **dataloader_params)

    def _save(self, output_dir: Optional[str] = None, state_dict=None):
        """Save only the LoRA adapter weights."""
        print_master(f"Saving model to {output_dir}")
        os.makedirs(output_dir, exist_ok=True)

        if state_dict is None:
            state_dict = self.model.state_dict()

        # Strip 'encoder.' prefix if present
        prefix = "encoder."
        if all(k.startswith(prefix) for k in state_dict.keys()):
            state_dict = {k[len(prefix):]: v for k, v in state_dict.items()}

        self.model.encoder.save_pretrained(
            output_dir, state_dict=state_dict,
            safe_serialization=self.args.save_safetensors,
        )
        if self.tokenizer is not None:
            self.tokenizer.save_pretrained(output_dir)
        torch.save(self.args, os.path.join(output_dir, TRAINING_ARGS_NAME))

    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        self.model_args.checkpoint_path = resume_from_checkpoint
        logger.info(f"Loading checkpoint from {resume_from_checkpoint}")
        self.model = OmniEmbedModel.load(self.model_args)
        self.model_wrapped = self.model


class OmniEmbedGradCacheTrainer(OmniEmbedTrainer):
    """
    Omni-Embed trainer with GradCache for large effective batch sizes.
    Use for Phase 3+: multi-GPU, batch_size=128/device.

    Reuses src.grad_cache.GradCache with our custom split_omni_embed_inputs
    that handles the non-batch-aligned pixel_values tensor.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        loss_fn_cls = DistributedContrastiveLoss if self.is_ddp else SimpleContrastiveLoss
        loss_fn = loss_fn_cls(temperature=self.model.temperature)

        self.gc = GradCache(
            models=[self.model, self.model],
            chunk_sizes=[self.args.gc_q_chunk_size, self.args.gc_p_chunk_size],
            loss_fn=loss_fn,
            split_input_fn=split_omni_embed_inputs,
            get_rep_fn=get_dense_rep,
            fp16=self.args.fp16,
            scaler=self.scaler if self.args.fp16 else None,
        )

    def training_step(self, model, inputs, *args, **kwargs) -> torch.Tensor:
        model.train()
        queries, targets = inputs

        if hasattr(model, "module"):
            device = model.module.device
        elif hasattr(model, "device"):
            device = model.device
        else:
            device = next(model.parameters()).device

        queries = batch_to_device(queries, device)
        targets = batch_to_device(targets, device)

        _distributed = dist.is_initialized() and dist.get_world_size() > 1
        if _distributed:
            gc_queries, gc_targets = {"qry": queries}, {"tgt": targets}
            self.gc.models = [model, model]
            loss = self.gc(gc_queries, gc_targets, no_sync_except_last=True)
        else:
            loss = model(queries, targets)

        return loss / self._dist_loss_scale_factor
