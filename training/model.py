"""
Omni-Embed model wrapper for contrastive training.

Follows the same interface as src.model.model.MMEBModel so it plugs into
the existing GradCache / trainer infrastructure:
  - forward(qry=..., tgt=...) → loss or {"qry_reps", "tgt_reps"}
  - encode_input(input_dict) → embeddings
  - build(model_args) classmethod

Key differences from MMEBModel:
  1. Regex LoRA targeting to avoid vision/audio encoder collision
  2. Mean pooling (not EOS) to match Omni-Embed's pretrained behavior
  3. Loads via AutoModel with trust_remote_code=True
"""

import re
from typing import Dict, Optional
import torch
import torch.distributed as dist
from torch import nn, Tensor
from transformers import AutoModel, AutoConfig
from peft import LoraConfig, get_peft_model, PeftModel

from src.arguments import ModelArguments
from src.utils.basic_utils import print_master, print_rank

# Regex to target ONLY the language model layers, avoiding the 192
# vision/audio encoder modules that share generic names like q_proj.
OMNI_EMBED_LORA_TARGET_REGEX = (
    r"model\.layers\.\d+\."
    r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)"
    r"|mlp\.(gate_proj|up_proj|down_proj))"
)


class OmniEmbedModel(nn.Module):
    """
    Trainable wrapper around Omni-Embed-Nemotron-3B for contrastive learning.

    Interface-compatible with MMEBModel: the existing GradCacheLateProcessTrainer
    calls model(qry=..., tgt=...) and expects either a loss scalar or a dict
    with qry_reps / tgt_reps.
    """

    def __init__(
        self,
        encoder,
        pooling: str = "mean",
        normalize: bool = True,
        temperature: float = 0.02,
    ):
        super().__init__()
        self.config = encoder.config
        self.encoder = encoder
        self.pooling = pooling
        self.normalize = normalize
        self.temperature = temperature
        self.cross_entropy = nn.CrossEntropyLoss(reduction="mean")
        self.is_ddp = dist.is_initialized()
        if self.is_ddp:
            self.process_rank = dist.get_rank()
            self.world_size = dist.get_world_size()

    @property
    def device(self):
        try:
            return next(self.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    # ------------------------------------------------------------------ #
    #  Encoding
    # ------------------------------------------------------------------ #

    def encode_input(self, inputs: Dict[str, Tensor]) -> Tensor:
        """
        Run the encoder and pool to a single vector per sample.

        Accepts the dict produced by the Omni-Embed processor:
          input_ids, attention_mask, pixel_values (optional),
          image_grid_thw (optional), ...
        """
        hidden_states = self.encoder(
            **inputs, return_dict=True, output_hidden_states=True
        )
        hidden_states = hidden_states.hidden_states[-1]  # (B, seq_len, dim)
        pooled = self._pooling(hidden_states, inputs["attention_mask"])
        return pooled

    def _pooling(self, last_hidden_state: Tensor, attention_mask: Tensor) -> Tensor:
        if self.pooling == "mean":
            mask = attention_mask.unsqueeze(-1).float()  # (B, seq, 1)
            summed = (last_hidden_state * mask).sum(dim=1)  # (B, dim)
            counts = mask.sum(dim=1).clamp(min=1e-9)  # (B, 1)
            reps = summed / counts
        elif self.pooling in ("last", "eos"):
            batch_size = last_hidden_state.shape[0]
            left_padding = attention_mask[:, -1].sum() == batch_size
            if left_padding:
                reps = last_hidden_state[:, -1, :]
            else:
                eos_indices = attention_mask.sum(dim=1) - 1
                reps = last_hidden_state[
                    torch.arange(batch_size, device=last_hidden_state.device),
                    eos_indices,
                ]
        else:
            raise ValueError(f"Unknown pooling method: {self.pooling}")

        if self.normalize:
            reps = torch.nn.functional.normalize(reps, p=2, dim=-1)
        return reps

    # ------------------------------------------------------------------ #
    #  Forward — matches MMEBModel interface
    # ------------------------------------------------------------------ #

    def forward(
        self,
        qry: Optional[Dict[str, Tensor]] = None,
        tgt: Optional[Dict[str, Tensor]] = None,
        *args, **kwargs,
    ):
        """
        When called with both qry and tgt: compute contrastive loss.
        When called with only one side (GradCache): return reps dict.
        """
        qry_reps = self.encode_input(qry) if qry else None
        tgt_reps = self.encode_input(tgt) if tgt else None

        # GradCache mode: return reps for external loss computation
        if qry_reps is None or tgt_reps is None:
            return {"qry_reps": qry_reps, "tgt_reps": tgt_reps}

        # Full forward: compute contrastive loss
        if self.is_ddp:
            all_qry_reps = self._dist_gather_tensor(qry_reps)
            all_tgt_reps = self._dist_gather_tensor(tgt_reps)
        else:
            all_qry_reps = qry_reps
            all_tgt_reps = tgt_reps

        scores = torch.matmul(all_qry_reps, all_tgt_reps.T)
        scores = scores / self.temperature
        target = torch.arange(scores.size(0), device=scores.device, dtype=torch.long)
        loss = self.cross_entropy(scores, target)

        # Scale loss to compensate for DDP averaging
        if self.is_ddp:
            loss = loss * self.world_size

        return loss

    def _dist_gather_tensor(self, t: Tensor) -> Tensor:
        t = t.contiguous()
        all_tensors = [torch.empty_like(t) for _ in range(self.world_size)]
        dist.all_gather(all_tensors, t)
        # Preserve gradients for this rank's shard
        all_tensors[self.process_rank] = t
        return torch.cat(all_tensors, dim=0)

    # ------------------------------------------------------------------ #
    #  Build / Load
    # ------------------------------------------------------------------ #

    @classmethod
    def build(cls, model_args: ModelArguments, **kwargs):
        """Load Omni-Embed and optionally wrap with LoRA."""
        config = AutoConfig.from_pretrained(
            model_args.model_name, trust_remote_code=True
        )
        config.use_cache = False

        print_master(f"Loading Omni-Embed from {model_args.model_name}")
        base_model = AutoModel.from_pretrained(
            model_args.model_name,
            config=config,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
            trust_remote_code=True,
            low_cpu_mem_usage=True,
        )

        if model_args.lora:
            # Use regex targeting to hit only language model layers,
            # avoiding the 192 vision/audio encoder modules.
            lora_config = LoraConfig(
                r=model_args.lora_r,
                lora_alpha=model_args.lora_alpha,
                target_modules=OMNI_EMBED_LORA_TARGET_REGEX,
                lora_dropout=model_args.lora_dropout,
                init_lora_weights="gaussian",
                use_dora=True,
                inference_mode=False,
            )
            base_model = get_peft_model(base_model, lora_config)
            print_master(f"LoRA applied: {base_model.print_trainable_parameters()}")

        model = cls(
            encoder=base_model,
            pooling=model_args.pooling,
            normalize=model_args.normalize,
            temperature=model_args.temperature,
        )
        return model

    @classmethod
    def load(cls, model_args: ModelArguments, **kwargs):
        """Load from a LoRA checkpoint."""
        config = AutoConfig.from_pretrained(
            model_args.model_name, trust_remote_code=True
        )
        config.use_cache = False

        base_model = AutoModel.from_pretrained(
            model_args.model_name,
            config=config,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
            trust_remote_code=True,
            low_cpu_mem_usage=True,
        )

        checkpoint_path = model_args.checkpoint_path
        if checkpoint_path:
            print_master(f"Loading LoRA checkpoint from {checkpoint_path}")
            base_model = PeftModel.from_pretrained(
                base_model, checkpoint_path, is_trainable=True
            )
        elif model_args.lora:
            lora_config = LoraConfig(
                r=model_args.lora_r,
                lora_alpha=model_args.lora_alpha,
                target_modules=OMNI_EMBED_LORA_TARGET_REGEX,
                lora_dropout=model_args.lora_dropout,
                init_lora_weights="gaussian",
                use_dora=True,
                inference_mode=False,
            )
            base_model = get_peft_model(base_model, lora_config)

        model = cls(
            encoder=base_model,
            pooling=model_args.pooling,
            normalize=model_args.normalize,
            temperature=model_args.temperature,
        )
        return model

    def save(self, output_dir: str):
        self.encoder.save_pretrained(output_dir)

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        self.encoder.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs=gradient_checkpointing_kwargs
        )
        # Critical fix: PEFT + gradient checkpointing requires this
        # because the frozen embedding layer drops requires_grad.
        if hasattr(self.encoder, "enable_input_require_grads"):
            self.encoder.enable_input_require_grads()
