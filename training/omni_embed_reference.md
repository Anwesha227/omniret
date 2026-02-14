# Omni-Embed Fine-Tuning: Complete Reference

## Project Goal

Fine-tune [nvidia/omni-embed-nemotron-3b](https://huggingface.co/nvidia/omni-embed-nemotron-3b) on the same image + visdoc data that VLM2Vec-V2 uses, adapting the existing `omniret` evaluation repo's infrastructure (GradCache, loss functions, data loaders, argument classes) rather than building a standalone training pipeline.

Omni-Embed was trained on text-text and text-visdoc pairs but never on natural image retrieval tasks (MMEB). This project teaches it to retrieve natural images via contrastive LoRA fine-tuning.

---

## 1. New Files Added to the Codebase

All new code lives in `training/` at the repo root, alongside existing `src/`, `configs/`, and evaluation scripts.

### Repository Layout (after integration)

```
omniret/                          # existing repo root
├── src/                          # EXISTING — untouched
│   ├── arguments.py              # ModelArguments, DataArguments, TrainingArguments
│   ├── model/model.py            # MMEBModel (VLM2Vec model wrapper)
│   ├── trainer.py                # GradCacheLateProcessTrainer
│   ├── grad_cache/grad_cache.py  # GradCache (model-agnostic)
│   ├── loss.py                   # SimpleContrastiveLoss, DistributedContrastiveLoss
│   ├── data/
│   │   ├── collator/train_collator.py  # get_dense_rep, split functions
│   │   └── loader/mixed_dataset.py     # init_mixed_dataset (YAML → IterableDataset)
│   └── utils/basic_utils.py      # print_master, print_rank, find_latest_checkpoint
│
├── training/                     # NEW — all new code
│   ├── __init__.py
│   ├── model.py                  # OmniEmbedModel (260 lines)
│   ├── collator.py               # OmniEmbedCollator + split_omni_embed_inputs (322 lines)
│   ├── trainer.py                # OmniEmbedTrainer + OmniEmbedGradCacheTrainer (156 lines)
│   ├── train.py                  # Entry point (187 lines)
│   ├── configs/
│   │   ├── train_image_visdoc.yaml   # Full training: 20 MMEB + ColPali + VisRAG
│   │   └── train_smoke_test.yaml     # Minimal: MSCOCO_t2i × 1k samples
│   └── scripts/
│       ├── phase1_smoke_test.sh      # Single GPU, 100 steps, verify pipeline
│       ├── train_omni_embed.sh       # Multi-GPU GradCache production run
│       └── slurm_train.sh            # TAMU HPRC SLURM wrapper
│
├── evaluate.py                   # EXISTING
├── evaluate_late.py              # EXISTING
├── indexing.py                   # EXISTING
└── configs/                      # EXISTING eval configs
```

### File-by-File Description

**training/model.py — OmniEmbedModel** (260 lines)
- Wraps `nvidia/omni-embed-nemotron-3b` via `AutoModel` with `trust_remote_code=True`
- Interface: `forward(qry=..., tgt=...)` returns loss (both present) or `{"qry_reps", "tgt_reps"}` (one present) — matches MMEBModel interface
- Regex LoRA targeting: `r"model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"` — avoids applying LoRA to 192 vision/audio encoder modules that share names like `q_proj`
- Mean pooling (not EOS) — matches Omni-Embed's pretrained behavior
- `enable_input_require_grads()` fix for gradient checkpointing + PEFT
- Distributed loss scaling: `loss * world_size` to compensate for DDP gradient averaging
- ~30.97M trainable params (0.654% of 4.73B)

**training/collator.py — OmniEmbedCollator + split function** (322 lines)
- Bridges VLM2Vec format (`query_text`, `query_image`, `pos_text`, `pos_image`) → Omni-Embed processor pipeline
- Pipeline per side: build conversation dicts → `apply_chat_template` → `process_mm_info` → `processor(**kwargs)`
- Handles PIL images, bytes, file paths, and VLM2Vec dict format (`{"bytes": [...], "paths": [...], "resolutions": [...]}`)
- `text_kwargs` nesting for padding/truncation (may need testing — if padding doesn't work, move `padding`/`truncation`/`max_length` to top-level kwargs)
- `split_omni_embed_inputs()` for GradCache: handles non-batch-aligned `pixel_values` by computing patch offsets from `image_grid_thw` (each image's patches = `t * h * w`)

**training/trainer.py — Two trainer classes** (156 lines)
- `OmniEmbedTrainer`: Basic contrastive trainer, extends HF `Trainer`. For smoke tests / single GPU.
- `OmniEmbedGradCacheTrainer`: With gradient caching for large effective batch sizes. For production runs.
- Both override `compute_loss`, `training_step`, `get_train_dataloader`, and `_save`
- Reuses `src.grad_cache.GradCache`, `src.loss.SimpleContrastiveLoss` / `DistributedContrastiveLoss`
- Custom `_save()` strips `encoder.` prefix for clean LoRA-only checkpoints (~120MB each)

**training/train.py — Entry point** (187 lines)
- Imports `ModelArguments`, `DataArguments`, `TrainingArguments` from `src.arguments`
- Overrides `pooling='last'` → `'mean'` for Omni-Embed
- Two dataset modes:
  - `--dataset_config path/to/yaml`: Uses `src.data.loader.mixed_dataset.init_mixed_dataset` for VLM2Vec YAML configs
  - `--dataset_name TIGER-Lab/MMEB-train --subset_name MSCOCO_t2i`: Single HF dataset for testing
- Selects trainer class based on `training_args.grad_cache` flag
- WandB integration, checkpoint resumption via `src.utils.basic_utils.find_latest_checkpoint`

**training/configs/train_image_visdoc.yaml** (174 lines)
- Identical to `train_alltasks.yaml` minus the 3 video datasets
- 20 MMEB image subsets with same weights as VLM2Vec-V2 `train_alltasks.yaml`
- ColPali (weight=10) + VisRAG (weight=12) for visdoc
- `image_dir: vlm2vec_train/MMEB-train/image` — adjust to your data location

**training/configs/train_smoke_test.yaml** (11 lines)
- Just `MSCOCO_t2i` with 1k samples for quick pipeline validation

**training/scripts/phase1_smoke_test.sh** (40 lines)
- Single GPU, batch=4, 100 steps, no GradCache, `--report_to none`
- Uses `train_smoke_test.yaml`
- Expected: loss drops from ~6-7 to ~3-4

**training/scripts/train_omni_embed.sh** (71 lines)
- Production run: multi-GPU torchrun, GradCache q8p8, batch=128/GPU, IB=64
- Uses `train_image_visdoc.yaml`
- 5k steps, warmup 100, lr=5e-5 linear, WandB logging
- Mirrors VLM2Vec-V2's `train_v2-qwen2vl-2B_imageonly.sh` command structure

**training/scripts/slurm_train.sh** (60 lines)
- SBATCH wrapper dispatching to `smoke` or `train` modes
- 4×A100, 256GB, 32 CPUs, 24h wall time

---

## 2. What src/ Code Is Reused (Not Modified)

The training code imports from `src/` without changes:

| Import | From | Used For |
|--------|------|----------|
| `ModelArguments, DataArguments, TrainingArguments` | `src.arguments` | CLI arg parsing (HfArgumentParser) |
| `GradCache` | `src.grad_cache.grad_cache` | Gradient caching (model-agnostic) |
| `SimpleContrastiveLoss, DistributedContrastiveLoss` | `src.loss` | InfoNCE loss functions |
| `get_dense_rep` | `src.data.collator.train_collator` | Extract non-None reps from model output dict |
| `init_mixed_dataset` | `src.data.loader.mixed_dataset` | Load YAML configs → IterableDataset |
| `print_master, print_rank, find_latest_checkpoint` | `src.utils.basic_utils` | Logging + checkpoint management |

Key `src.arguments` fields used:
- `model_args.lora`, `lora_r`, `lora_alpha`, `lora_dropout` — LoRA config
- `model_args.processor_name` — processor path
- `data_args.resize_min_pixels`, `resize_max_pixels` — pixel budgets
- `data_args.subset_name: List[str]` — HF dataset subset selection
- `training_args.grad_cache: bool` — GradCache on/off
- `training_args.gc_q_chunk_size`, `gc_p_chunk_size` — GradCache chunk sizes
- `training_args.homogeneous_batch_size_per_device` — for interleaved sampling

---

## 3. Key Architecture Decisions

**Why mean pooling, not EOS?** Omni-Embed was pretrained with mean pooling. Using EOS pooling would create a train-eval mismatch, degrading quality.

**Why regex LoRA targets?** Omni-Embed's architecture (based on Qwen2.5-Omni) has vision and audio encoders that share module names (`q_proj`, `k_proj`, etc.) with the text model. Without regex targeting, PEFT would apply LoRA to all 192+ modules. The regex `r"model\.layers\.\d+\.(self_attn|mlp)..."` restricts to the 36-layer text transformer only.

**Why split_omni_embed_inputs?** The Qwen2-VL processor outputs `pixel_values` as `[total_patches, 1176]` — a flat tensor across the entire batch, NOT `[batch, patches, dim]`. GradCache needs to split by sample, so we use `image_grid_thw` (which IS batch-aligned) to compute per-sample patch counts and slice accordingly.

**Why not use src/model.py's MMEBModel directly?** MMEBModel wraps `Qwen2-VL` via the VLM2Vec model class. Omni-Embed has a different model class (`NVOmniEmbedModel`) that requires `AutoModel` with `trust_remote_code=True` and a different processor pipeline (`process_mm_info` from `qwen_omni_utils`).

---

## 4. Training Plan

### Phase 1: Smoke Test (15-30 min)

**Goal:** Verify the full pipeline works end-to-end: data loading → collation → processor → forward → loss → backward → checkpoint save.

```bash
# From omniret repo root
bash training/scripts/phase1_smoke_test.sh
```

**Setup:** Single GPU, MSCOCO_t2i (1k samples), batch=4, 100 steps, no GradCache.

**What to check:**
- LoRA parameter count prints: ~30.97M trainable (0.654%), 0 vision, 0 audio
- Loss starts ~6-7 (random for batch=4 → log(4) ≈ 1.39, but with temperature=0.02 it's higher)
- Loss decreases over 100 steps
- Checkpoint saves at step 50 and 100
- No OOM on A100 80GB

**If `text_kwargs` padding fails:** The collator passes `padding`/`truncation`/`max_length` inside `text_kwargs={}`. If you get a shape mismatch on the first batch (sequences have different lengths), try moving them to top-level kwargs instead.

### Phase 2: Full Image+VisDoc Run

**Goal:** Train on the complete MMEB + ColPali + VisRAG dataset with GradCache and multi-GPU.

```bash
# 4 GPUs
bash training/scripts/train_omni_embed.sh 4

# or via SLURM
sbatch training/scripts/slurm_train.sh train
```

**Settings (matching VLM2Vec-V2):**
- Model: `nvidia/omni-embed-nemotron-3b`
- LoRA: r=16, α=64, DoRA, dropout=0.1
- Global batch: 512 (128/GPU × 4 GPUs) — scale up to 1024 with 8 GPUs
- GradCache: q_chunk=8, p_chunk=8
- Homogeneous batch size per device: 64
- LR: 5e-5, linear decay, 100 warmup steps
- Temperature: 0.02
- Max steps: 5000
- Precision: bfloat16

**Data (train_image_visdoc.yaml):**
- 20 MMEB image subsets (~1.15M samples weighted)
- ColPali train set (weight=10)
- VisRAG in-domain (weight=12)
- No video data

**What to monitor (WandB):**
- Loss curve: should steadily decrease
- Learning rate schedule: linear decay from 5e-5
- GPU memory utilization: should stay <75GB with GradCache q8p8

### Phase 3: Evaluation

After training, evaluate on MMEB:

```bash
# Merge LoRA for eval
python -c "
from transformers import AutoModel
from peft import PeftModel
base = AutoModel.from_pretrained('nvidia/omni-embed-nemotron-3b', trust_remote_code=True)
model = PeftModel.from_pretrained(base, './output/OmniEmbed_3B.../checkpoint-5000')
model = model.merge_and_unload()
model.save_pretrained('./output/merged')
"

# Then run existing eval pipeline
python evaluate.py --config configs/your_eval_config.yaml
```

### Phase 4 (Future): Add Video

Use `train_alltasks.yaml` (includes video_caption_300k, video_qa_240k). Requires extending the collator to handle video frames (multiple images per sample). The existing `llavahound_caption` and `llavahound_qa` dataset parsers in `src/data/` handle video frame extraction.

---

## 5. Files Needed for a Fresh Chat Session

### Essential (upload these 12 files):

**Training code (5 files — the new stuff):**
```
training/model.py
training/collator.py
training/trainer.py
training/train.py
training/scripts/phase1_smoke_test.sh
```

**Existing src/ dependencies (7 files — for verifying integration points):**
```
src/arguments.py
src/model/model.py
src/trainer.py
src/data/collator/train_collator.py
src/grad_cache/grad_cache.py
src/loss.py
src/utils/basic_utils.py
```

**Also paste as text in the prompt:**
```bash
# Run this and paste the output:
tree -L 3 --dirsfirst omniret/
```

### Optional (for deeper context):
- `modeling_nv_omni_embed.py` — Omni-Embed's model class (reference only)
- `train_v2-qwen2vl-2B_imageonly.sh` — VLM2Vec-V2's training script (for comparison)
- `train_image_visdoc.yaml` — dataset config
- This reference document

### Prompt template for fresh chat:

> I'm fine-tuning nvidia/omni-embed-nemotron-3b on MMEB image+visdoc data using contrastive LoRA training. The code lives in a `training/` subfolder of my existing `omniret` evaluation repo, reusing `src/` infrastructure (GradCache, loss functions, data loaders, argument classes).
>
> Here are the files: [upload the 12 files above]
> Here's the repo structure: [paste tree output]
>
> [your question/request]

---

## 6. Known Issues & Watchpoints

1. **text_kwargs nesting** (collator.py): The processor's `__call__` may or may not route top-level `padding`/`truncation` to the tokenizer. Currently using `text_kwargs={"padding": True, ...}`. If the first batch crashes with a shape mismatch, move these to top-level kwargs instead.

2. **process_mm_info import**: `from qwen_omni_utils import process_mm_info` — this module ships with the `nvidia/omni-embed-nemotron-3b` model files. Make sure the model is downloaded and the module is importable (it's auto-installed when you load the model with `trust_remote_code=True`).

3. **GradCache pixel_values splitting**: The `split_omni_embed_inputs` function assumes `image_grid_thw` is batch-aligned (one row per image) and uses `t * h * w` to compute patch counts. This should hold for the Qwen2-VL vision encoder, but verify with a debug print if GradCache crashes.

4. **No hard negative mining yet**: The current loss is pure in-batch negatives (InfoNCE). Hard negative mining (e.g., from BM25 or a previous model checkpoint) is a future optimization.

5. **DoRA (use_dora=True)**: Hardcoded to match the existing `src/model/model.py` line 195. DoRA adds ~5% overhead over standard LoRA but tends to train better.

---

## 7. Hyperparameter Summary

| Parameter | Value | Source |
|-----------|-------|--------|
| Base model | nvidia/omni-embed-nemotron-3b | — |
| Trainable params | ~30.97M (0.654%) | LoRA on text model only |
| LoRA rank (r) | 16 | VLM2Vec-V2 |
| LoRA alpha (α) | 64 | VLM2Vec-V2 code default |
| LoRA dropout | 0.1 | VLM2Vec-V2 |
| DoRA | Yes | Existing src/model.py |
| Pooling | Mean | Omni-Embed pretrained |
| Normalize | Yes (L2) | Standard for contrastive |
| Temperature | 0.02 | VLM2Vec-V2 |
| Learning rate | 5e-5 | VLM2Vec-V2 |
| LR schedule | Linear decay | VLM2Vec-V2 |
| Warmup steps | 100 | VLM2Vec-V2 |
| Max steps | 5000 | VLM2Vec-V2 |
| Per-device batch | 128 | VLM2Vec-V2 |
| GradCache q/p chunk | 8 / 8 | VLM2Vec-V2 |
| Precision | bfloat16 | Standard for A100 |
| Gradient checkpointing | Yes | Memory savings |
