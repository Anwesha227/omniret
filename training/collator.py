"""
Omni-Embed data collator and GradCache chunk splitter.

Bridges the VLM2Vec dataset format (query_text, query_image, pos_text, pos_image)
to Omni-Embed's processor pipeline (apply_chat_template → process_mm_info → processor).

Also provides split_omni_embed_inputs() as the split_input_fn for GradCache,
handling the non-batch-aligned pixel_values tensor via image_grid_thw offsets.
"""

from dataclasses import dataclass
from itertools import repeat
from typing import Optional, List, Dict
import logging

import torch
from PIL import Image
import io
from transformers import ProcessorMixin

from src.arguments import DataArguments, ModelArguments, TrainingArguments
from src.utils.basic_utils import print_rank, print_master

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ #
#  GradCache split function
# ------------------------------------------------------------------ #

def split_omni_embed_inputs(model_input: dict, chunk_size: int) -> list:
    """
    Split a batch dict into GradCache chunks for Omni-Embed.

    Compatible with src.grad_cache: called as split_input_fn(model_input, chunk_size).

    model_input has the structure: {'qry': {...}} or {'tgt': {...}}
    where the inner dict contains input_ids, attention_mask, and optionally
    pixel_values + image_grid_thw.

    The tricky part: pixel_values is [total_patches, 1176], NOT batch-aligned.
    We use image_grid_thw [N_images, 3] to figure out which patches belong
    to which sample, then split accordingly.
    """
    assert len(model_input) == 1
    arg_key = list(model_input.keys())[0]
    arg_val = model_input[arg_key]

    batch_size = arg_val["input_ids"].shape[0]
    has_pixels = "pixel_values" in arg_val and arg_val["pixel_values"] is not None

    if not has_pixels:
        # Text-only: simple split on batch dim
        keys = list(arg_val.keys())
        chunked_tensors = []
        for k in keys:
            if isinstance(arg_val[k], torch.Tensor):
                chunked_tensors.append(arg_val[k].split(chunk_size, dim=0))
            else:
                chunked_tensors.append(
                    [arg_val[k][i : i + chunk_size]
                     for i in range(0, len(arg_val[k]), chunk_size)]
                )
        chunked_arg_val = [
            dict(zip(kk, tt))
            for kk, tt in zip(repeat(keys), zip(*chunked_tensors))
        ]
        return [{arg_key: c} for c in chunked_arg_val]

    # --- Multimodal split ---
    # image_grid_thw: [N_images, 3] where each row is (t, h, w) for one image.
    # patches_per_image = t * h * w for each image.
    # We need to know how many images belong to each sample.
    #
    # Approach: count <|vision_start|> tokens per sample in input_ids.
    # The Qwen2.5-VL tokenizer uses token_id for <|vision_start|> to mark image starts.
    # Alternatively, image_grid_thw rows are ordered by sample, one per image.
    #
    # For simplicity and robustness, we split image_grid_thw proportionally.
    # Since Omni-Embed typically has 0 or 1 image per sample, we can count
    # images per sample by checking for vision tokens.

    image_grid_thw = arg_val["image_grid_thw"]  # [N_images, 3]
    pixel_values = arg_val["pixel_values"]  # [total_patches, C]

    # Count images per sample by detecting vision tokens in input_ids.
    # The vision_start token_id varies; we detect via image_grid_thw total count.
    n_images_total = image_grid_thw.shape[0]

    # Heuristic: if batch_size == n_images_total, each sample has exactly 1 image.
    # Otherwise, detect by looking for special tokens.
    input_ids = arg_val["input_ids"]  # [B, seq_len]

    # Count images per sample. We try to find vision_start token.
    # Qwen2.5-VL uses token 151652 for <|vision_start|>.
    VISION_START_ID = 151652
    images_per_sample = (input_ids == VISION_START_ID).sum(dim=1).tolist()  # [B]
    total_detected = sum(images_per_sample)

    if total_detected != n_images_total:
        # Fallback: assume uniform distribution (most common case: 0 or 1 per sample)
        if n_images_total <= batch_size:
            # Assign one image to the first N samples
            images_per_sample = [1] * n_images_total + [0] * (batch_size - n_images_total)
        else:
            # More images than samples — shouldn't happen with single-image data
            logger.warning(
                f"Cannot determine images_per_sample: {n_images_total} images, "
                f"{batch_size} samples. Falling back to simple split."
            )
            # Fall back to simple tensor split
            return _simple_split(arg_key, arg_val, chunk_size)

    # Compute patches per image
    patches_per_image = (
        image_grid_thw[:, 0] * image_grid_thw[:, 1] * image_grid_thw[:, 2]
    ).tolist()

    # Map patches to samples
    img_idx = 0
    patches_per_sample = []
    images_per_sample_list = []
    for n_imgs in images_per_sample:
        n_patches = sum(patches_per_image[img_idx : img_idx + n_imgs])
        patches_per_sample.append(n_patches)
        images_per_sample_list.append(n_imgs)
        img_idx += n_imgs

    # Now split everything into chunks
    num_chunks = (batch_size + chunk_size - 1) // chunk_size
    chunks = []

    sample_offset = 0
    patch_offset = 0
    image_offset = 0

    for chunk_idx in range(num_chunks):
        chunk_end = min(sample_offset + chunk_size, batch_size)
        chunk_bs = chunk_end - sample_offset

        chunk_dict = {
            "input_ids": arg_val["input_ids"][sample_offset:chunk_end],
            "attention_mask": arg_val["attention_mask"][sample_offset:chunk_end],
        }

        # Aggregate patches and images for this chunk
        chunk_n_images = sum(images_per_sample_list[sample_offset:chunk_end])
        chunk_n_patches = sum(patches_per_sample[sample_offset:chunk_end])

        if chunk_n_images > 0:
            chunk_dict["pixel_values"] = pixel_values[
                patch_offset : patch_offset + chunk_n_patches
            ]
            chunk_dict["image_grid_thw"] = image_grid_thw[
                image_offset : image_offset + chunk_n_images
            ]
            patch_offset += chunk_n_patches
            image_offset += chunk_n_images

        chunks.append({arg_key: chunk_dict})
        sample_offset = chunk_end

    return chunks


def _simple_split(arg_key, arg_val, chunk_size):
    """Fallback: split all tensors on dim 0, lists by index."""
    keys = list(arg_val.keys())
    chunked_tensors = []
    for k in keys:
        if isinstance(arg_val[k], torch.Tensor):
            chunked_tensors.append(arg_val[k].split(chunk_size, dim=0))
        else:
            chunked_tensors.append(
                [arg_val[k][i : i + chunk_size]
                 for i in range(0, len(arg_val[k]), chunk_size)]
            )
    chunked_arg_val = [
        dict(zip(kk, tt))
        for kk, tt in zip(repeat(keys), zip(*chunked_tensors))
    ]
    return [{arg_key: c} for c in chunked_arg_val]


# ------------------------------------------------------------------ #
#  Data collator
# ------------------------------------------------------------------ #

@dataclass
class OmniEmbedCollator:
    """
    Collates VLM2Vec-format examples into processor-ready batches for Omni-Embed.

    Each example has: query_text, query_image, pos_text, pos_image
    where *_image is a dict with 'bytes', 'paths', 'resolutions' keys (VLM2Vec format)
    or a PIL Image, or None for text-only.

    Returns: (qry_inputs, pos_inputs) where each is a processor output dict.
    """

    processor: ProcessorMixin
    model_args: ModelArguments
    data_args: DataArguments
    training_args: TrainingArguments

    def __call__(self, examples):
        qry_inputs = self._process_side(examples, "query_text", "query_image")
        pos_inputs = self._process_side(examples, "pos_text", "pos_image")
        return qry_inputs, pos_inputs

    def _process_side(self, examples, text_key, image_key):
        """Build conversation dicts and run through Omni-Embed processor."""
        conversations = []

        for example in examples:
            if example is None or not example:
                # Dummy text-only input for batch padding
                conversations.append(self._make_conversation("  ", None))
                continue

            text = example[text_key]
            raw_image = example[image_key]

            # Handle list-wrapped values
            if isinstance(text, list):
                text = text[0] if text else "  "
            if isinstance(raw_image, list):
                raw_image = raw_image[0] if raw_image else None

            # Resolve image
            image = self._resolve_image(raw_image)
            conversations.append(self._make_conversation(text, image))

        return self._batch_process(conversations)

    def _make_conversation(self, text: str, image: Optional[Image.Image] = None):
        """Build a chat conversation dict for apply_chat_template."""
        content = []
        if image is not None:
            content.append({"type": "image", "image": image})
        content.append({"type": "text", "text": text})
        return [{"role": "user", "content": content}]

    def _resolve_image(self, raw_image) -> Optional[Image.Image]:
        """Convert various image formats to PIL Image."""
        if raw_image is None:
            return None

        # Already a PIL Image
        if isinstance(raw_image, Image.Image):
            return raw_image.convert("RGB")

        # VLM2Vec dict format: {'bytes': [...], 'paths': [...], 'resolutions': [...]}
        if isinstance(raw_image, dict):
            if "bytes" in raw_image and raw_image["bytes"]:
                img_bytes = raw_image["bytes"]
                if isinstance(img_bytes, list):
                    img_bytes = img_bytes[0]
                if img_bytes and img_bytes != b"":
                    return Image.open(io.BytesIO(img_bytes)).convert("RGB")
            if "paths" in raw_image and raw_image["paths"]:
                path = raw_image["paths"]
                if isinstance(path, list):
                    path = path[0]
                if path and path != "":
                    return Image.open(path).convert("RGB")
            return None

        # String path
        if isinstance(raw_image, str) and raw_image:
            return Image.open(raw_image).convert("RGB")

        return None

    def _batch_process(self, conversations: list) -> dict:
        """
        Run conversations through Omni-Embed's processor pipeline:
        apply_chat_template → process_mm_info → processor()
        """
        from qwen_omni_utils import process_mm_info

        # apply_chat_template in batch
        texts = [
            self.processor.apply_chat_template(
                conv, tokenize=False, add_generation_prompt=False
            )
            for conv in conversations
        ]

        # Extract multimodal info (images, videos, audios)
        image_inputs_list, video_inputs_list, audio_inputs_list = [], [], []
        for conv in conversations:
            images, videos, audios = process_mm_info(conv, use_audio_in_video=False)
            image_inputs_list.append(images if images else [])
            video_inputs_list.append(videos if videos else [])
            audio_inputs_list.append(audios if audios else [])

        # Flatten for processor
        all_images = [img for imgs in image_inputs_list for img in imgs] or None
        all_videos = [vid for vids in video_inputs_list for vid in vids] or None
        all_audios = [aud for auds in audio_inputs_list for aud in auds] or None

        # Set pixel limits
        max_len = self.data_args.max_len if self.data_args.max_len and self.data_args.max_len != -1 else None

        processor_kwargs = {
            "text": texts,
            "padding": True,
            "truncation": True if max_len else False,
            "return_tensors": "pt",
        }
        if max_len:
            processor_kwargs["max_length"] = max_len
        if all_images:
            processor_kwargs["images"] = all_images
        if all_videos:
            processor_kwargs["videos"] = all_videos
        if all_audios:
            processor_kwargs["audios"] = all_audios

        inputs = self.processor(**processor_kwargs)
        return dict(inputs)  # Convert from BatchEncoding to plain dict
