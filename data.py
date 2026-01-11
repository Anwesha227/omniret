"""
data.py - Data loading utilities

Bridges VLM2Vec dataset format to our model's expected inputs.
"""

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from datasets import Dataset, concatenate_datasets
from datasets.distributed import split_dataset_by_node
from tqdm import tqdm
from typing import List, Dict, Tuple, Optional, Any

from .distributed import get_rank, get_world_size, is_main_process, barrier, print_main


# =============================================================================
# Dataset Utilities
# =============================================================================

def pad_dataset(dataset: Dataset, world_size: int) -> Tuple[Dataset, int]:
    """
    Pad dataset to be evenly divisible by world_size.
    
    Returns:
        padded_dataset: Dataset with padding
        original_size: Original dataset size (for trimming later)
    """
    original_size = len(dataset)
    
    if original_size % world_size == 0:
        return dataset, original_size
    
    num_to_add = world_size - (original_size % world_size)
    padding_indices = [i % original_size for i in range(num_to_add)]
    padding_data = dataset.select(padding_indices)
    padded_dataset = concatenate_datasets([dataset, padding_data])
    
    return padded_dataset, original_size


def shard_dataset(dataset: Dataset, rank: int, world_size: int) -> Dataset:
    """Shard dataset across distributed processes."""
    if world_size == 1:
        return dataset
    return split_dataset_by_node(dataset, rank=rank, world_size=world_size)


# =============================================================================
# Collator
# =============================================================================

class EvalCollator:
    """
    Collator that extracts text and images from VLM2Vec dataset format.
    
    VLM2Vec format:
        query_text: [[text]]           # Nested list
        query_image: [[{paths, ...}]]  # Nested list of dicts
        cand_text: [text, ...]         # List
        cand_image: [{...}, ...]       # List of dicts
        dataset_infos: {...}           # Metadata
    
    Output:
        texts: [str, ...]
        images_list: [[PIL.Image, ...], None, ...]
        infos: [dict, ...]
    """
    
    def __init__(self, encode_side: str):
        """
        Args:
            encode_side: "qry" for queries, "cand" for candidates
        """
        if encode_side not in ("qry", "cand"):
            raise ValueError(f"encode_side must be 'qry' or 'cand', got {encode_side}")
        self.encode_side = encode_side
    
    def __call__(
        self,
        examples: List[Dict]
    ) -> Tuple[List[str], List[Optional[List[Image.Image]]], List[Dict]]:
        """
        Collate batch of examples.
        
        Returns:
            texts: List of text strings
            images_list: List of image lists (or None)
            infos: List of metadata dicts
        """
        texts = []
        images_list = []
        infos = []
        
        for row in examples:
            # Select query or candidate side
            if self.encode_side == "qry":
                text_data = row["query_text"]
                image_data = row["query_image"]
            else:
                text_data = row["cand_text"]
                image_data = row["cand_image"]
            
            # Extract text (unwrap nested list)
            if isinstance(text_data, list) and len(text_data) == 1:
                text = text_data[0]
            else:
                text = text_data
            
            # Ensure text is string
            if isinstance(text, list):
                text = text[0] if text else ""
            
            # Extract images
            images = None
            if image_data:
                raw_images = image_data[0] if isinstance(image_data, list) else image_data
                
                if raw_images is not None and isinstance(raw_images, dict):
                    images = []
                    paths = raw_images.get("paths", [])
                    
                    for path in paths:
                        if path:
                            try:
                                img = Image.open(path)
                                if img.mode != "RGB":
                                    img = img.convert("RGB")
                                images.append(img)
                            except Exception as e:
                                print(f"Warning: Failed to load {path}: {e}")
                                images.append(None)
                    
                    # If no valid images, set to None
                    if not any(img is not None for img in images):
                        images = None
            
            texts.append(text)
            images_list.append(images)
            infos.append(row["dataset_infos"])
        
        return texts, images_list, infos


# =============================================================================
# Distributed Encoding
# =============================================================================

def encode_dataset(
    model,  # OmniEmbedModel
    dataset: Dataset,
    encode_side: str,
    batch_size: int = 1,
    num_workers: int = 4,
    desc: str = "Encoding",
) -> Tuple[np.ndarray, List[Dict]]:
    """
    Encode dataset with distributed support.
    
    Each rank encodes its shard, then results are gathered.
    
    Args:
        model: OmniEmbedModel instance
        dataset: HuggingFace dataset
        encode_side: "qry" or "cand"
        batch_size: Batch size per GPU
        num_workers: DataLoader workers
        desc: Progress bar description
    
    Returns:
        embeddings: [N, hidden_dim] numpy array
        infos: List of metadata dicts
    """
    import torch.distributed as dist
    
    rank = get_rank()
    world_size = get_world_size()
    
    # Pad and shard dataset
    if world_size > 1:
        padded_dataset, original_size = pad_dataset(dataset, world_size)
        local_dataset = shard_dataset(padded_dataset, rank, world_size)
    else:
        padded_dataset = dataset
        local_dataset = dataset
        original_size = len(dataset)
    
    # Create dataloader
    collator = EvalCollator(encode_side)
    loader = DataLoader(
        local_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collator,
        pin_memory=True,
    )
    
    # Encode local shard
    local_embeds = []
    local_infos = []
    
    pbar = tqdm(loader, desc=f"{desc} (rank {rank})", disable=rank > 0)
    for texts, images_list, infos in pbar:
        embeddings = model.encode(texts, images_list)
        local_embeds.append(embeddings.cpu())
        local_infos.extend(infos)
    
    local_embeds = torch.cat(local_embeds, dim=0)
    
    # Gather across ranks
    if world_size > 1 and dist.is_initialized():
        print_main(f"Gathering {encode_side} embeddings from {world_size} ranks...")
        
        # Gather embeddings
        local_embeds = local_embeds.to(model.device)
        gathered_shape = [len(padded_dataset)] + list(local_embeds.shape[1:])
        gathered_embeds = torch.empty(
            gathered_shape, dtype=local_embeds.dtype, device=model.device
        )
        dist.all_gather_into_tensor(gathered_embeds, local_embeds)
        
        # Gather metadata
        gathered_infos = [None] * world_size
        dist.all_gather_object(gathered_infos, local_infos)
        all_infos = [info for rank_infos in gathered_infos for info in rank_infos]
        
        # Trim padding
        all_embeds = gathered_embeds[:original_size].cpu().float().numpy()
        all_infos = all_infos[:original_size]
    else:
        all_embeds = local_embeds.float().numpy()
        all_infos = local_infos
    
    return all_embeds, all_infos
