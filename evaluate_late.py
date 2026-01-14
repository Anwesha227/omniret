import argparse
import json
import os
import pickle
import tempfile
import logging
import yaml
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, AutoModel

# VLM2Vec imports
from src.data.eval_dataset.base_eval_dataset import AutoEvalPairDataset, generate_cand_dataset
from src.arguments import ModelArguments, DataArguments

# Suppress audio warnings
class AudioWarningFilter(logging.Filter):
    def filter(self, record):
        return "System prompt modified" not in record.getMessage()

logging.getLogger().addFilter(AudioWarningFilter())


@dataclass
class ModelConfig:
    model_name: str = "nvidia/omni-embed-nemotron-3b"
    max_pixels: int = 256 * 28 * 28
    min_pixels: int = 64 * 14 * 14
    video_max_pixels: int = 64 * 28 * 28
    video_min_pixels: int = 32 * 14 * 14
    max_length: int = 32768


class OmniEmbedTokenModel:
    """Omni-Embed model that returns token-level embeddings."""
    
    def __init__(self, config: ModelConfig, device: torch.device):
        self.config = config
        self.device = device
        
        self.model = AutoModel.from_pretrained(
            config.model_name,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
        ).to(device)
        self.model.eval()
        
        self.processor = AutoProcessor.from_pretrained(
            config.model_name,
            trust_remote_code=True,
        )
        
        # Get embedding dimension from model (same as model.py)
        self.embedding_dim = None
        
        # Try config attributes
        for attr_path in [
            ('hidden_size',),
            ('text_config', 'hidden_size'),
            ('d_model',),
            ('embed_dim',),
        ]:
            obj = self.model.config
            try:
                for attr in attr_path:
                    obj = getattr(obj, attr)
                self.embedding_dim = obj
                break
            except AttributeError:
                continue
        
        # If not found in config, probe the model with a dummy forward pass
        if self.embedding_dim is None:
            print(f"[{device}] Probing model for embedding dimension...")
            with torch.no_grad():
                dummy_conv = [{"role": "user", "content": [{"type": "text", "text": "test"}]}]
                prompt = self.processor.apply_chat_template(dummy_conv, add_generation_prompt=False, tokenize=False)
                inputs = self.processor(text=[prompt], return_tensors="pt", padding=True)
                inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
                outputs = self.model(**inputs, return_dict=True, output_hidden_states=True)
                self.embedding_dim = outputs.hidden_states[-1].shape[-1]
        
        print(f"[{device}] Model loaded: embedding_dim={self.embedding_dim}")
    
    def _build_conversation(self,  text: str,  images: Optional[List[Image.Image]] = None, is_video: bool = False,) -> List[dict]:
        """Build conversation in Omni-Embed format."""
        content = [{"type": "text", "text": text if text else ""}]
        
        if images:
            if is_video:
                # Multiple frames as one video entry
                frame_uris = []
                for img in images:
                    if img is not None:
                        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
                            img.save(f.name)
                            frame_uris.append(f"file://{f.name}")
                if frame_uris:
                    content.append({"type": "video", "video": frame_uris})
            else:
                # Single image or multiple separate images
                for img in images:
                    if img is not None:
                        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
                            img.save(f.name)
                            content.append({"type": "image", "image": f"file://{f.name}"})
        
        return [{"role": "user", "content": content}]
    
    @torch.no_grad()
    def encode_tokens(
        self,
        texts: List[str],
        images_list: Optional[List[Optional[List[Image.Image]]]] = None,
    ) -> List[torch.Tensor]:
        """
        Encode inputs and return token embeddings (not pooled).
        
        Args:
            texts: List of text strings
            images_list: List of image lists (each can be None or [PIL.Image, ...])
                        Multiple images are treated as video frames.
        
        Returns:
            List of tensors, each [num_tokens, dim] (no padding)
        """
        from qwen_omni_utils import process_mm_info
        
        if images_list is None:
            images_list = [None] * len(texts)
        
        all_token_embeds = []
        
        # Process one at a time to get per-sample token embeddings
        for text, images in zip(texts, images_list):
            # Determine if this is video (multiple frames) or image
            is_video = images is not None and len(images) > 1
            
            conv = self._build_conversation(text, images, is_video=is_video)
            conversations = [conv]
            
            # Apply chat template (same as model.py)
            prompts = self.processor.apply_chat_template(
                conversations,
                add_generation_prompt=False,
                tokenize=False,
            )
            if isinstance(prompts, str):
                prompts = [prompts]
            
            # Extract multimodal info (same as model.py)
            audio, mm_images, videos = process_mm_info(conversations, use_audio_in_video=False)
            
            # Determine if we have video content
            has_video = videos is not None and any(v is not None for v in videos) if isinstance(videos, list) else videos is not None
            
            # Process inputs (same as model.py)
            processor_kwargs = dict(
                text=prompts,
                images=mm_images,
                videos=videos,
                audio=audio,
                return_tensors="pt",
                text_kwargs=dict(
                    truncation=True,
                    padding=True,
                    max_length=self.config.max_length,
                ),
                images_kwargs=dict(
                    min_pixels=self.config.min_pixels,
                    max_pixels=self.config.max_pixels,
                ),
            )
            
            # Add video kwargs if we have video content
            if has_video:
                processor_kwargs["videos_kwargs"] = dict(
                    min_pixels=self.config.video_min_pixels,
                    max_pixels=self.config.video_max_pixels,
                )
            
            inputs = self.processor(**processor_kwargs)
            inputs = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
            
            # Forward pass
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                outputs = self.model(**inputs, return_dict=True, output_hidden_states=True)
            
            # Get last hidden state
            hidden = outputs.hidden_states[-1]  # [1, seq_len, dim]
            
            # Remove padding - get actual token count from attention mask
            attn_mask = inputs.get("attention_mask", None)
            if attn_mask is not None:
                seq_len = attn_mask.sum().item()
                token_embeds = hidden[0, :int(seq_len), :]  # [seq_len, dim]
            else:
                token_embeds = hidden[0]  # [seq_len, dim]
            
            # Normalize token embeddings
            token_embeds = F.normalize(token_embeds.float(), p=2, dim=-1)
            
            all_token_embeds.append(token_embeds.cpu().half())  # Store as float16
        
        return all_token_embeds


def maxsim(query_tokens: torch.Tensor, cand_tokens: torch.Tensor) -> float:
    """
    Compute MaxSim score between query and candidate.
    Args:
        query_tokens: [num_q_tokens, dim]
        cand_tokens: [num_c_tokens, dim]
    Returns:
        MaxSim score (float)
    """
    # Compute all pairwise similarities: [num_q_tokens, num_c_tokens]
    sim_matrix = torch.mm(query_tokens.float(), cand_tokens.float().t())
    
    # Max over candidate tokens for each query token, then sum
    max_sims = sim_matrix.max(dim=1).values  # [num_q_tokens]
    
    return max_sims.sum().item()


def maxsim_batched(
    query_tokens: torch.Tensor,
    cand_tokens: torch.Tensor,
    device: torch.device,
) -> float:
    """MaxSim on GPU for speed."""
    q = query_tokens.to(device).float()
    c = cand_tokens.to(device).float()
    sim_matrix = torch.mm(q, c.t())
    return sim_matrix.max(dim=1).values.sum().item()


def compute_late_interaction_scores(
    query_embeds: List[torch.Tensor],
    cand_embeds: List[torch.Tensor],
    device: torch.device,
    batch_size: int = 100,
) -> torch.Tensor:
    """
    Compute MaxSim scores between all queries and candidates.
    
    Args:
        query_embeds: List of [num_tokens, dim] tensors
        cand_embeds: List of [num_tokens, dim] tensors
        device: GPU device for computation
        batch_size: Number of candidates to process at once
    
    Returns:
        scores: [num_queries, num_candidates]
    """
    num_queries = len(query_embeds)
    num_candidates = len(cand_embeds)
    
    scores = torch.zeros(num_queries, num_candidates)
    
    # Process candidates in batches to limit GPU memory
    for q_idx, q_tokens in enumerate(tqdm(query_embeds, desc="Scoring queries")):
        q_gpu = q_tokens.to(device).float()
        
        for c_start in range(0, num_candidates, batch_size):
            c_end = min(c_start + batch_size, num_candidates)
            
            for c_idx in range(c_start, c_end):
                c_tokens = cand_embeds[c_idx].to(device).float()
                sim_matrix = torch.mm(q_gpu, c_tokens.t())
                scores[q_idx, c_idx] = sim_matrix.max(dim=1).values.sum().item()
    
    return scores


def encode_dataset_tokens(
    model: OmniEmbedTokenModel,
    dataset,
    encode_side: str,
    batch_size: int = 1,
    desc: str = "Encoding",
    save_path: Optional[str] = None,
) -> Tuple[List[torch.Tensor], List[dict]]:
    """
    Encode dataset and return token embeddings.
    
    Args:
        model: The embedding model
        dataset: Dataset to encode
        encode_side: "qry" or "cand"
        batch_size: Batch size
        desc: Progress bar description
        save_path: Optional path to save embeddings
    
    Returns:
        token_embeds: List of [num_tokens, dim] tensors
        infos: List of metadata dicts
    """
    # Check if we can load from cache
    if save_path and os.path.exists(save_path):
        print(f"  Loading cached embeddings from {save_path}")
        with open(save_path, 'rb') as f:
            data = pickle.load(f)
        return data['embeddings'], data['infos']
    
    from torch.utils.data import DataLoader
    
    def collate_fn(examples):
        """Collate batch from VLM2Vec dataset format."""
        texts = []
        images_list = []
        infos = []
        
        for row in examples:
            # Select query or candidate side
            if encode_side == "qry":
                text_data = row.get("query_text")
                image_data = row.get("query_image")
            else:
                text_data = row.get("cand_text")
                image_data = row.get("cand_image")
            
            # Extract text (unwrap nested list)
            if isinstance(text_data, list) and len(text_data) == 1:
                text = text_data[0]
            else:
                text = text_data
            
            # Ensure text is string
            if isinstance(text, list):
                text = text[0] if text else ""
            if text is None:
                text = ""
            
            # Extract images
            images = None
            if image_data:
                raw_images = image_data[0] if isinstance(image_data, list) else image_data
                
                if raw_images is not None and isinstance(raw_images, dict):
                    loaded_frames = []
                    paths = raw_images.get("paths", [])
                    
                    for path in paths:
                        if path:
                            try:
                                img = Image.open(path)
                                if img.mode != "RGB":
                                    img = img.convert("RGB")
                                loaded_frames.append(img)
                            except Exception as e:
                                pass  # Skip failed images
                    
                    if loaded_frames:
                        images = loaded_frames
            
            texts.append(text)
            images_list.append(images)
            infos.append(row.get("dataset_infos", {}))
        
        return texts, images_list, infos
    
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
    )
    
    all_embeds = []
    all_infos = []
    
    for batch in tqdm(loader, desc=desc):
        texts, images_list, infos = batch
        token_embeds = model.encode_tokens(texts, images_list)
        all_embeds.extend(token_embeds)
        all_infos.extend(infos)
    
    # Save if requested
    if save_path:
        print(f"  Saving embeddings to {save_path}")
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        with open(save_path, 'wb') as f:
            pickle.dump({'embeddings': all_embeds, 'infos': all_infos}, f)
    
    return all_embeds, all_infos


def evaluate_single_dataset_late(
    model: OmniEmbedTokenModel,
    dataset_name: str,
    dataset_config: dict,
    data_basedir: str,
    output_dir: str,
    device: torch.device,
    batch_size: int = 1,
    score_batch_size: int = 100,
    save_embeddings: bool = False,
    skip_existing: bool = False,
) -> dict:
    """Evaluate a single dataset using late interaction."""
    
    print(f"\n{'='*60}")
    print(f"Dataset: {dataset_name}")
    print(f"{'='*60}")
    
    # Check if already done
    metrics_file = os.path.join(output_dir, f"{dataset_name}_late_metrics.json")
    if skip_existing and os.path.exists(metrics_file):
        print(f"Skipping (cached): {dataset_name}")
        with open(metrics_file) as f:
            metrics = json.load(f)
        for k, v in metrics.items():
            print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
        return metrics
    
    # Prepare data paths
    config = dataset_config.copy()
    if data_basedir:
        for key in ["image_root", "video_root", "frame_root", "data_path"]:
            if key in config and config[key]:
                config[key] = os.path.join(data_basedir, config[key])
    
    # Create VLM2Vec arguments
    model_args = ModelArguments(
        model_name="nvidia/omni-embed-nemotron-3b",
        model_backbone="omni_embed",
    )
    data_args = DataArguments(image_resolution="high")
    
    print("Loading dataset...")
    qry_dataset, corpus = AutoEvalPairDataset.instantiate(
        model_args=model_args,
        data_args=data_args,
        **config
    )
    cand_dataset = generate_cand_dataset(qry_dataset, corpus)
    
    eval_type = config.get("eval_type", "global")
    print(f"  Queries: {len(qry_dataset)}, Candidates: {len(cand_dataset)}")
    print(f"  Eval type: {eval_type}")
    
    # Paths for optional embedding storage
    qry_emb_path = os.path.join(output_dir, f"{dataset_name}_qry_tokens.pkl") if save_embeddings else None
    cand_emb_path = os.path.join(output_dir, f"{dataset_name}_cand_tokens.pkl") if save_embeddings else None
    
    # Encode queries
    print("Encoding queries...")
    query_embeds, query_infos = encode_dataset_tokens(
        model, qry_dataset, "qry", batch_size,
        desc=f"Queries ({dataset_name})",
        save_path=qry_emb_path,
    )
    
    # Encode candidates
    print("Encoding candidates...")
    cand_embeds, cand_infos = encode_dataset_tokens(
        model, cand_dataset, "cand", batch_size,
        desc=f"Candidates ({dataset_name})",
        save_path=cand_emb_path,
    )
    
    # Compute late interaction scores
    print("Computing MaxSim scores...")
    
    if eval_type == "local":
        # Local: each query has its own candidate set
        predictions = compute_local_late_scores(
            query_embeds, query_infos, cand_embeds, cand_infos, device
        )
        
        # Compute metrics from predictions
        print("Computing metrics...")
        metrics = compute_metrics_from_predictions(predictions)
    else:
        # Global: all queries share same candidate pool
        cand_names = [info.get("cand_name", str(i)) for i, info in enumerate(cand_infos)]
        scores = compute_late_interaction_scores(
            query_embeds, cand_embeds, device, score_batch_size
        )
        
        # Compute metrics
        print("Computing metrics...")
        metrics = compute_retrieval_metrics_late(
            scores=scores,
            query_infos=query_infos,
            cand_names=cand_names,
            eval_type=eval_type,
        )
    
    # Save metrics
    with open(metrics_file, "w") as f:
        json.dump(metrics, f, indent=2)
    
    # Print metrics
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    
    return metrics


def compute_retrieval_metrics_late(
    scores: torch.Tensor,
    query_infos: List[dict],
    cand_names: List[str],
    eval_type: str = "global",
) -> dict:
    """
    Compute retrieval metrics from score matrix.
    
    Uses the same logic as metrics.py but adapted for late interaction scores.
    """
    import numpy as np
    
    scores_np = scores.numpy() if isinstance(scores, torch.Tensor) else scores
    
    # Rank candidates by score (descending)
    rankings = np.argsort(-scores_np, axis=1)
    
    # Compute metrics
    all_mrr = []
    all_map = []
    hits_at_k = {1: [], 5: [], 10: []}
    ndcg_at_k = {1: [], 5: [], 10: []}
    recall_at_k = {1: [], 5: [], 10: []}
    
    for q_idx, q_info in enumerate(query_infos):
        # Get ground truth labels (same as metrics.py)
        label = q_info.get("label_name", [])
        if not label:
            continue
        labels = label if isinstance(label, list) else [label]
        label_set = set(labels)
        
        # Get ranked candidate names
        ranked_indices = rankings[q_idx]
        ranked_cands = [cand_names[idx] for idx in ranked_indices if idx < len(cand_names)]
        
        # MRR
        mrr = 0.0
        for rank, cand in enumerate(ranked_cands, start=1):
            if cand in label_set:
                mrr = 1.0 / rank
                break
        all_mrr.append(mrr)
        
        # MAP
        num_relevant = 0
        precision_sum = 0.0
        for rank, cand in enumerate(ranked_cands, start=1):
            if cand in label_set:
                num_relevant += 1
                precision_sum += num_relevant / rank
        all_map.append(precision_sum / len(labels) if labels else 0.0)
        
        # Hit@K, NDCG@K, Recall@K
        for k in [1, 5, 10]:
            top_k = set(ranked_cands[:k])
            
            # Hit@K
            hit = 1.0 if any(l in top_k for l in labels) else 0.0
            hits_at_k[k].append(hit)
            
            # NDCG@K
            dcg = 0.0
            for i, cand in enumerate(ranked_cands[:k]):
                if cand in label_set:
                    dcg += 1.0 / np.log2(i + 2)
            num_rel = min(len(labels), k)
            idcg = sum(1.0 / np.log2(i + 2) for i in range(num_rel))
            ndcg_at_k[k].append(dcg / idcg if idcg > 0 else 0.0)
            
            # Recall@K
            found = sum(1 for l in labels if l in top_k)
            recall_at_k[k].append(found / len(labels) if labels else 0.0)
    
    num_queries = len(all_mrr)
    
    metrics = {
        "mrr": np.mean(all_mrr) if all_mrr else 0.0,
        "map": np.mean(all_map) if all_map else 0.0,
    }
    
    for k in [1, 5, 10]:
        metrics[f"hit@{k}"] = np.mean(hits_at_k[k]) if hits_at_k[k] else 0.0
        metrics[f"ndcg@{k}"] = np.mean(ndcg_at_k[k]) if ndcg_at_k[k] else 0.0
        metrics[f"recall@{k}"] = np.mean(recall_at_k[k]) if recall_at_k[k] else 0.0
    
    metrics["num_queries"] = num_queries
    
    return metrics


def compute_metrics_from_predictions(predictions: List[dict]) -> dict:
    """
    Compute metrics from prediction dicts (for local eval).
    
    Same logic as metrics.py.
    """
    import numpy as np
    
    all_mrr = []
    all_map = []
    hits_at_k = {1: [], 5: [], 10: []}
    ndcg_at_k = {1: [], 5: [], 10: []}
    recall_at_k = {1: [], 5: [], 10: []}
    
    for pred in predictions:
        ranked_cands = pred["predictions"]
        labels = pred["labels"]
        
        if not labels:
            continue
        
        label_set = set(labels)
        
        # MRR
        mrr = 0.0
        for rank, cand in enumerate(ranked_cands, start=1):
            if cand in label_set:
                mrr = 1.0 / rank
                break
        all_mrr.append(mrr)
        
        # MAP
        num_relevant = 0
        precision_sum = 0.0
        for rank, cand in enumerate(ranked_cands, start=1):
            if cand in label_set:
                num_relevant += 1
                precision_sum += num_relevant / rank
        all_map.append(precision_sum / len(labels) if labels else 0.0)
        
        # Hit@K, NDCG@K, Recall@K
        for k in [1, 5, 10]:
            top_k = set(ranked_cands[:k])
            
            # Hit@K
            hit = 1.0 if any(l in top_k for l in labels) else 0.0
            hits_at_k[k].append(hit)
            
            # NDCG@K
            dcg = 0.0
            for i, cand in enumerate(ranked_cands[:k]):
                if cand in label_set:
                    dcg += 1.0 / np.log2(i + 2)
            num_rel = min(len(labels), k)
            idcg = sum(1.0 / np.log2(i + 2) for i in range(num_rel))
            ndcg_at_k[k].append(dcg / idcg if idcg > 0 else 0.0)
            
            # Recall@K
            found = sum(1 for l in labels if l in top_k)
            recall_at_k[k].append(found / len(labels) if labels else 0.0)
    
    num_queries = len(all_mrr)
    
    metrics = {
        "mrr": np.mean(all_mrr) if all_mrr else 0.0,
        "map": np.mean(all_map) if all_map else 0.0,
    }
    
    for k in [1, 5, 10]:
        metrics[f"hit@{k}"] = np.mean(hits_at_k[k]) if hits_at_k[k] else 0.0
        metrics[f"ndcg@{k}"] = np.mean(ndcg_at_k[k]) if ndcg_at_k[k] else 0.0
        metrics[f"recall@{k}"] = np.mean(recall_at_k[k]) if recall_at_k[k] else 0.0
    
    metrics["num_queries"] = num_queries
    
    return metrics


def compute_local_late_scores(
    query_embeds: List[torch.Tensor],
    query_infos: List[dict],
    cand_embeds: List[torch.Tensor],
    cand_infos: List[dict],
    device: torch.device,
) -> List[dict]:
    """
    Compute scores for local evaluation (each query has its own candidates).
    
    Returns:
        predictions: List of dicts with 'predictions' (ranked cand names) and 'labels'
    """
    # Build candidate embedding lookup by name
    cand_name_to_idx = {}
    for idx, info in enumerate(cand_infos):
        cand_name = info.get("cand_name")
        if cand_name:
            cand_name_to_idx[cand_name] = idx
    
    predictions = []
    num_queries = len(query_embeds)
    
    for q_idx, (q_tokens, q_info) in enumerate(tqdm(
        zip(query_embeds, query_infos), 
        total=num_queries,
        desc="Computing local MaxSim"
    )):
        query_cand_names = q_info.get("cand_names", [])
        
        if not query_cand_names:
            continue
        
        # Get valid candidates for this query
        valid_names = []
        valid_indices = []
        for name in query_cand_names:
            if name in cand_name_to_idx:
                valid_names.append(name)
                valid_indices.append(cand_name_to_idx[name])
        
        if not valid_indices:
            continue
        
        # Compute MaxSim scores for each candidate
        q_gpu = q_tokens.to(device).float()
        scores = []
        
        for global_idx in valid_indices:
            c_tokens = cand_embeds[global_idx].to(device).float()
            sim_matrix = torch.mm(q_gpu, c_tokens.t())
            score = sim_matrix.max(dim=1).values.sum().item()
            scores.append(score)
        
        # Rank candidates by score
        ranked_local = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        ranked_cands = [valid_names[i] for i in ranked_local]
        
        # Get labels
        label = q_info.get("label_name", [])
        labels = label if isinstance(label, list) else [label]
        
        predictions.append({
            "predictions": ranked_cands,
            "labels": labels,
        })
    
    return predictions


def main():
    parser = argparse.ArgumentParser(description="Late interaction evaluation (single-GPU)")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--data_basedir", type=str, default="")
    parser.add_argument("--datasets", type=str, nargs="+", default=None)
    parser.add_argument("--model_name", type=str, default="nvidia/omni-embed-nemotron-3b")
    parser.add_argument("--max_pixels", type=int, default=256*28*28)
    parser.add_argument("--min_pixels", type=int, default=64*14*14)
    parser.add_argument("--video_max_pixels", type=int, default=64*28*28)
    parser.add_argument("--video_min_pixels", type=int, default=32*14*14)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--score_batch_size", type=int, default=100)
    parser.add_argument("--save_embeddings", action="store_true", 
                        help="Save token embeddings to disk for faster re-runs")
    parser.add_argument("--skip_existing", action="store_true",
                        help="Skip datasets that already have metrics")
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load config
    with open(args.config) as f:
        config = yaml.safe_load(f)
    
    if args.datasets:
        config = {k: v for k, v in config.items() if k in args.datasets}
    
    print(f"Evaluating {len(config)} dataset(s) with late interaction")
    
    # Load model
    model_config = ModelConfig(
        model_name=args.model_name,
        max_pixels=args.max_pixels,
        min_pixels=args.min_pixels,
        video_max_pixels=args.video_max_pixels,
        video_min_pixels=args.video_min_pixels,
    )
    model = OmniEmbedTokenModel(model_config, device)
    
    # Evaluate each dataset
    all_metrics = {}
    for dataset_name, dataset_config in config.items():
        try:
            metrics = evaluate_single_dataset_late(
                model=model,
                dataset_name=dataset_name,
                dataset_config=dataset_config,
                data_basedir=args.data_basedir,
                output_dir=args.output_dir,
                device=device,
                batch_size=args.batch_size,
                score_batch_size=args.score_batch_size,
                save_embeddings=args.save_embeddings,
                skip_existing=args.skip_existing,
            )
            all_metrics[dataset_name] = metrics
        except Exception as e:
            print(f"ERROR on {dataset_name}: {e}")
            import traceback
            traceback.print_exc()
    
    # Save summary
    summary_file = os.path.join(args.output_dir, "summary_late.json")
    with open(summary_file, "w") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\nSummary saved to: {summary_file}")


if __name__ == "__main__":
    main()