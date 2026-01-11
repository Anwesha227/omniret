"""
metrics.py - Evaluation metrics

Computes retrieval metrics: Hit@K, NDCG@K, MRR, MAP, Recall@K
"""

import numpy as np
from typing import List, Dict, Tuple, Any


def compute_hits_at_k(
    predictions: List[str],
    labels: List[str],
    k: int
) -> float:
    """
    Compute Hit@K (Recall@K with single relevance).
    
    Returns 1.0 if any label is in top-K predictions, else 0.0.
    """
    top_k = set(predictions[:k])
    return 1.0 if any(label in top_k for label in labels) else 0.0


def compute_mrr(predictions: List[str], labels: List[str]) -> float:
    """
    Compute Mean Reciprocal Rank.
    
    Returns 1/rank of first correct prediction, or 0 if not found.
    """
    for rank, pred in enumerate(predictions, start=1):
        if pred in labels:
            return 1.0 / rank
    return 0.0


def compute_ndcg_at_k(
    predictions: List[str],
    labels: List[str],
    k: int
) -> float:
    """
    Compute Normalized Discounted Cumulative Gain at K.
    
    NDCG = DCG / IDCG
    DCG = sum(rel_i / log2(i+2)) for i in 0..k-1
    IDCG = ideal DCG (all relevant items at top)
    """
    # DCG
    dcg = 0.0
    for i, pred in enumerate(predictions[:k]):
        if pred in labels:
            dcg += 1.0 / np.log2(i + 2)
    
    # IDCG (ideal: all relevant items at positions 0, 1, 2, ...)
    num_relevant = min(len(labels), k)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(num_relevant))
    
    return dcg / idcg if idcg > 0 else 0.0


def compute_recall_at_k(
    predictions: List[str],
    labels: List[str],
    k: int
) -> float:
    """
    Compute Recall@K.
    
    Returns fraction of relevant items found in top-K.
    """
    if not labels:
        return 0.0
    
    top_k = set(predictions[:k])
    found = sum(1 for label in labels if label in top_k)
    return found / len(labels)


def compute_map(predictions: List[str], labels: List[str]) -> float:
    """
    Compute Mean Average Precision.
    
    AP = (1/R) * sum(P@k * rel(k)) for k where rel(k)=1
    """
    if not labels:
        return 0.0
    
    label_set = set(labels)
    num_relevant = 0
    precision_sum = 0.0
    
    for rank, pred in enumerate(predictions, start=1):
        if pred in label_set:
            num_relevant += 1
            precision_sum += num_relevant / rank
    
    return precision_sum / len(labels) if labels else 0.0


# =============================================================================
# Main Evaluation Function
# =============================================================================

def evaluate_retrieval(
    query_embeds: np.ndarray,
    cand_embeds: np.ndarray,
    cand_names: List[str],
    query_infos: List[Dict[str, Any]],
    eval_type: str = "local",
    k_values: List[int] = [1, 5, 10],
) -> Tuple[Dict[str, float], List[Dict]]:
    """
    Evaluate retrieval performance.
    
    Args:
        query_embeds: [N_queries, dim] query embeddings
        cand_embeds: [N_candidates, dim] candidate embeddings
        cand_names: List of candidate identifiers
        query_infos: List of dicts with "label_name" and "cand_names"
        eval_type: "global" (all queries vs all candidates) or 
                   "local" (each query vs its own candidate set)
        k_values: K values for Hit@K, NDCG@K, Recall@K
    
    Returns:
        scores: Dict of metric_name -> value
        predictions: List of prediction dicts for analysis
    """
    predictions = []
    
    # Build name-to-index mapping for local eval
    cand_name_to_idx = {name: idx for idx, name in enumerate(cand_names)}
    
    if eval_type == "global":
        # All queries against all candidates
        # Compute full similarity matrix
        scores_matrix = np.dot(query_embeds, cand_embeds.T)  # [N_q, N_c]
        ranked_indices = np.argsort(-scores_matrix, axis=1)
        
        for i, info in enumerate(query_infos):
            ranked_cands = [cand_names[idx] for idx in ranked_indices[i]]
            label = info["label_name"]
            labels = label if isinstance(label, list) else [label]
            
            predictions.append({
                "query_idx": i,
                "predictions": ranked_cands,
                "labels": labels,
                "rel_scores": info.get("rel_scores"),
            })
    
    else:  # local
        # Each query against its own candidate set
        for i, info in enumerate(query_infos):
            query_cand_names = info["cand_names"]
            
            # Get indices of this query's candidates
            valid_indices = []
            valid_names = []
            for name in query_cand_names:
                if name in cand_name_to_idx:
                    valid_indices.append(cand_name_to_idx[name])
                    valid_names.append(name)
            
            if not valid_indices:
                continue
            
            # Compute similarities for this query's candidates only
            query_cand_embeds = cand_embeds[valid_indices]
            scores = np.dot(query_embeds[i], query_cand_embeds.T)
            ranked_local = np.argsort(-scores)
            ranked_cands = [valid_names[idx] for idx in ranked_local]
            
            label = info["label_name"]
            labels = label if isinstance(label, list) else [label]
            
            predictions.append({
                "query_idx": i,
                "predictions": ranked_cands,
                "labels": labels,
                "rel_scores": info.get("rel_scores"),
            })
    
    # Compute metrics
    metrics = {}
    
    # Per-query metrics
    all_mrr = []
    all_map = []
    hits_at_k = {k: [] for k in k_values}
    ndcg_at_k = {k: [] for k in k_values}
    recall_at_k = {k: [] for k in k_values}
    
    for pred in predictions:
        preds = pred["predictions"]
        labels = pred["labels"]
        
        all_mrr.append(compute_mrr(preds, labels))
        all_map.append(compute_map(preds, labels))
        
        for k in k_values:
            hits_at_k[k].append(compute_hits_at_k(preds, labels, k))
            ndcg_at_k[k].append(compute_ndcg_at_k(preds, labels, k))
            recall_at_k[k].append(compute_recall_at_k(preds, labels, k))
    
    # Aggregate
    metrics["mrr"] = np.mean(all_mrr)
    metrics["map"] = np.mean(all_map)
    
    for k in k_values:
        metrics[f"hit@{k}"] = np.mean(hits_at_k[k])
        metrics[f"ndcg@{k}"] = np.mean(ndcg_at_k[k])
        metrics[f"recall@{k}"] = np.mean(recall_at_k[k])
    
    metrics["num_queries"] = len(predictions)
    
    return metrics, predictions
