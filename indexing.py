"""
indexing.py - Vector indexing and search

Supports multiple backends:
- numpy: Brute-force exact search (default, no dependencies)
- hnswlib: Fast approximate nearest neighbor search
- faiss: Facebook's similarity search library

Usage:
    # Brute-force (exact)
    index = NumpyIndex(dim=2048)
    index.add(embeddings, ids)
    results = index.search(queries, k=10)
    
    # HNSWlib (approximate, fast)
    index = HNSWIndex(dim=2048, max_elements=100000)
    index.add(embeddings, ids)
    results = index.search(queries, k=10)
    
    # Factory with explicit backend
    index = create_index(backend="hnswlib", dim=2048, max_elements=100000)
    
Note: Get embedding dimension from model.embedding_dim, don't hardcode.
"""

import numpy as np
from typing import List, Tuple, Optional, Union, Literal
from abc import ABC, abstractmethod


class BaseIndex(ABC):
    """Abstract base class for vector indices."""
    
    @abstractmethod
    def add(self, embeddings: np.ndarray, ids: Optional[List[str]] = None):
        """Add embeddings to the index."""
        pass
    
    @abstractmethod
    def search(self, queries: np.ndarray, k: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        """
        Search for nearest neighbors.
        
        Args:
            queries: [N, dim] query embeddings
            k: Number of neighbors to return
        
        Returns:
            indices: [N, k] indices of nearest neighbors
            distances: [N, k] distances (or similarities)
        """
        pass
    
    @abstractmethod
    def __len__(self) -> int:
        """Return number of indexed vectors."""
        pass
    
    def get_ids(self, indices: np.ndarray) -> List[List[str]]:
        """Convert internal indices to string IDs."""
        if self._ids is None:
            return indices.tolist()
        return [[self._ids[i] for i in row] for row in indices]


# =============================================================================
# Numpy Brute-Force Index (Exact Search)
# =============================================================================

class NumpyIndex(BaseIndex):
    """
    Brute-force exact nearest neighbor search using numpy.
    
    Pros: No dependencies, exact results
    Cons: O(N*D) per query, slow for large datasets
    
    Best for: Small datasets (<100K vectors) or when exact results required
    """
    
    def __init__(self, dim: int, metric: str = "cosine"):
        """
        Args:
            dim: Embedding dimension
            metric: "cosine" or "l2"
        """
        self.dim = dim
        self.metric = metric
        self._embeddings = None
        self._ids = None
    
    def add(self, embeddings: np.ndarray, ids: Optional[List[str]] = None):
        """Add embeddings to index."""
        embeddings = np.asarray(embeddings, dtype=np.float32)
        
        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)
        
        assert embeddings.shape[1] == self.dim, \
            f"Dimension mismatch: expected {self.dim}, got {embeddings.shape[1]}"
        
        # Normalize for cosine similarity
        if self.metric == "cosine":
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            embeddings = embeddings / np.maximum(norms, 1e-8)
        
        if self._embeddings is None:
            self._embeddings = embeddings
            self._ids = ids
        else:
            self._embeddings = np.vstack([self._embeddings, embeddings])
            if ids is not None:
                self._ids = (self._ids or []) + ids
    
    def search(self, queries: np.ndarray, k: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        """Search for k nearest neighbors."""
        queries = np.asarray(queries, dtype=np.float32)
        
        if queries.ndim == 1:
            queries = queries.reshape(1, -1)
        
        # Normalize queries for cosine
        if self.metric == "cosine":
            norms = np.linalg.norm(queries, axis=1, keepdims=True)
            queries = queries / np.maximum(norms, 1e-8)
        
        # Compute similarities/distances
        if self.metric == "cosine":
            # Cosine similarity (higher = more similar)
            scores = np.dot(queries, self._embeddings.T)
            # Sort descending
            indices = np.argsort(-scores, axis=1)[:, :k]
            distances = np.take_along_axis(scores, indices, axis=1)
        else:
            # L2 distance (lower = more similar)
            # ||a - b||^2 = ||a||^2 + ||b||^2 - 2*a.b
            q_sq = np.sum(queries ** 2, axis=1, keepdims=True)
            e_sq = np.sum(self._embeddings ** 2, axis=1)
            distances = q_sq + e_sq - 2 * np.dot(queries, self._embeddings.T)
            distances = np.sqrt(np.maximum(distances, 0))
            # Sort ascending
            indices = np.argsort(distances, axis=1)[:, :k]
            distances = np.take_along_axis(distances, indices, axis=1)
        
        return indices, distances
    
    def __len__(self) -> int:
        return 0 if self._embeddings is None else len(self._embeddings)
    
    def save(self, path: str):
        """Save index to file."""
        np.savez(path, embeddings=self._embeddings, ids=np.array(self._ids or []))
    
    def load(self, path: str):
        """Load index from file."""
        data = np.load(path, allow_pickle=True)
        self._embeddings = data["embeddings"]
        ids = data["ids"]
        self._ids = ids.tolist() if len(ids) > 0 else None


# =============================================================================
# HNSWlib Index (Approximate Search)
# =============================================================================

class HNSWIndex(BaseIndex):
    """
    Approximate nearest neighbor search using HNSWlib.
    
    Pros: Fast O(log N) search, good recall
    Cons: Requires hnswlib package, approximate results
    
    Best for: Large datasets (>100K vectors) where speed matters
    
    Install: pip install hnswlib
    """
    
    def __init__(
        self,
        dim: int,
        max_elements: int = 100000,
        metric: str = "cosine",
        ef_construction: int = 200,
        M: int = 16,
    ):
        """
        Args:
            dim: Embedding dimension
            max_elements: Maximum number of elements (pre-allocated)
            metric: "cosine", "l2", or "ip" (inner product)
            ef_construction: Controls index quality (higher = better but slower)
            M: Number of connections per layer (higher = better but more memory)
        """
        try:
            import hnswlib
        except ImportError:
            raise ImportError(
                "hnswlib not installed. Install with: pip install hnswlib"
            )
        
        self.dim = dim
        self.max_elements = max_elements
        self._ids = None
        self._id_to_idx = {}
        self._next_idx = 0
        
        # Map metric names
        metric_map = {
            "cosine": "cosine",
            "l2": "l2",
            "ip": "ip",
            "inner_product": "ip",
        }
        space = metric_map.get(metric, metric)
        
        # Create index
        self._index = hnswlib.Index(space=space, dim=dim)
        self._index.init_index(
            max_elements=max_elements,
            ef_construction=ef_construction,
            M=M,
        )
        
        # Set search parameters
        self._index.set_ef(50)  # Can be adjusted at search time
    
    def set_ef(self, ef: int):
        """
        Set search parameter ef (higher = more accurate but slower).
        
        Recommended: ef >= k (number of neighbors to search for)
        """
        self._index.set_ef(ef)
    
    def add(self, embeddings: np.ndarray, ids: Optional[List[str]] = None):
        """Add embeddings to index."""
        embeddings = np.asarray(embeddings, dtype=np.float32)
        
        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)
        
        n = len(embeddings)
        
        # Resize if needed
        if self._next_idx + n > self.max_elements:
            new_max = max(self.max_elements * 2, self._next_idx + n)
            self._index.resize_index(new_max)
            self.max_elements = new_max
        
        # Create internal indices
        internal_ids = np.arange(self._next_idx, self._next_idx + n)
        
        # Add to index
        self._index.add_items(embeddings, internal_ids)
        
        # Store ID mapping
        if ids is not None:
            if self._ids is None:
                self._ids = []
            for i, str_id in enumerate(ids):
                self._id_to_idx[str_id] = self._next_idx + i
                self._ids.append(str_id)
        
        self._next_idx += n
    
    def search(self, queries: np.ndarray, k: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        """Search for k nearest neighbors."""
        queries = np.asarray(queries, dtype=np.float32)
        
        if queries.ndim == 1:
            queries = queries.reshape(1, -1)
        
        # Ensure ef >= k for good recall
        self._index.set_ef(max(self._index.ef, k + 10))
        
        indices, distances = self._index.knn_query(queries, k=k)
        
        return indices, distances
    
    def __len__(self) -> int:
        return self._next_idx
    
    def save(self, path: str):
        """Save index to file."""
        self._index.save_index(path)
        
        # Save IDs separately
        import json
        id_path = path + ".ids.json"
        with open(id_path, "w") as f:
            json.dump({"ids": self._ids, "next_idx": self._next_idx}, f)
    
    def load(self, path: str):
        """Load index from file."""
        self._index.load_index(path)
        
        # Load IDs
        import json
        id_path = path + ".ids.json"
        try:
            with open(id_path) as f:
                data = json.load(f)
                self._ids = data["ids"]
                self._next_idx = data["next_idx"]
                self._id_to_idx = {id_: i for i, id_ in enumerate(self._ids)}
        except FileNotFoundError:
            pass


# =============================================================================
# FAISS Index (Optional)
# =============================================================================

class FAISSIndex(BaseIndex):
    """
    Vector search using Facebook's FAISS library.
    
    Pros: Very fast, supports GPU, many index types
    Cons: Requires faiss package, more complex configuration
    
    Install: pip install faiss-cpu  # or faiss-gpu
    """
    
    def __init__(
        self,
        dim: int,
        index_type: str = "Flat",
        metric: str = "cosine",
        nlist: int = 100,
    ):
        """
        Args:
            dim: Embedding dimension
            index_type: "Flat" (exact), "IVF" (approximate), "HNSW"
            metric: "cosine", "l2", or "ip"
            nlist: Number of clusters for IVF index
        """
        try:
            import faiss
        except ImportError:
            raise ImportError(
                "faiss not installed. Install with: pip install faiss-cpu"
            )
        
        self.dim = dim
        self.metric = metric
        self._ids = None
        self._faiss = faiss
        
        # Create index based on type and metric
        if metric == "cosine":
            # Normalize vectors and use inner product
            if index_type == "Flat":
                self._index = faiss.IndexFlatIP(dim)
            elif index_type == "IVF":
                quantizer = faiss.IndexFlatIP(dim)
                self._index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
            elif index_type == "HNSW":
                self._index = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
        elif metric == "l2":
            if index_type == "Flat":
                self._index = faiss.IndexFlatL2(dim)
            elif index_type == "IVF":
                quantizer = faiss.IndexFlatL2(dim)
                self._index = faiss.IndexIVFFlat(quantizer, dim, nlist)
            elif index_type == "HNSW":
                self._index = faiss.IndexHNSWFlat(dim, 32)
        else:
            raise ValueError(f"Unknown metric: {metric}")
        
        self._needs_training = index_type == "IVF"
        self._is_trained = False
    
    def train(self, embeddings: np.ndarray):
        """Train index (required for IVF indices)."""
        embeddings = np.asarray(embeddings, dtype=np.float32)
        
        if self.metric == "cosine":
            self._faiss.normalize_L2(embeddings)
        
        self._index.train(embeddings)
        self._is_trained = True
    
    def add(self, embeddings: np.ndarray, ids: Optional[List[str]] = None):
        """Add embeddings to index."""
        embeddings = np.asarray(embeddings, dtype=np.float32).copy()
        
        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)
        
        if self.metric == "cosine":
            self._faiss.normalize_L2(embeddings)
        
        if self._needs_training and not self._is_trained:
            self.train(embeddings)
        
        self._index.add(embeddings)
        
        if ids is not None:
            if self._ids is None:
                self._ids = []
            self._ids.extend(ids)
    
    def search(self, queries: np.ndarray, k: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        """Search for k nearest neighbors."""
        queries = np.asarray(queries, dtype=np.float32).copy()
        
        if queries.ndim == 1:
            queries = queries.reshape(1, -1)
        
        if self.metric == "cosine":
            self._faiss.normalize_L2(queries)
        
        distances, indices = self._index.search(queries, k)
        
        return indices, distances
    
    def __len__(self) -> int:
        return self._index.ntotal
    
    def save(self, path: str):
        """Save index to file."""
        self._faiss.write_index(self._index, path)
        
        import json
        id_path = path + ".ids.json"
        with open(id_path, "w") as f:
            json.dump({"ids": self._ids}, f)
    
    def load(self, path: str):
        """Load index from file."""
        self._index = self._faiss.read_index(path)
        
        import json
        id_path = path + ".ids.json"
        try:
            with open(id_path) as f:
                self._ids = json.load(f)["ids"]
        except FileNotFoundError:
            pass


# =============================================================================
# Factory Function
# =============================================================================

BackendType = Literal["numpy", "hnswlib", "faiss"]


def create_index(
    backend: BackendType,
    dim: int,
    max_elements: int = 100000,
    metric: str = "cosine",
    **kwargs
) -> BaseIndex:
    """
    Create a vector index.
    
    Args:
        backend: "numpy", "hnswlib", or "faiss" (must be explicit)
        dim: Embedding dimension (get from model.embedding_dim)
        max_elements: Maximum number of elements (for hnswlib)
        metric: "cosine" or "l2"
        **kwargs: Additional arguments for specific backends
    
    Returns:
        BaseIndex instance
    
    Example:
        model = OmniEmbedModel(config, device)
        index = create_index("hnswlib", dim=model.embedding_dim, max_elements=100000)
    """
    if backend == "numpy":
        return NumpyIndex(dim=dim, metric=metric)
    elif backend == "hnswlib":
        return HNSWIndex(dim=dim, max_elements=max_elements, metric=metric, **kwargs)
    elif backend == "faiss":
        return FAISSIndex(dim=dim, metric=metric, **kwargs)
    else:
        raise ValueError(
            f"Unknown backend: {backend}. "
            f"Must be one of: 'numpy', 'hnswlib', 'faiss'"
        )


# =============================================================================
# Evaluation Helper
# =============================================================================

def evaluate_with_index(
    query_embeds: np.ndarray,
    cand_embeds: np.ndarray,
    cand_names: List[str],
    query_infos: List[dict],
    eval_type: str = "local",
    backend: BackendType = "numpy",
    k: int = 100,
) -> Tuple[dict, List[dict]]:
    """
    Evaluate retrieval using vector index.
    
    This is an alternative to metrics.evaluate_retrieval that uses
    approximate nearest neighbor search for speed on large datasets.
    
    Args:
        query_embeds: [N_queries, dim]
        cand_embeds: [N_candidates, dim]
        cand_names: Candidate identifiers
        query_infos: Query metadata with labels
        eval_type: "global" or "local"
        backend: "numpy", "hnswlib", or "faiss"
        k: Number of neighbors to retrieve
    
    Returns:
        scores: Metric dictionary
        predictions: Per-query predictions
    """
    from .metrics import (
        compute_hits_at_k,
        compute_mrr,
        compute_ndcg_at_k,
        compute_recall_at_k,
        compute_map,
    )
    
    dim = query_embeds.shape[1]
    
    if eval_type == "global":
        # Build single index for all candidates
        index = create_index(backend, dim=dim, max_elements=len(cand_embeds))
        index.add(cand_embeds, cand_names)
        
        # Search
        indices, distances = index.search(query_embeds, k=k)
        
        # Build predictions
        predictions = []
        for i, info in enumerate(query_infos):
            ranked_cands = index.get_ids(indices[i:i+1])[0]
            label = info["label_name"]
            labels = label if isinstance(label, list) else [label]
            
            predictions.append({
                "query_idx": i,
                "predictions": ranked_cands,
                "labels": labels,
            })
    
    else:  # local
        # For local eval, we need per-query candidate sets
        # This is less efficient with ANN, so fall back to numpy
        cand_name_to_idx = {name: idx for idx, name in enumerate(cand_names)}
        
        predictions = []
        for i, info in enumerate(query_infos):
            query_cand_names = info["cand_names"]
            valid_indices = [cand_name_to_idx[n] for n in query_cand_names if n in cand_name_to_idx]
            
            if not valid_indices:
                continue
            
            # Brute force for this query's candidates
            query_cand_embeds = cand_embeds[valid_indices]
            scores = np.dot(query_embeds[i], query_cand_embeds.T)
            ranked_local = np.argsort(-scores)
            ranked_cands = [query_cand_names[idx] for idx in ranked_local]
            
            label = info["label_name"]
            labels = label if isinstance(label, list) else [label]
            
            predictions.append({
                "query_idx": i,
                "predictions": ranked_cands,
                "labels": labels,
            })
    
    # Compute metrics
    k_values = [1, 5, 10]
    metrics = {}
    
    all_mrr = []
    all_map = []
    hits_at_k = {kv: [] for kv in k_values}
    ndcg_at_k = {kv: [] for kv in k_values}
    recall_at_k = {kv: [] for kv in k_values}
    
    for pred in predictions:
        preds = pred["predictions"]
        labels = pred["labels"]
        
        all_mrr.append(compute_mrr(preds, labels))
        all_map.append(compute_map(preds, labels))
        
        for kv in k_values:
            hits_at_k[kv].append(compute_hits_at_k(preds, labels, kv))
            ndcg_at_k[kv].append(compute_ndcg_at_k(preds, labels, kv))
            recall_at_k[kv].append(compute_recall_at_k(preds, labels, kv))
    
    metrics["mrr"] = np.mean(all_mrr)
    metrics["map"] = np.mean(all_map)
    
    for kv in k_values:
        metrics[f"hit@{kv}"] = np.mean(hits_at_k[kv])
        metrics[f"ndcg@{kv}"] = np.mean(ndcg_at_k[kv])
        metrics[f"recall@{kv}"] = np.mean(recall_at_k[kv])
    
    metrics["num_queries"] = len(predictions)
    
    return metrics, predictions
