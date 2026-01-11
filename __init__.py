"""
omniret - Evaluation package for Omni-Embed on MMEB-V2

Usage:
    python -m omniret.evaluate --config configs/visdoc.yaml --output_dir results/
"""

from .distributed import (
    init_distributed,
    cleanup_distributed,
    is_main_process,
    get_rank,
    get_world_size,
    barrier,
    print_main,
    print_rank,
)
from .model import OmniEmbedModel, ModelConfig
from .data import encode_dataset, EvalCollator
from .metrics import evaluate_retrieval
from .indexing import (
    BaseIndex,
    NumpyIndex,
    HNSWIndex,
    FAISSIndex,
    create_index,
    evaluate_with_index,
)

__all__ = [
    # Distributed
    "init_distributed",
    "cleanup_distributed", 
    "is_main_process",
    "get_rank",
    "get_world_size",
    "barrier",
    "print_main",
    "print_rank",
    # Model
    "OmniEmbedModel",
    "ModelConfig",
    # Data
    "encode_dataset",
    "EvalCollator",
    # Metrics
    "evaluate_retrieval",
    # Indexing
    "BaseIndex",
    "NumpyIndex",
    "HNSWIndex",
    "FAISSIndex",
    "create_index",
    "evaluate_with_index",
]
