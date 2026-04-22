"""CBIR system for four-legged animal image retrieval without deep learning."""

from .config import CBIRConfig
from .evaluation import evaluate_map
from .indexer import build_index
from .retrieval import CBIRRetriever

__all__ = [
    "CBIRConfig",
    "CBIRRetriever",
    "build_index",
    "evaluate_map",
]
