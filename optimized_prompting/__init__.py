"""Optimized prompting: soft prompt optimization + GCG discrete token search."""

from optimized_prompting.config import Config
from optimized_prompting.gcg import gcg_search, nearest_neighbor_decode
from optimized_prompting.loss import make_labels
from optimized_prompting.soft_prompt import SoftPromptOptimizer

__all__ = [
    "Config",
    "SoftPromptOptimizer",
    "gcg_search",
    "make_labels",
    "nearest_neighbor_decode",
]
