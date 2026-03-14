"""Optimized prompting: soft prompt optimization + GCG discrete token search."""

from optimized_prompting.config import Config
from optimized_prompting.loss import make_labels

__all__ = ["Config", "make_labels"]
