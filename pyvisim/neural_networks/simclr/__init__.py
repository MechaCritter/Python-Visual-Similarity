"""SimCLRv1 image encoders."""

from ._registry import available_variants
from .simclr_embedder import SimCLREmbedder

__all__ = ["SimCLREmbedder", "available_variants"]
