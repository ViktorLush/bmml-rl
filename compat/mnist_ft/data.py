"""Compatibility imports for the original MNIST package."""

from distributional_rl.data.mnist import (
    REQUIRED,
    images,
    labels,
    load_data,
    make_splits,
    persist_splits,
    validate_dataset,
)

__all__ = ["REQUIRED", "images", "labels", "load_data", "make_splits", "persist_splits", "validate_dataset"]
