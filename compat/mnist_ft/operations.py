"""Compatibility imports for the original MNIST package."""

from distributional_rl.training.mnist_operations import (
    GIB,
    backup_latest,
    checkpoint_estimate,
    recover_latest,
    require_disk,
    storage_plan,
)

__all__ = ["GIB", "backup_latest", "checkpoint_estimate", "recover_latest", "require_disk", "storage_plan"]
