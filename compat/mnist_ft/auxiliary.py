"""Compatibility imports for the original MNIST package."""

from distributional_rl.training.mnist_preparation import (
    Shared,
    classifier_report,
    discriminator_diagnostics,
    encode,
    load_shared,
    matched_real,
    prepare_experiment_suite,
    sampling_profile,
    train_classifier,
    train_frozen_discriminator,
    verify_shared,
)

__all__ = [
    "Shared",
    "classifier_report",
    "discriminator_diagnostics",
    "encode",
    "load_shared",
    "matched_real",
    "prepare_experiment_suite",
    "sampling_profile",
    "train_classifier",
    "train_frozen_discriminator",
    "verify_shared",
]
