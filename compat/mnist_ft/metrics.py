"""Compatibility imports for the original MNIST package."""

from distributional_rl.metrics.mnist import (
    duplicate_metrics,
    feature_frechet,
    fit_gaussian,
    gaussian_kl,
    gaussian_log_density,
    kernel_matrix,
    kid_polynomial,
    manifold_metrics,
    mmd_squared,
    pairwise_distance,
    stream_seed,
)

__all__ = [
    "duplicate_metrics",
    "feature_frechet",
    "fit_gaussian",
    "gaussian_kl",
    "gaussian_log_density",
    "kernel_matrix",
    "kid_polynomial",
    "manifold_metrics",
    "mmd_squared",
    "pairwise_distance",
    "stream_seed",
]
