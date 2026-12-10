"""Notebook feature metrics; these are MNIST encoder metrics, not Inception FID."""

import math
import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors
from scipy.spatial.distance import cdist
from .utils import stream_seed as _stream_seed


# Original deterministic KID subsampling protocol, fixed across methods.
def stream_seed(stream):
    return _stream_seed(42, stream)


def covariance(features):
    x = features.double()
    x = x - x.mean(0)
    return x.T @ x / max(1, len(x) - 1)


def sqrt_psd(matrix):
    values, vectors = torch.linalg.eigh((matrix + matrix.T) / 2)
    return (vectors * values.clamp_min(0).sqrt()) @ vectors.T


def feature_frechet(a, b):
    a, b = a.double(), b.double()
    ca, cb = covariance(a), covariance(b)
    middle = sqrt_psd(ca) @ cb @ sqrt_psd(ca)
    value = (a.mean(0) - b.mean(0)).square().sum() + torch.trace(ca + cb - 2 * sqrt_psd(middle))
    return float(value.clamp_min(0))


def mmd_rbf(a, b, max_points=1500):
    a, b = a[:max_points].float(), b[:max_points].float()
    probe = torch.cat([a[:400], b[:400]])
    squared = torch.pdist(probe).square()
    bandwidth = squared[squared > 0].median().clamp_min(1e-6) if (squared > 0).any() else torch.tensor(1.0)

    def kernel(x, y):
        return torch.exp(-torch.cdist(x, y).square() / bandwidth)

    return float(kernel(a, a).mean() + kernel(b, b).mean() - 2 * kernel(a, b).mean())


def kid_polynomial(a, b, subsets=20, subset_size=500):
    """Unbiased polynomial-kernel MMD; returns mean and standard error across deterministic subsets."""
    n = min(subset_size, len(a), len(b))
    values = []
    rng = np.random.default_rng(stream_seed(500))
    if n < 2:
        return float("nan"), float("nan")
    for _ in range(subsets):
        x = a[rng.choice(len(a), n, replace=False)].double()
        y = b[rng.choice(len(b), n, replace=False)].double()
        dimension = x.shape[1]
        kxx = (x @ x.T / dimension + 1).pow(3)
        kyy = (y @ y.T / dimension + 1).pow(3)
        kxy = (x @ y.T / dimension + 1).pow(3)
        value = (
            (kxx.sum() - kxx.diag().sum()) / (n * (n - 1))
            + (kyy.sum() - kyy.diag().sum()) / (n * (n - 1))
            - 2 * kxy.mean()
        )
        values.append(float(value))
    return float(np.mean(values)), float(np.std(values, ddof=1) / math.sqrt(len(values)))


def manifold_metrics(reference, generated, k=5, max_points=2000):
    """Exact PRDC precision, recall and coverage on fixed feature subsets."""
    reference = reference[:max_points].float().numpy()
    generated = generated[:max_points].float().numpy()
    if min(len(reference), len(generated)) <= k:
        return (float("nan"),) * 3
    ref_nn = NearestNeighbors(n_neighbors=k + 1).fit(reference)
    gen_nn = NearestNeighbors(n_neighbors=k + 1).fit(generated)
    ref_radius = ref_nn.kneighbors(reference)[0][:, -1]
    gen_radius = gen_nn.kneighbors(generated)[0][:, -1]
    # Nearest-neighbor-only tests are wrong: a farther point may have a larger manifold radius.
    distances = cdist(generated, reference, metric="euclidean")
    precision = np.mean((distances <= ref_radius[None, :]).any(axis=1))
    recall = np.mean((distances <= gen_radius[:, None]).any(axis=0))
    coverage = np.mean(distances.min(axis=0) <= ref_radius)
    return float(precision), float(recall), float(coverage)


def mean_pairwise_distance(features, max_points=1000):
    if len(features) < 2:
        return float("nan")
    return float(torch.pdist(features[:max_points].float()).mean())


def duplicate_metrics(features, images01, reference_features):
    if len(features) < 2:
        return {"feature_near_duplicate_fraction": float("nan"), "exact_duplicate_fraction": float("nan")}
    distances = (
        NearestNeighbors(n_neighbors=2)
        .fit(features.numpy())
        .kneighbors(features.numpy(), return_distance=True)[0][:, 1]
    )
    reference = reference_features[: min(5000, len(reference_features))].numpy()
    reference_distances = (
        NearestNeighbors(n_neighbors=2).fit(reference).kneighbors(reference, return_distance=True)[0][:, 1]
    )
    threshold = max(1e-6, float(np.quantile(reference_distances, 0.01)))
    quantized = (images01.mul(255).round().byte().numpy()).reshape(len(images01), -1)
    unique = len({row.tobytes() for row in quantized})
    return {
        "feature_near_duplicate_fraction": float(np.mean(distances < threshold)),
        "exact_duplicate_fraction": float(1 - unique / len(images01)),
    }


def image_noise_metrics(images01, noise_threshold=None):
    """Non-optimized diagnostics; calibrate against clean/corrupted held-out MNIST."""
    x = images01.float()
    border = torch.zeros_like(x, dtype=torch.bool)
    border[:, :, :4, :] = True
    border[:, :, -4:, :] = True
    border[:, :, :, :4] = True
    border[:, :, :, -4:] = True
    background = x[border].reshape(len(x), -1)
    background_std = background.std(1, unbiased=False)
    high_frequency = (x[:, :, :, 2:] - 2 * x[:, :, :, 1:-1] + x[:, :, :, :-2]).abs().mean((1, 2, 3))
    result = {
        "background_std_mean": float(background_std.mean()),
        "background_std_median": float(background_std.median()),
        "high_frequency_energy_mean": float(high_frequency.mean()),
        "near_blank_fraction": float((x.mean((1, 2, 3)) < 0.035).float().mean()),
    }
    if noise_threshold is not None:
        result["noisy_background_fraction"] = float((background_std > noise_threshold).float().mean())
    return result
