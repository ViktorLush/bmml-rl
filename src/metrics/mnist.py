"""AM multi-scale dimension-normalized kernels and ridge Gaussian feature functionals."""

import math

import numpy as np
import torch
from scipy.spatial.distance import cdist
from sklearn.neighbors import NearestNeighbors

from distributional_rl.runtime.mnist import stream_seed as _stream_seed


def fit_gaussian(z, ridge):
    z = z.detach().double()
    mean = z.mean(0)
    delta = z - mean
    covariance = delta.T @ delta / len(z)
    covariance = covariance + ridge * torch.eye(z.shape[1], device=z.device, dtype=z.dtype)
    return {
        "mean": mean,
        "covariance": covariance,
        "precision": torch.linalg.inv(covariance),
        "logdet": torch.linalg.slogdet(covariance)[1],
    }


def gaussian_log_density(z, gaussian):
    delta = z.double() - gaussian["mean"]
    quadratic = torch.einsum("bi,ij,bj->b", delta, gaussian["precision"], delta)
    return (-0.5 * (quadratic + gaussian["logdet"] + z.shape[1] * math.log(2 * math.pi))).float()


def gaussian_kl(p, q):
    delta = p["mean"] - q["mean"]
    return 0.5 * (
        torch.trace(q["precision"] @ p["covariance"])
        + delta @ q["precision"] @ delta
        - len(delta)
        + q["logdet"]
        - p["logdet"]
    )


def kernel_matrix(x, y, bandwidths):
    distance = (x.square().sum(1, keepdim=True) + y.square().sum(1)[None] - 2 * x @ y.T).clamp_min(
        0
    ) / x.shape[1]
    return sum(torch.exp(-distance / (2 * bandwidth**2)) for bandwidth in bandwidths) / len(bandwidths)


def mmd_squared(x, y, bandwidths):
    xx, yy = kernel_matrix(x, x, bandwidths), kernel_matrix(y, y, bandwidths)
    xy = kernel_matrix(x, y, bandwidths)
    return (
        (xx.sum() - xx.diagonal().sum()) / (len(x) * (len(x) - 1))
        + (yy.sum() - yy.diagonal().sum()) / (len(y) * (len(y) - 1))
        - 2 * xy.mean()
    )


def feature_frechet(x, y):
    if min(len(x), len(y)) < 2:
        return float("nan")
    x, y = x.double(), y.double()
    cx, cy = torch.cov(x.T), torch.cov(y.T)

    def root(m):
        values, vectors = torch.linalg.eigh((m + m.T) / 2)
        return (vectors * values.clamp_min(0).sqrt()) @ vectors.T

    a = root(cx)
    return float(
        ((x.mean(0) - y.mean(0)).square().sum() + torch.trace(cx + cy - 2 * root(a @ cy @ a))).clamp_min(0)
    )


def pairwise_distance(z):
    return float(torch.pdist(z.float()).mean()) if len(z) > 1 else float("nan")


def stream_seed(stream):
    return _stream_seed(0, stream)


def kid_polynomial(a, b, *, subsets, subset_size, seed_stream):
    """Unbiased polynomial-kernel MMD; returns mean and standard error across deterministic subsets."""
    n = min(subset_size, len(a), len(b))
    values = []
    rng = np.random.default_rng(stream_seed(seed_stream))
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


def manifold_metrics(reference, generated, *, k, max_points):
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
    unique_quantized = len({row.tobytes() for row in quantized})
    unique = len({row.tobytes() for row in images01.contiguous().numpy().reshape(len(images01), -1)})
    return {
        "feature_near_duplicate_fraction": float(np.mean(distances < threshold)),
        "exact_duplicate_fraction": float(1 - unique / len(images01)),
        "uint8_duplicate_fraction": float(1 - unique_quantized / len(images01)),
    }
