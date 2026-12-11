"""Gaussian feature statistics and kernel distribution metrics for ImageNet64."""

import math

import torch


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
    """Gaussian kernels on the squared distance between features, one kernel per width."""
    distance = torch.cdist(x.float(), y.float()).square()
    return sum(torch.exp(-distance / (2 * bandwidth**2)) for bandwidth in bandwidths) / len(bandwidths)


def mmd_squared(x, y, bandwidths):
    xx, yy = kernel_matrix(x, x, bandwidths), kernel_matrix(y, y, bandwidths)
    xy = kernel_matrix(x, y, bandwidths)
    return (
        (xx.sum() - xx.diagonal().sum()) / (len(x) * (len(x) - 1))
        + (yy.sum() - yy.diagonal().sum()) / (len(y) * (len(y) - 1))
        - 2 * xy.mean()
    )
