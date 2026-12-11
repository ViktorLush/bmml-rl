"""Optimizer-independent, strictly conditional rewards with immutable train-only calibration."""

from dataclasses import dataclass

import torch

from distributional_rl.metrics.mnist import fit_gaussian, gaussian_log_density, kernel_matrix
from distributional_rl.runtime.mnist import chunks, require_finite


def classification_reward(classifier, images, labels):
    if labels is None or labels.shape != (len(images),):
        raise ValueError("Classifier reward needs the requested generator conditions")
    return classifier(images)[0].log_softmax(1).gather(1, labels[:, None]).flatten()


@dataclass(frozen=True)
class RewardWeights:
    task: float
    distribution: float
    kind: str


class ConditionalReward:
    """Fixed auxiliary weights, fixed calibration, lagged per-condition generated statistics.

    Parameters are frozen, but __call__ preserves image gradients for AM. GRPO
    evaluates this same object under no_grad. No normalization of the combined
    reward occurs here; group normalization belongs only to the GRPO estimator.
    """

    def __init__(
        self,
        features,
        discriminator,
        target_z,
        target_labels,
        calibration,
        weights,
        bandwidths,
        ridge,
    ):
        self.features, self.discriminator = features, discriminator
        self.weights, self.calibration = weights, dict(calibration)
        self.bandwidths, self.ridge = tuple(bandwidths), ridge
        self.targets = {c: target_z[target_labels == c].detach() for c in range(5, 10)}
        if any(len(z) < 2 for z in self.targets.values()):
            raise ValueError("Each condition needs at least two permitted clean train references")
        self.target_gaussians = {c: fit_gaussian(z, ridge) for c, z in self.targets.items()}
        self.current_z = self.current_labels = None
        self.current_gaussians = {}
        self.refreshed_at = None

    @torch.no_grad()
    def refresh(self, images, labels, iteration, microbatch):
        z = torch.cat([self.features(images[p]) for p in chunks(len(images), microbatch)])
        self.refresh_features(z, labels, iteration)

    @torch.no_grad()
    def refresh_features(self, z, labels, iteration=0):
        if labels is None or len(labels) != len(z):
            raise ValueError("Generated statistics require original requested conditions")
        self.current_z, self.current_labels = z.detach(), labels.detach().clone()
        self.current_gaussians = {}
        for c in range(5, 10):
            selected = z[labels == c]
            if len(selected) < 2:
                raise ValueError(f"Generated statistics lack class {c}")
            self.current_gaussians[c] = fit_gaussian(selected, self.ridge)
        self.refreshed_at = iteration

    def distribution(self, images, labels, kind=None):
        kind = kind or self.weights.kind
        if kind == "none":
            return None
        z = self.features(images)
        if kind == "disc":
            if self.discriminator is None:
                raise ValueError("Frozen shared discriminator is missing")
            return self.discriminator(z, labels)
        if self.current_z is None:
            raise ValueError("Conditional generated statistics have not been initialized")
        result = torch.empty(len(z), device=z.device, dtype=z.dtype)
        for c in labels.unique().tolist():
            if c not in self.targets:
                raise ValueError("Reward conditions must belong to target classes 5–9")
            mask = labels == c
            if kind == "mmd":
                target = self.targets[c]
                current = self.current_z[self.current_labels == c]
                result[mask] = 2 * (
                    kernel_matrix(z[mask], target, self.bandwidths).mean(1)
                    - kernel_matrix(z[mask], current, self.bandwidths).mean(1)
                )
            elif kind == "gkl":
                # Negative first variation of ridge Gaussian moment KL, up to a
                # condition-dependent constant; covariance uses population 1/N.
                result[mask] = gaussian_log_density(z[mask], self.target_gaussians[c]) - gaussian_log_density(
                    z[mask], self.current_gaussians[c]
                )
            else:
                raise ValueError(f"Unsupported conditional distribution objective: {kind}")
        return result

    def components(self, images, labels):
        task = classification_reward(self.features.encoder, images, labels)
        distribution = self.distribution(images, labels)
        return task, distribution

    def __call__(self, images, labels):
        # Do not evaluate unused terms in the optimization objective. A zero
        # coefficient therefore cannot create a classifier gradient in D-only.
        values = images.new_zeros(len(images))
        if self.weights.task:
            values = (
                values
                + self.weights.task
                * classification_reward(self.features.encoder, images, labels)
                / self.calibration["class"]
            )
        if self.weights.distribution:
            values = (
                values
                + self.weights.distribution
                * self.distribution(images, labels)
                / self.calibration[self.weights.kind]
            )
        require_finite("calibrated terminal reward", values)
        return values

    def state_dict(self):
        return dict(
            current_z=self.current_z,
            current_labels=self.current_labels,
            refreshed_at=self.refreshed_at,
            calibration=self.calibration,
        )

    def load_state_dict(self, state):
        if state["calibration"] != self.calibration:
            raise ValueError("Fixed reward calibration changed")
        if state["current_z"] is not None:
            self.refresh_features(state["current_z"], state["current_labels"], state["refreshed_at"])
