"""Gaussian DDPM transitions for an epsilon predictor on a chosen time grid."""

import math

import torch

from distributional_rl.runtime.torch import chunks, require_finite


class GaussianDDPMSampler:
    def __init__(self, *, abar, times, image_shape, device, clip_x0, epsilon_prediction):
        self.abar = abar
        self.times = times
        self.epsilon_prediction = epsilon_prediction
        if not (self.times[:-1] > self.times[1:]).all():
            raise ValueError("Sampling timesteps must be strictly decreasing")
        self.clip_x0 = clip_x0
        self.device = device
        self.steps = len(times)
        self.shape = tuple(image_shape)
        self.num_actions = self.steps - 1
        self.coefficients = []
        for t, previous in zip(self.times[:-1], self.times[1:]):
            a, ap = self.abar[t], self.abar[previous]
            alpha = a / ap
            beta = 1 - alpha
            variance = (1 - ap) / (1 - a) * beta
            if variance <= 0:
                raise ValueError("A trainable transition has zero variance")
            self.coefficients.append(
                (ap.sqrt() * beta / (1 - a), alpha.sqrt() * (1 - ap) / (1 - a), variance.sqrt())
            )
        self.coefficient_tensor = torch.stack([torch.stack(row) for row in self.coefficients])

    def mean_std(self, net, x, k, labels=None):
        t = self.times[k]
        epsilon = self.epsilon_prediction(net, x, t, labels)
        a = self.abar[t]
        x0 = (x - (1 - a).sqrt() * epsilon) / a.sqrt()
        if self.clip_x0:
            x0 = x0.clamp(-1, 1)
        c0, cx, std = self.coefficients[k]
        return c0 * x0 + cx * x, std

    def decode(self, base, x, labels=None):
        t = self.times[-1]
        a = self.abar[t]
        epsilon = self.epsilon_prediction(base, x, t, labels)
        return ((x - (1 - a).sqrt() * epsilon) / a.sqrt()).clamp(-1, 1)

    @torch.no_grad()
    def sample(self, net, base, count, microbatch, keep_trajectory=False, labels=None):
        net.eval()
        if labels is not None and len(labels) != count:
            raise ValueError("One label per sampled image is required")
        pieces = []
        # Generate the same random inputs regardless of physical microbatch size.
        initial = torch.randn(count, *self.shape, device=self.device)
        innovations = torch.randn(count, self.num_actions, *self.shape, device=self.device)
        for part in chunks(count, microbatch):
            x = initial[part]
            states, old_logps = [], []
            for k in range(self.num_actions):
                mean, std = self.mean_std(net, x, k, None if labels is None else labels[part])
                next_x = mean + std * innovations[part, k]
                if keep_trajectory:
                    states.append(x)
                    old_logps.append(normal_log_prob(next_x, mean, std))
                x = next_x
            images = self.decode(base, x, None if labels is None else labels[part])
            require_finite("samples", images)
            if keep_trajectory:
                states.append(x)
                pieces.append(
                    {
                        "states": torch.stack(states, 1),
                        "old_logps": torch.stack(old_logps, 1),
                        "images": images,
                    }
                )
            else:
                pieces.append(images)
        if keep_trajectory:
            rollout = {key: torch.cat([piece[key] for piece in pieces]) for key in pieces[0]}
            if labels is not None:
                rollout["labels"] = labels
            return rollout
        return torch.cat(pieces)


def normal_log_prob(value, mean, std):
    return (
        (
            -0.5 * ((value.float() - mean.float()) / std).square()
            - torch.log(std)
            - 0.5 * math.log(2 * math.pi)
        )
        .flatten(1)
        .sum(1)
    )


def transition_kl(mean, reference_mean, std):
    return 0.5 * ((mean - reference_mean) / std).square().flatten(1).sum(1)


def batch_means(net, sampler, x, step_ids, labels=None):
    # One physical batch can contain different times without changing the transitions.
    times = sampler.times[step_ids]
    epsilon = sampler.epsilon_prediction(net, x, times, labels)
    a = sampler.abar[times].view(-1, 1, 1, 1)
    x0 = (x - (1 - a).sqrt() * epsilon) / a.sqrt()
    if sampler.clip_x0:
        x0 = x0.clamp(-1, 1)
    coefficients = sampler.coefficient_tensor[step_ids]
    c0, cx, std = [coefficients[:, index].view(-1, 1, 1, 1) for index in range(3)]
    return c0 * x0 + cx * x, std
