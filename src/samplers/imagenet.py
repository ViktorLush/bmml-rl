"""Conditional U-ViT transitions on the trailing variance-preserving time grid."""

import numpy as np
import torch

from distributional_rl.samplers.ddpm import GaussianDDPMSampler
from distributional_rl.samplers.ddpm import normal_log_prob as normal_log_prob
from distributional_rl.samplers.ddpm import transition_kl as transition_kl


def epsilon_prediction(net, x, t, labels=None):
    """The noise the U-ViT predicts, with the class labels of the images when they are given."""
    # U-ViT embeds one time per image, also for a homogeneous sampling step.
    return net(x, t.expand(len(x)), y=labels).float()


def condition_labels(cfg, count, device):
    """The labels of the samples: the target class for every image."""
    return torch.full((count,), cfg.target_class, dtype=torch.long, device=device)


class DDPMSampler(GaussianDDPMSampler):
    def __init__(
        self,
        *,
        schedule,
        num_train_timesteps,
        beta_min,
        beta_max,
        image_shape,
        prediction_type,
        timestep_spacing,
        steps,
        device,
        clip_x0,
    ):
        if schedule != "vp" or prediction_type != "epsilon" or timestep_spacing != "trailing":
            raise ValueError("U-ViT requires the trailing VP epsilon sampler")
        count = num_train_timesteps
        # The schedule on the integer timesteps the U-ViT takes, and its trailing grid with offset 1,
        # the grid of the Adjoint Matching runs of the project
        clock = torch.arange(count, dtype=torch.float64) / (count - 1)
        abar = torch.exp(-beta_min * clock - 0.5 * (beta_max - beta_min) * clock.square()).float().to(device)
        if count % steps:
            raise ValueError("sampler_steps must be a divisor of the number of timesteps")
        # The expression of the scheduler of the project, so that the grid is the same for every count of steps
        times = torch.from_numpy(np.round(np.arange(count, 0, -count / steps)).astype(np.int64) - 1).to(
            device
        )
        if len(times) != steps:
            raise RuntimeError("The trailing grid came out with another number of timesteps")
        super().__init__(
            abar=abar,
            times=times,
            image_shape=image_shape,
            device=device,
            clip_x0=clip_x0,
            epsilon_prediction=epsilon_prediction,
        )
