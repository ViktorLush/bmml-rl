"""AM DigitNet, its exact four noise features, and a conditional feature discriminator."""

import torch
from torch import nn

from distributional_rl.runtime.mnist import chunks, freeze


class DigitNet(nn.Module):
    def __init__(self, feature_dim):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.SiLU(),
            nn.AvgPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.SiLU(),
            nn.AvgPool2d(2),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, feature_dim),
            nn.SiLU(),
        )
        self.head = nn.Linear(feature_dim, 10)

    def forward(self, x):
        feature = self.body(x)
        return self.head(feature), feature


def noise_features(x):
    x = (x + 1) / 2
    border = torch.cat(
        [
            x[:, :, :3].flatten(1),
            x[:, :, -3:].flatten(1),
            x[:, :, 3:-3, :3].flatten(1),
            x[:, :, 3:-3, -3:].flatten(1),
        ],
        1,
    )
    horizontal = (x[:, :, :, 1:] - x[:, :, :, :-1]).square().mean((1, 2, 3))
    vertical = (x[:, :, 1:, :] - x[:, :, :-1, :]).square().mean((1, 2, 3))
    return torch.stack([border.mean(1), border.square().mean(1), horizontal, vertical], 1)


class FeatureMap(nn.Module):
    def __init__(self, encoder, clean_x=None, center=None, scale=None):
        super().__init__()
        self.encoder = freeze(encoder)
        if clean_x is not None:
            with torch.no_grad():
                raw = torch.cat([self.raw(clean_x[part]) for part in chunks(len(clean_x), 256)])
            center, scale = raw.mean(0), raw.std(0).clamp_min(0.05)
        if center is None or scale is None:
            raise ValueError("Training-only normalization statistics are required")
        self.register_buffer("center", center.detach().clone())
        self.register_buffer("scale", scale.detach().clone())

    def raw(self, x):
        return torch.cat([self.encoder(x)[1], noise_features(x)], 1)

    def forward(self, x):
        return (self.raw(x) - self.center) / self.scale


class ConditionalDiscriminator(nn.Module):
    """AM's 36→64→1 MLP plus a projection embedding; input features remain 36-d."""

    def __init__(self, feature_dim, hidden_dim, num_classes):
        super().__init__()
        self.hidden = nn.Sequential(nn.Linear(feature_dim, hidden_dim), nn.SiLU())
        self.head = nn.Linear(hidden_dim, 1)
        self.condition = nn.Embedding(num_classes, hidden_dim)

    def forward(self, z, labels):
        if labels is None or labels.shape != (len(z),):
            raise ValueError("Discriminator needs the requested condition of every image")
        h = self.hidden(z)
        return self.head(h).flatten() + (self.condition(labels) * h).sum(1)
