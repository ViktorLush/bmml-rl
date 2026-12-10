"""Balanced clean-real/current-fake BCE. Fake samples are detached from policy."""

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from .utils import stream_seed


def real_batch(data, indices, n, seed, stream):
    rng = np.random.default_rng(stream_seed(seed, stream))
    ids = rng.choice(indices, n, replace=False)
    return torch.from_numpy(data["clean"][ids].copy()).unsqueeze(1).float() / 127.5 - 1


@torch.no_grad()
def logits(model, images, device):
    model.eval()
    return torch.cat([model(x.to(device)).float().cpu() for x in images.split(512)])


def step(model, optimizer, fake, real, device):
    model.train()
    if len(real) != len(fake):
        raise ValueError("Discriminator minibatches must be balanced")
    n = len(real)
    x = torch.cat([real, fake.detach()]).to(device)
    y = torch.cat([torch.ones(n), torch.zeros(n)]).to(device)
    optimizer.zero_grad(set_to_none=True)
    output = model(x)
    loss = F.binary_cross_entropy_with_logits(output.float(), y)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    optimizer.step()
    return {
        "discriminator_loss": float(loss.detach()),
        "discriminator_accuracy": float(((output.detach() >= 0) == y.bool()).float().mean()),
        "discriminator_auc": float(roc_auc_score(y.cpu().numpy(), output.detach().cpu().numpy())),
        "discriminator_gradient_norm": float(norm),
        "real_logit_mean": float(output[:n].detach().mean()),
        "fake_logit_mean": float(output[n:].detach().mean()),
    }


@torch.no_grad()
def validate(model, fake, real, device):
    r, f = logits(model, real, device), logits(model, fake, device)
    y = np.r_[np.ones(len(r)), np.zeros(len(f))]
    values = torch.cat([r, f])
    return (
        {
            "disc_val_auc": float(roc_auc_score(y, values.numpy())),
            "disc_val_loss": float(F.binary_cross_entropy_with_logits(values, torch.tensor(y).float())),
            "disc_logit_saturation_fraction": float((values.abs() > 10).float().mean()),
        },
        r,
        f,
    )
