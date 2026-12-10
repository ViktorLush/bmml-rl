import torch
import pytest
from mnist_ft.diffusion import (
    build_model,
    build_scheduler,
    condition_labels,
    ddpm_posterior,
    sample_ddpm,
    transition_log_prob,
    model_epsilon,
)


@pytest.mark.parametrize("conditional", [True, False])
def test_scheduler_likelihood_and_gradient(config, conditional):
    config["model"]["conditional"] = conditional
    model, scheduler = build_model(config), build_scheduler(config)
    device = torch.device("cpu")
    labels = condition_labels(config, 4, 1, group_size=2)
    if conditional:
        assert labels[0] == labels[1] and labels[2] == labels[3]
    images, trajectory = sample_ddpm(
        model, scheduler, 4, 4, device, 44, record_trajectory=True, class_labels=labels, use_amp=False
    )
    assert images.shape == (4, 1, 28, 28)
    assert len(trajectory["t"]) == 4 * 3
    assert (trajectory["previous_t"] >= 0).all()
    assert (trajectory["t"] != 0).all()
    for t, previous in [(15, 10), (10, 5), (5, 0), (0, -1)]:
        x = torch.randn(4, 1, 28, 28)
        epsilon = model_epsilon(model, x, t, device, False, labels)
        mean, var = ddpm_posterior(model, scheduler, x, t, previous, device, False, labels)
        g = torch.Generator().manual_seed(7)
        expected = scheduler.step(epsilon, t, x, generator=g).prev_sample
        g = torch.Generator().manual_seed(7)
        actual = mean + var.sqrt() * torch.randn(x.shape, generator=g) if previous >= 0 else mean
        assert torch.allclose(actual, expected, rtol=2e-4, atol=2e-4)
    labels_t = trajectory.get("class_labels")
    mean, var = ddpm_posterior(
        model, scheduler, trajectory["x"], trajectory["t"], trajectory["previous_t"], device, False, labels_t
    )
    logp = transition_log_prob(trajectory["next"], mean, var)
    assert torch.allclose(logp.detach(), trajectory["old_logp"], atol=0.002, rtol=0.0002)
    ratio = (logp - trajectory["old_logp"]).clamp(-20, 20).exp()
    assert torch.allclose(ratio.detach(), torch.ones_like(ratio), atol=0.003)
    logp.mean().backward()
    assert any(p.grad is not None and p.grad.abs().max() > 0 for p in model.parameters())


def test_missing_conditions_fail(config):
    model, scheduler = build_model(config), build_scheduler(config)
    with pytest.raises(ValueError, match="class_labels"):
        sample_ddpm(model, scheduler, 2, 4, torch.device("cpu"), 42)
