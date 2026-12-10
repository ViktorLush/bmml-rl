"""Validate supplied real NPZ/checkpoint and record numerical sampler diagnostics, not RL results."""

import argparse
import json
from pathlib import Path
import torch
from mnist_ft.data import load_data, splits
from mnist_ft.diffusion import load_pipeline, sample_ddpm, ddpm_posterior, transition_log_prob, model_epsilon
from mnist_ft.utils import atomic_json, sha256, tree_hash


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--pipeline", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    data = load_data(args.data)
    split = splits(data, 42)
    device = torch.device("cpu")
    model, scheduler = load_pipeline(args.pipeline, device, conditional=False)
    images, trajectory = sample_ddpm(
        model, scheduler, 4, 10, device, 42, record_trajectory=True, use_amp=False
    )
    with torch.no_grad():
        mean, var = ddpm_posterior(
            model, scheduler, trajectory["x"], trajectory["t"], trajectory["previous_t"], device, False
        )
        logp = transition_log_prob(trajectory["next"], mean, var)
        likelihood_error = float((logp - trajectory["old_logp"]).abs().max())
        x = trajectory["x"][:4]
        t, prev = int(trajectory["t"][0]), int(trajectory["previous_t"][0])
        eps = model_epsilon(model, x, t, device, False)
        mean, var = ddpm_posterior(model, scheduler, x, t, prev, device, False)
        g = torch.Generator().manual_seed(7)
        expected = scheduler.step(eps, t, x, generator=g).prev_sample
        g = torch.Generator().manual_seed(7)
        actual = mean + var.sqrt() * torch.randn(x.shape, generator=g)
        scheduler_error = float((actual - expected).abs().max())
    assert likelihood_error < 0.01
    assert scheduler_error < 0.0002
    assert data["clean"].shape == (70000, 28, 28)
    assert int(data["is_corrupted"].sum()) == 56000
    assert int(data["source_is_test"].sum()) == 10000
    report = {
        "kind": "input_and_numerical_audit_only",
        "device": "cpu",
        "torch": torch.__version__,
        "dataset_sha256": sha256(args.data),
        "pipeline_tree_sha256": tree_hash(args.pipeline),
        "metadata": json.loads(str(data["metadata_json"])),
        "source_count": len(data["labels"]),
        "corrupted_count": int(data["is_corrupted"].sum()),
        "split_sizes": {k: len(v) for k, v in split.items()},
        "model_parameters": sum(p.numel() for p in model.parameters()),
        "finite_samples": bool(torch.isfinite(images).all()),
        "steps": 10,
        "samples": 4,
        "stochastic_transitions": len(trajectory["t"]),
        "likelihood_max_abs_error": likelihood_error,
        "scheduler_step_max_abs_error": scheduler_error,
        "limitation": "No scientific RL training/evaluation was performed by this audit.",
    }
    atomic_json(report, args.output)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
