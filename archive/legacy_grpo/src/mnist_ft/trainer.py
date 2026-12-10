"""Stages 3/4: identical GRPO path, optional online discriminator reward."""

from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
import torch
from . import discriminator as disc
from .classifiers import load_shared, classifier_outputs
from .data import load_data, splits
from .diffusion import condition_labels, load_pipeline, sample_ddpm, save_pipeline, to_image01
from .grpo import combined_reward, group_advantages, policy_update
from .networks import OnlineDiscriminator
from .plotting import save_grid, training_plots
from .utils import (
    atomic_json,
    atomic_save,
    bind_run,
    compatible,
    load_checkpoint,
    restore_rng,
    rng_state,
    save_history,
    sha256,
    stream_seed,
    tree_hash,
)


def common_contract(c):
    root = Path(c["output"])
    pretrain = json.loads((root / "pretrain/COMPLETED.json").read_text())
    base_hash = tree_hash(root / "pretrain/pipeline")
    if base_hash != pretrain["pipeline_hash"]:
        raise ValueError("Base pipeline changed after completion")
    classifier_manifest = json.loads((root / "classifiers/manifest.json").read_text())
    if classifier_manifest["contract"]["dataset"] != sha256(c["data"]["path"]):
        raise ValueError("Classifiers were trained on a different dataset")
    if classifier_manifest["contract"]["seed"] != c["seed"]:
        raise ValueError("Classifier split seed differs")
    return {
        "protocol": "mnist-grpo-v1",
        "seed": c["seed"],
        "smoke": c["smoke"],
        "dataset": sha256(c["data"]["path"]),
        "base_pipeline": base_hash,
        "reward_classifier": sha256(root / "classifiers/reward.pt"),
        "evaluation_classifier": sha256(root / "classifiers/evaluation.pt"),
        "conditioning": {
            "conditional": c["model"]["conditional"],
            "classes": c["model"]["condition_classes"],
            "grouping": "same_label_within_group",
        },
        "evaluation": c["evaluation"],
    }


def run(c, device, experiment, resume=False, stop_after=None):
    if experiment not in ("baseline", "discriminator"):
        raise ValueError("Unknown experiment")
    cfg = c["rl"]
    lambda_dist = cfg["lambda_dist"] if experiment == "discriminator" else 0.0
    if experiment == "discriminator" and lambda_dist <= 0:
        raise ValueError("Discriminator experiment requires positive lambda_dist")
    common = common_contract(c)
    root = Path(c["output"])
    out = root / experiment
    expected = bind_run(
        out, {"common": common, "experiment": experiment, "rl": cfg, "effective_lambda": lambda_dist}
    )
    checkpoint = out / "checkpoints/latest.pt"
    if checkpoint.exists() and not resume:
        raise ValueError("RL checkpoint exists; use --resume or a new output directory")
    data = load_data(c["data"]["path"])
    split = splits(data, c["seed"])
    model, scheduler = load_pipeline(root / "pretrain/pipeline", device, c["model"]["conditional"])
    reward, evaluation = load_shared(c, device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]
    )
    scaler = torch.amp.GradScaler("cuda", enabled=cfg["use_amp"] and device.type == "cuda")
    discriminator = disc_optimizer = None
    if lambda_dist > 0:
        torch.manual_seed(stream_seed(c["seed"], 20000))
        discriminator = OnlineDiscriminator().to(device)
        disc_optimizer = torch.optim.AdamW(
            discriminator.parameters(),
            lr=cfg["discriminator_learning_rate"],
            weight_decay=cfg["discriminator_weight_decay"],
        )
    history, rewards_history, start, warmup_done = [], [], 1, False
    generated_images_total, warmup_seconds = 0, 0.0
    if resume and checkpoint.exists():
        state = load_checkpoint(checkpoint, device)
        compatible(state, expected)
        model.load_state_dict(state["policy"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        if discriminator is not None:
            discriminator.load_state_dict(state["discriminator"])
            disc_optimizer.load_state_dict(state["discriminator_optimizer"])
        history, rewards_history = state["history"], state["rewards_history"]
        start, warmup_done = state["iteration"] + 1, state["warmup_done"]
        restore_rng(state["rng"])
        generated_images_total = state["generated_images_total"]
        warmup_seconds = state["warmup_seconds"]
    (out / "monitor").mkdir(exist_ok=True)

    def sample(n, stream, steps=None, record=False, grouped=False):
        nonlocal generated_images_total
        generated_images_total += n
        labels = condition_labels(c, n, stream + 1000000, cfg["group_size"] if grouped else 1)
        return sample_ddpm(
            model,
            scheduler,
            n,
            steps or cfg["training_steps"],
            device,
            stream_seed(c["seed"], stream),
            batch_size=c["evaluation"]["batch_size"],
            record_trajectory=record,
            class_labels=labels,
            use_amp=cfg["use_amp"],
        )

    def save(iteration):
        atomic_save(
            {
                "signature": expected,
                "iteration": iteration,
                "policy": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "discriminator": discriminator.state_dict() if discriminator is not None else None,
                "discriminator_optimizer": disc_optimizer.state_dict()
                if disc_optimizer is not None
                else None,
                "warmup_done": warmup_done,
                "generated_images_total": generated_images_total,
                "warmup_seconds": warmup_seconds,
                "rng": rng_state(),
                "history": history,
                "rewards_history": rewards_history,
                "common": common,
            },
            checkpoint,
        )
        atomic_save(
            {
                "signature": expected,
                "iteration": iteration,
                "policy": model.state_dict(),
                "common": common,
                "generated_images_total": generated_images_total,
                "training_seconds": warmup_seconds + sum(row["iteration_seconds"] for row in history),
                "optimizer_steps": history[-1]["optimizer_steps_total"] if history else 0,
            },
            out / f"checkpoints/iteration_{iteration:05d}.pt",
        )
        if history:
            save_history(history, out / "history.csv")
            save_history(rewards_history, out / "reward_samples.csv")

    if discriminator is not None and not warmup_done:
        warmup_began = time.monotonic()
        batch = cfg["discriminator_batch_size"]
        pool_size = max(512, min(4096, 16 * batch))
        fake, _ = sample(pool_size, 20500)
        rng = np.random.default_rng(stream_seed(c["seed"], 20501))
        warmup_history = []
        for i in range(1, cfg["discriminator_warmup_steps"] + 1):
            selected = fake[rng.choice(pool_size, batch, replace=False)]
            real = disc.real_batch(data, split["discriminator_train"], batch, c["seed"], 22000 + i)
            warmup_history.append(disc.step(discriminator, disc_optimizer, selected, real, device))
        save_history(warmup_history, out / "discriminator_warmup.csv")
        warmup_seconds = time.monotonic() - warmup_began
        warmup_done = True
        save(0)
    for iteration in range(start, cfg["iterations"] + 1):
        began = time.monotonic()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        stats = {}
        if discriminator is not None:
            batch, updates = cfg["discriminator_batch_size"], cfg["discriminator_steps"]
            fake, _ = sample(batch * updates, 40000 + iteration)
            rows = []
            for i, selected in enumerate(fake.split(batch)):
                real = disc.real_batch(
                    data, split["discriminator_train"], batch, c["seed"], 50000 + iteration * 100 + i
                )
                rows.append(disc.step(discriminator, disc_optimizer, selected, real, device))
            stats.update(pd.DataFrame(rows).mean().to_dict())
        terminal, trajectory = sample(
            cfg["groups"] * cfg["group_size"], 70000 + iteration, record=True, grouped=True
        )
        with torch.no_grad():
            task_logits, _ = classifier_outputs(reward, terminal, device)
            task = (task_logits.argmax(1) >= 5).float()
            distribution = (
                disc.logits(discriminator, terminal, device)
                if discriminator is not None
                else torch.zeros_like(task)
            )
            combined = combined_reward(task, distribution, lambda_dist)
        advantages, std = group_advantages(
            combined, cfg["groups"], cfg["group_size"], cfg["advantage_epsilon"], cfg["advantage_clip"]
        )
        _, task_std = group_advantages(
            task, cfg["groups"], cfg["group_size"], cfg["advantage_epsilon"], cfg["advantage_clip"]
        )
        # Reward is detached; no backpropagation through either classifier or discriminator.
        stats.update(
            policy_update(model, scheduler, optimizer, scaler, trajectory, advantages, device, iteration, c)
        )
        for i in range(len(terminal)):
            rewards_history.append(
                {
                    "iteration": iteration,
                    "sample": i,
                    "group": i // cfg["group_size"],
                    "task_reward": float(task[i]),
                    "discriminator_logit": float(distribution[i]),
                    "combined_reward": float(combined[i]),
                    "advantage": float(advantages[i]),
                }
            )
        if iteration == 1 or iteration % cfg["monitor_every"] == 0 or iteration == cfg["iterations"]:
            samples, _ = sample(cfg["monitor_samples"], 60000, steps=c["evaluation"]["steps"])
            r, _ = classifier_outputs(reward, samples, device)
            e, _ = classifier_outputs(evaluation, samples, device)
            masses = torch.bincount(e.argmax(1), minlength=10).float() / len(samples)
            entropy = float(-(masses[masses > 0] * masses[masses > 0].log()).sum())
            stats.update(
                reward_success=float((r.argmax(1) >= 5).float().mean()),
                evaluation_success=float((e.argmax(1) >= 5).float().mean()),
                effective_modes=float(np.exp(entropy)),
            )
            np.save(out / f"monitor/samples_{iteration:05d}.npy", to_image01(samples).numpy())
            save_grid(
                to_image01(samples),
                out / f"monitor/grid_{iteration:05d}.png",
                f"{experiment} iteration {iteration}",
            )
            if discriminator is not None:
                fake, _ = sample(cfg["discriminator_batch_size"], 45000 + iteration)
                count = min(len(fake), len(split["discriminator_val"]))
                real = disc.real_batch(data, split["discriminator_val"], count, c["seed"], 46000 + iteration)
                validation, real_logits, fake_logits = disc.validate(
                    discriminator, fake[:count], real, device
                )
                stats.update(validation)
                np.savez_compressed(
                    out / f"monitor/discriminator_{iteration:05d}.npz",
                    real=real_logits.numpy(),
                    fake=fake_logits.numpy(),
                )
        history.append(
            {
                "iteration": iteration,
                "task_reward_mean": float(task.mean()),
                "discriminator_logit_mean": float(distribution.mean()),
                "combined_reward_mean": float(combined.mean()),
                "task_active_groups": float((task_std > cfg["advantage_epsilon"]).float().mean()),
                "combined_active_groups": float((std > cfg["advantage_epsilon"]).float().mean()),
                "lambda_dist": lambda_dist,
                "iteration_seconds": time.monotonic() - began,
                "generated_images_total": generated_images_total,
                "optimizer_steps_total": iteration
                * cfg["policy_epochs"]
                * (
                    (
                        min(len(trajectory["t"]), cfg["transitions_per_epoch"])
                        + cfg["transition_minibatch"]
                        - 1
                    )
                    // cfg["transition_minibatch"]
                ),
                "gpu_memory_gb": torch.cuda.max_memory_allocated(device) / 2**30
                if device.type == "cuda"
                else 0.0,
                **stats,
            }
        )
        print(experiment, history[-1], flush=True)
        if (
            iteration == 1
            or iteration % cfg["checkpoint_every"] == 0
            or iteration == cfg["iterations"]
            or iteration == stop_after
        ):
            save(iteration)
        if stop_after is not None and iteration >= stop_after and iteration < cfg["iterations"]:
            training_plots(out)
            return
    # Restoring a completed run also repairs a missing final pipeline after a crash.
    save_pipeline(model.eval(), scheduler, out / "final_pipeline")
    atomic_json(
        {
            "signature": expected,
            "iterations": cfg["iterations"],
            "common": common,
            "final_pipeline": tree_hash(out / "final_pipeline"),
            "generated_images_total": generated_images_total,
            "warmup_seconds": warmup_seconds,
            "training_seconds": warmup_seconds + sum(row["iteration_seconds"] for row in history),
        },
        out / "COMPLETED.json",
    )
    training_plots(out)
