"""Train and resume a Wallaby policy against frozen evaluation networks."""

import copy
import gc
import json
import math
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from distributional_rl.config.imagenet import objective_config
from distributional_rl.data.wallaby import load_inputs
from distributional_rl.evaluation.imagenet import evaluate, plot_results
from distributional_rl.methods.imagenet import am_update, grpo_update
from distributional_rl.methods.sft import sft_update
from distributional_rl.models import imagenet as frozen_networks
from distributional_rl.rewards.imagenet import (
    Backbone,
    build_objective,
    frozen_report,
    load_discriminator,
    validate_discriminator,
)
from distributional_rl.runtime.imagenet import (
    atomic_json,
    atomic_torch,
    check_manifest,
    file_hash,
    isolated_rng,
    model_hash,
    print_eta,
    restore_rng,
    rng_state,
    seed_all,
    synchronize,
)
from distributional_rl.samplers.imagenet import DDPMSampler, condition_labels


def profile_microbatch(model, step_fn, cfg, device, label, work_items=None):
    if device.type != "cuda":
        return 4, {"label": label, "microbatch": 4, "device": "cpu"}
    state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    random_state = rng_state()
    records = []
    size = 4
    try:
        while size <= cfg.max_microbatch:
            model.load_state_dict(state)
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
            )
            try:
                torch.cuda.reset_peak_memory_stats(device)
                synchronize(device)
                started = time.perf_counter()
                step_fn(size, optimizer)
                synchronize(device)
                elapsed = time.perf_counter() - started
                peak = torch.cuda.max_memory_allocated(device)
                total = torch.cuda.get_device_properties(device).total_memory
                if peak > cfg.memory_fraction * total:
                    break
                records.append(
                    {
                        "microbatch": size,
                        "seconds": elapsed,
                        "examples_per_second": (size if work_items is None else work_items) / elapsed,
                        "peak_bytes": peak,
                    }
                )
                size *= 2
            except torch.cuda.OutOfMemoryError:
                model.zero_grad(set_to_none=True)
                break
            finally:
                del optimizer
                gc.collect()
                torch.cuda.empty_cache()
    finally:
        model.load_state_dict(state)
        model.zero_grad(set_to_none=True)
        restore_rng(random_state)
    if not records:
        raise RuntimeError(f"No safe microbatch for {label}")
    best_rate = max(row["examples_per_second"] for row in records)
    best = max(
        (row for row in records if row["examples_per_second"] >= 0.90 * best_rate),
        key=lambda row: row["microbatch"],
    )
    report = {"label": label, "selected": best, "trials": records}
    print(json.dumps(report, ensure_ascii=False))
    return best["microbatch"], report


def sample_cached(path, sampler, base, count, microbatch, seed, cfg=None):
    """Cached images of the base model with their labels, `cfg` sets the labels of a conditional run."""
    if path.exists():
        return torch.load(path, map_location=sampler.device, weights_only=True)
    with isolated_rng(seed):
        images = sampler.sample(
            base,
            base,
            count,
            microbatch,
            labels=condition_labels(cfg, count, sampler.device) if cfg is not None else None,
        )
    atomic_torch(path, images.cpu())
    return images


def profile_sampling(base, sampler, cfg):
    if sampler.device.type != "cuda":
        return 4, {"device": "cpu", "microbatch": 4}
    rows = []
    with isolated_rng(cfg.sampling_profile_seed):
        size = 4
        while size <= cfg.max_microbatch:
            try:
                torch.cuda.reset_peak_memory_stats(sampler.device)
                synchronize(sampler.device)
                start = time.perf_counter()
                sampler.sample(base, base, size, size, labels=condition_labels(cfg, size, sampler.device))
                synchronize(sampler.device)
                seconds = time.perf_counter() - start
                peak = torch.cuda.max_memory_allocated(sampler.device)
                total = torch.cuda.get_device_properties(sampler.device).total_memory
                if peak > cfg.memory_fraction * total:
                    break
                rows.append(
                    {
                        "microbatch": size,
                        "seconds": seconds,
                        "samples_per_second": size / seconds,
                        "peak_bytes": peak,
                    }
                )
            except torch.cuda.OutOfMemoryError:
                break
            finally:
                gc.collect()
                torch.cuda.empty_cache()
            size *= 2
    if not rows:
        raise RuntimeError("Not enough memory to sample even four images")
    best_rate = max(row["samples_per_second"] for row in rows)
    best = max(
        (row for row in rows if row["samples_per_second"] >= 0.90 * best_rate),
        key=lambda row: row["microbatch"],
    )
    return best["microbatch"], {"selected": best, "trials": rows}


def profile_policy(net, base, sampler, reward, data, cfg, method, sampling_microbatch):
    # Benchmark complete optimizer steps, with fixed effective batch and real VJPs.
    with isolated_rng(cfg.training_profile_seed):
        rollout = None
        if method != "sft":
            rollout = sampler.sample(
                net,
                base,
                cfg.rollout_size,
                sampling_microbatch,
                True,
                labels=condition_labels(cfg, cfg.rollout_size, sampler.device),
            )

        def step(size, optimizer):
            if method == "sft":
                sft_update(
                    net,
                    sampler,
                    data["target_x"],
                    optimizer,
                    cfg.rollout_size,
                    size,
                    cfg.max_grad_norm,
                    data.get("target_y"),
                )
            elif method.startswith("grpo_"):
                grpo_update(net, base, sampler, rollout, reward, optimizer, cfg, size)
            else:
                am_update(net, base, sampler, rollout, reward, optimizer, cfg, size)

        items = cfg.rollout_size * (1 if method == "sft" else min(cfg.training_times, sampler.num_actions))
        result = profile_microbatch(net, step, cfg, sampler.device, method, work_items=items)
    return result


def run_method(
    method,
    seed,
    base,
    sampler,
    features,
    evaluator,
    discriminator,
    data,
    cfg,
    root,
    base_statistics,
    calibration,
    sampling_microbatch,
):
    folder = root / f"{method}_seed{seed}"
    folder.mkdir(exist_ok=True)
    check_manifest(
        folder / "protocol.json",
        {
            "method": method,
            "seed": seed,
            "config": objective_config(cfg),
            "source_model_sha256": model_hash(base),
            "initialization": "same_frozen_noisy_checkpoint",
            "optimizer": "AdamW",
            "weight_decay": cfg.weight_decay,
            "schedule": "constant",
            "effective_sft_batch": cfg.rollout_size,
            "sampling_microbatch": sampling_microbatch,
            "reference_penalty": "mean_selected_transition_KL"
            if method.startswith("grpo")
            else "AM_control_cost"
            if method.startswith("am")
            else "none",
        },
    )
    report_path = folder / "report.json"
    if report_path.exists():
        report = json.loads(report_path.read_text())
        if report["complete"] and (folder / "uvit.pt").is_file():
            print(f"Already complete: {folder.name}")
            return report
    seed_all(seed)
    net = copy.deepcopy(base).requires_grad_(True).eval()
    reward = None
    if method != "sft":
        reward = build_objective(
            cfg=cfg,
            features=features,
            discriminator=discriminator,
            real=data["target_x"],
            base_statistics=base_statistics,
            calibration=calibration,
            labels=condition_labels(cfg, len(calibration), sampler.device),
            microbatch=sampling_microbatch,
        )
    checkpoint_path = folder / "checkpoint.pt"
    history, evaluations = [], []
    completed, updates, prior_seconds = 0, 0, 0.0
    saved = None
    if checkpoint_path.exists():
        saved = torch.load(checkpoint_path, map_location=sampler.device, weights_only=False)
        net.load_state_dict(saved["model"])
        microbatch, profile = saved["microbatch"], saved["profile"]
    else:
        profiling_started = time.perf_counter()
        microbatch, profile = profile_policy(
            net, base, sampler, reward, data, cfg, method, sampling_microbatch
        )
        prior_seconds = time.perf_counter() - profiling_started
    optimizer = torch.optim.AdamW(net.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    if saved is not None:
        optimizer.load_state_dict(saved["optimizer"])
        if reward is not None:
            reward.load_state_dict(saved["reward"])
        completed, updates = saved["iteration"], saved["optimizer_updates"]
        history, evaluations = saved["history"], saved["evaluations"]
        prior_seconds = saved["seconds_including_profile_eval_checkpoints"]
        restore_rng(saved["rng"])
        del saved
    start = time.perf_counter()
    last_saved = completed

    def save_checkpoint():
        nonlocal last_saved
        atomic_torch(
            checkpoint_path,
            {
                "model": net.state_dict(),
                "optimizer": optimizer.state_dict(),
                "iteration": completed,
                "optimizer_updates": updates,
                "rng": rng_state(),
                "reward": reward.state_dict() if reward is not None else None,
                "microbatch": microbatch,
                "profile": profile,
                "history": history,
                "evaluations": evaluations,
                "seconds_including_profile_eval_checkpoints": prior_seconds + time.perf_counter() - start,
            },
        )
        last_saved = completed

    atomic_json(
        report_path,
        {
            "complete": False,
            "status": "running",
            "iteration": completed,
            "last_saved_iteration": last_saved,
            "configured_iterations": cfg.iterations,
        },
    )
    try:
        for iteration in range(completed + 1, cfg.iterations + 1):
            synchronize(sampler.device)
            tick = time.perf_counter()
            if sampler.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(sampler.device)
            refresh_seconds = 0.0
            if reward is not None and reward.needs_refresh:
                if (iteration - 1) % cfg.stats_refresh_every == 0:
                    refresh_start = time.perf_counter()
                    buffer = sampler.sample(
                        net,
                        base,
                        cfg.stats_size,
                        sampling_microbatch,
                        labels=condition_labels(cfg, cfg.stats_size, sampler.device),
                    )
                    reward.refresh(buffer)
                    del buffer
                    synchronize(sampler.device)
                    refresh_seconds = time.perf_counter() - refresh_start
            sample_seconds = 0.0
            if method == "sft":
                row = sft_update(
                    net,
                    sampler,
                    data["target_x"],
                    optimizer,
                    cfg.rollout_size,
                    microbatch,
                    cfg.max_grad_norm,
                    data.get("target_y"),
                )
            else:
                sample_start = time.perf_counter()
                rollout = sampler.sample(
                    net,
                    base,
                    cfg.rollout_size,
                    sampling_microbatch,
                    True,
                    labels=condition_labels(cfg, cfg.rollout_size, sampler.device),
                )
                synchronize(sampler.device)
                sample_seconds = time.perf_counter() - sample_start
                update = grpo_update if method.startswith("grpo") else am_update
                row = update(net, base, sampler, rollout, reward, optimizer, cfg, microbatch)
                del rollout
            synchronize(sampler.device)
            completed = iteration
            updates += row.pop("optimizer_updates")
            row.update(
                {
                    "iteration": iteration,
                    "optimizer_updates": updates,
                    "seconds": time.perf_counter() - tick,
                    "statistics_seconds": refresh_seconds,
                    "rollout_seconds": sample_seconds,
                    "peak_bytes": torch.cuda.max_memory_allocated(sampler.device)
                    if sampler.device.type == "cuda"
                    else None,
                }
            )
            history.append(row)
            if iteration % cfg.eval_every == 0 or iteration == cfg.iterations:
                evaluations.append(
                    evaluate(
                        net,
                        base,
                        sampler,
                        evaluator,
                        data,
                        cfg,
                        sampling_microbatch,
                        folder,
                        iteration,
                        updates,
                    )
                )
            if iteration % cfg.save_every == 0 or iteration == cfg.iterations:
                save_checkpoint()
                atomic_json(
                    report_path,
                    {
                        "complete": False,
                        "status": "running",
                        "iteration": completed,
                        "optimizer_updates": updates,
                        "last_saved_iteration": last_saved,
                        "configured_iterations": cfg.iterations,
                    },
                )
            if iteration == 1 or iteration % cfg.save_every == 0:
                print(folder.name, row)
                # The first refresh makes the early estimate deliberately conservative.
                mean_step = sum(item["seconds"] for item in history) / len(history)
                eval_file = root / "base" / "eval_00000.json"
                eval_seconds = (
                    evaluations[-1]["seconds"]
                    if evaluations
                    else (json.loads(eval_file.read_text())["seconds"] if eval_file.exists() else mean_step)
                )
                remaining = cfg.iterations - iteration
                print_eta(
                    f"{folder.name}, обучение, оставшиеся оценки и экспорт",
                    remaining * mean_step + math.ceil(remaining / cfg.eval_every) * eval_seconds + 60,
                )
        if not evaluations or evaluations[-1]["iteration"] != cfg.iterations:
            evaluations.append(
                evaluate(
                    net, base, sampler, evaluator, data, cfg, sampling_microbatch, folder, completed, updates
                )
            )
        atomic_torch(folder / "uvit.pt", net.state_dict())
        atomic_json(
            folder / "sampler_manifest.json",
            {
                "sampler": "DDPM with the trailing grid of the U-ViT variance-preserving schedule",
                "timesteps": sampler.times.tolist(),
                "clip_x0": sampler.clip_x0,
                "terminal_decoder": "frozen_source_UViT_final_timestep",
                "source_checkpoint": cfg.checkpoint,
                "target_class": cfg.target_class,
                "source_model_sha256": model_hash(base),
                "epsilon_prediction": True,
                "requires_frozen_source_weights_for_inference": True,
            },
        )
        save_checkpoint()
        report = {
            "complete": True,
            "status": "complete",
            "method": method,
            "seed": seed,
            "iterations": completed,
            "configured_iterations": cfg.iterations,
            "optimizer_updates": updates,
            "schedule": "constant_lr",
            "seconds_including_profile_eval_checkpoints": prior_seconds + time.perf_counter() - start,
            "training_and_rollout_seconds": sum(row["seconds"] for row in history),
            "evaluation_seconds": sum(row["seconds"] for row in evaluations),
            "shared_reward_preparation_included": False,
            "sft_data_presentations": completed * cfg.rollout_size if method == "sft" else 0,
            "sft_effective_epochs": completed * cfg.rollout_size / len(data["target_x"])
            if method == "sft"
            else None,
            "history": history,
            "evaluations": evaluations,
            "profile": profile,
            "reward_scale": (
                next(iter(reward.scales.values())) if len(reward.components) == 1 else reward.scales
            )
            if reward is not None
            else None,
            "final_evaluation": evaluations[-1],
        }
        atomic_json(report_path, report)
        return report
    except BaseException as error:
        atomic_json(
            report_path,
            {
                "complete": False,
                "status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                "iteration": completed,
                "optimizer_updates": updates,
                "last_saved_iteration": last_saved,
                "configured_iterations": cfg.iterations,
                "error": repr(error),
                "resume_from": str(checkpoint_path) if checkpoint_path.exists() else "initialization",
            },
        )
        raise
    finally:
        optimizer, net = None, None
        gc.collect()
        if sampler.device.type == "cuda":
            torch.cuda.empty_cache()


def package_version(name):
    import importlib.metadata

    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def build_encoder(cfg, device):
    return frozen_networks.DinoV2RewardEncoder(
        repo=cfg.dinov2_repo, weights=cfg.dinov2_weights, arch=cfg.encoder_architecture, size=cfg.encoder_size
    ).to(device)


def build_backbone(*, encoder, classifier_name, microbatch, device):
    return Backbone(
        encoder=encoder,
        classifier=frozen_networks.ClassClassifier(name=classifier_name).to(device),
        microbatch=microbatch,
    )


@torch.no_grad()
def resolve_bandwidth(cfg, backbone, data):
    if not cfg.mmd_bandwidths:
        cfg.mmd_bandwidths = (
            frozen_networks.median_bandwidth(
                backbone(data["target_x"][: cfg.bandwidth_reference_limit]),
                reference_limit=cfg.bandwidth_reference_limit,
            ),
        )


def run_suite(cfg):
    if not torch.cuda.is_available():
        raise RuntimeError("Enable a GPU before running the experiment")
    device = torch.device("cuda")
    seed_all(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # These settings improve reproducibility, they do not guarantee bitwise identity across GPUs.
    started = time.perf_counter()
    print("GPU:", torch.cuda.get_device_name(device))
    root = Path(cfg.output_root) / cfg.experiment
    root.mkdir(parents=True, exist_ok=True)
    base, scheduler_config, data, provenance = load_inputs(cfg, device)
    if min(len(data["target_x"]), len(data["target_holdout_x"])) < 2:
        raise ValueError("Not enough target samples for training and held-out MMD")
    encoder = build_encoder(cfg, device)
    features = build_backbone(
        encoder=encoder, classifier_name=cfg.classifier, microbatch=cfg.feature_microbatch, device=device
    )
    evaluator = build_backbone(
        encoder=encoder,
        classifier_name=cfg.evaluator_classifier,
        microbatch=cfg.feature_microbatch,
        device=device,
    )
    resolve_bandwidth(cfg, evaluator, data)
    with torch.no_grad():
        networks = {
            "features": {
                "encoder": "CLS token of DINOv2 ViT-B/14, bicubic 224, unit vectors",
                "dimension": features.feature_dim,
                "model_sha256": model_hash(features.encoder),
                "mmd_bandwidths": list(cfg.mmd_bandwidths),
            },
            "reward_classifier": frozen_report(features, cfg.target_class, data),
            "independent_evaluator": frozen_report(evaluator, cfg.target_class, data),
        }
    print(json.dumps(networks, ensure_ascii=False))
    if cfg.distribution == "disc":
        networks["discriminator_head_sha256"] = file_hash(cfg.discriminator_head)
    environment = {
        "torch": torch.__version__,
        "numpy": np.__version__,
        "timm": package_version("timm"),
        "gpu": torch.cuda.get_device_name(device),
        "precision": "float32 policy, bfloat16 autocast inside the frozen encoders",
        "implementation": "imagenet64_distributional_rl_v1_2026_12_11",
    }
    check_manifest(
        root / "manifest.json",
        {
            "config": objective_config(cfg),
            "provenance": provenance,
            "scheduler": scheduler_config,
            "environment": environment,
            "frozen_networks": networks,
        },
    )
    # Base samples use fixed preparation/evaluation seeds and can be shared. Training reports
    # belong to a single run seed, including across invocations of the same recipe.
    (run,) = cfg.runs
    (seed,) = cfg.seeds
    run_folder = root / f"{run}_seed{seed}"
    run_folder.mkdir(exist_ok=True)
    atomic_json(
        run_folder / "suite_status.json",
        {"complete": False, "status": "preparing", "selected_methods": cfg.runs, "seeds": cfg.seeds},
    )
    aux = root / "auxiliary"
    aux.mkdir(exist_ok=True)
    sampler = DDPMSampler(**scheduler_config, steps=cfg.sampler_steps, device=device, clip_x0=cfg.clip_x0)
    profile_path = aux / "sampling_profile.json"
    if profile_path.exists():
        sampling_profile = json.loads(profile_path.read_text())
        sampling_microbatch = sampling_profile["selected"]["microbatch"]
    else:
        sampling_microbatch, sampling_profile = profile_sampling(base, sampler, cfg)
        atomic_json(profile_path, sampling_profile)
    print("Sampling microbatch:", sampling_microbatch)
    # Independent random streams for statistics, reward calibration, discriminator and evaluation.
    base_statistics = sample_cached(
        aux / "base_statistics.pt",
        sampler,
        base,
        cfg.stats_size,
        sampling_microbatch,
        cfg.statistics_seed,
        cfg,
    )
    calibration = sample_cached(
        aux / "reward_calibration.pt",
        sampler,
        base,
        cfg.calibration_size,
        sampling_microbatch,
        cfg.calibration_seed,
        cfg,
    )
    baseline_path = root / "base" / "eval_00000.json"
    if baseline_path.exists():
        baseline = json.loads(baseline_path.read_text())
    else:
        baseline = evaluate(
            base, base, sampler, evaluator, data, cfg, sampling_microbatch, root / "base", 0, 0
        )
    discriminator, discriminator_report = None, None
    if cfg.distribution == "disc":
        discriminator, discriminator_report = load_discriminator(cfg, features, device)
        fresh_fake = sample_cached(
            aux / "discriminator_holdout_fake.pt",
            sampler,
            base,
            cfg.stats_size,
            sampling_microbatch,
            cfg.discriminator_validation_seed,
            cfg,
        )
        discriminator_report["validation"] = validate_discriminator(
            discriminator, data["target_holdout_x"], fresh_fake, cfg.target_class
        )
        atomic_json(aux / "discriminator_report.json", discriminator_report)
        del fresh_fake
    preparation = {
        "current_invocation_seconds": time.perf_counter() - started,
        "frozen_networks": networks,
        "discriminator": discriminator_report,
        "sampling_profile": sampling_profile,
        "source_pretraining": {
            "checkpoint": Path(cfg.checkpoint).name,
            "sha256": provenance["source_checkpoint_sha256"],
            "source": "the official U-ViT-M/4 checkpoint of ImageNet64, not retrained here",
        },
        "note": "Cached auxiliary reports retain their original duration. Current invocation time includes cache reads.",
    }
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    atomic_json(aux / f"preparation_{stamp}.json", preparation)
    # Rollout and refresh costs are measurable now. AM and GRPO compute is still estimated.
    sampling_rate = sampling_profile["selected"]["samples_per_second"]
    sample_estimate = (
        cfg.iterations * cfg.rollout_size
        + math.ceil(cfg.iterations / cfg.stats_refresh_every) * cfg.stats_size
    )
    per_rl_method = (
        sample_estimate / sampling_rate + math.ceil(cfg.iterations / cfg.eval_every) * baseline["seconds"]
    )
    print_eta(
        "Оставшиеся ветки, оценки и экспорт, предварительно по скорости sampler",
        len(cfg.seeds)
        * sum(
            (
                2.5 * per_rl_method
                if method.startswith("am")
                else 1.5 * per_rl_method
                if method.startswith("grpo")
                else math.ceil(cfg.iterations / cfg.eval_every) * baseline["seconds"] + 300
            )
            for method in cfg.runs
        ),
        uncertainty=0.5,
    )
    report = run_method(
        run,
        seed,
        base,
        sampler,
        features,
        evaluator,
        discriminator,
        data,
        cfg,
        root,
        base_statistics,
        calibration,
        sampling_microbatch,
    )
    reports = [report]
    if not all(
        report["complete"]
        and report["iterations"] == cfg.iterations
        and report["final_evaluation"]["iteration"] == cfg.iterations
        for report in reports
    ):
        raise RuntimeError("Incomplete suite. Do not interpret it as a completed comparison")
    plot_results(run_folder, reports)
    summary = {
        "complete": True,
        "status": "complete",
        "config": asdict(cfg),
        "baseline": baseline,
        "preparation_report": str(aux / f"preparation_{stamp}.json"),
        "current_invocation_seconds": time.perf_counter() - started,
        "comparability": {
            "shared": [
                "source checkpoint",
                "target real data and its split",
                "sampler and frozen terminal decoder",
                "evaluation encoders and random inputs",
                "float32 policy",
                "constant learning rate",
            ],
            "different": [
                "objective and optimizer update count",
                "reward and advantage normalization",
                "reference regularization mechanism",
                "number of generated samples",
                "physical training microbatch",
                "total compute and preparation requirements",
            ],
            "controlled_equal_compute_ablation": False,
            "extra_label_access": "The class reward and the evaluator are ready ImageNet classifiers, "
            "the discriminator head was trained with the real train images of every class",
        },
        "runs": [
            {
                key: report[key]
                for key in [
                    "method",
                    "seed",
                    "iterations",
                    "optimizer_updates",
                    "training_and_rollout_seconds",
                    "evaluation_seconds",
                    "seconds_including_profile_eval_checkpoints",
                    "sft_effective_epochs",
                    "final_evaluation",
                ]
            }
            for report in reports
        ],
    }
    atomic_json(run_folder / "summary.json", summary)
    atomic_json(
        run_folder / "suite_status.json",
        {"complete": True, "status": "complete", "summary": str(run_folder / "summary.json")},
    )
    print("All configured training and evaluation stages finished:", run_folder / "summary.json")
    print("This is not an equal-time comparison. Check actual updates, durations and preparation costs.")
    return summary
