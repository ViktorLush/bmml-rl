"""One lifecycle for GRPO, lean AM and SFT; algorithms and rewards are independent."""

import copy
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from configs import dump_config
from distributional_rl.config.mnist import Config
from distributional_rl.evaluation.mnist import evaluate_model
from distributional_rl.methods.adjoint_matching import am_update
from distributional_rl.methods.grpo import grpo_update
from distributional_rl.methods.sft import sft_update
from distributional_rl.reporting.logging import RunLogger, scalar_stats
from distributional_rl.runtime.mnist import (
    atomic_json,
    atomic_save,
    bind_run,
    chunks,
    file_lock,
    isolated_rng,
    restore_rng,
    rng_state,
    signature,
    stream_seed,
    synchronize,
)
from distributional_rl.samplers.mnist import balanced_labels, export_model, rollout_labels
from distributional_rl.training.mnist_operations import (
    backup_latest,
    checkpoint_estimate,
    recover_latest,
    require_disk,
)
from distributional_rl.training.mnist_preparation import load_shared
from distributional_rl.training.mnist_profiling import ComputeMeter, optimizer_config, profile_policy


def run(c: Config, device, stop_after=None):
    root = Path(c.output) / "runs" / c.experiment
    root.mkdir(parents=True, exist_ok=True)
    with file_lock(root / ".run.lock"):
        try:
            return _run(c, device, root, stop_after)
        except BaseException as error:
            path = root / "status.json"
            status = json.loads(path.read_text()) if path.exists() else {}
            status.update(
                status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                error=repr(error),
                oom=isinstance(error, torch.cuda.OutOfMemoryError),
            )
            atomic_json(status, path)
            raise


def _run(c, device, root, stop_after):
    shared = load_shared(c, device)
    spec = c.specs[c.experiment]
    shared_sig = signature(shared.manifest)
    contract = {
        "protocol": "conditional_AM_source_v2",
        "shared_signature": shared_sig,
        "experiment": spec,
        "scientific_config": shared.manifest["scientific_config"],
        "sampler": shared.manifest["files"]["sampler_manifest.json"],
        "reference": shared.manifest["source_model_sha256"],
    }
    if "grpo" not in shared.manifest["scientific_config"]:
        contract["method"] = c.methods[c.experiment]
    expected = bind_run(root, contract)
    status_path = root / "status.json"
    completion = root / "completion.json"
    if completion.exists():
        saved = json.loads(completion.read_text())
        if saved["signature"] != expected:
            raise ValueError("Completed run has a different scientific protocol")
        if model_hash_from_export(root / "final_model") != saved["final_model_sha256"]:
            raise ValueError("Completed model export changed")
        return {**saved, "status": "skipped_completed", "experiment": c.experiment}
    logger = RunLogger(root)
    for name in ("checkpoints", "samples", "evaluation", "figures"):
        (root / name).mkdir(exist_ok=True)
    (root / "config.yaml").write_text(dump_config(c.to_dict()))
    net = copy.deepcopy(shared.base).requires_grad_(True).float().eval()
    reward = shared.reward(spec, c)
    cfg = optimizer_config(c, spec)
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=c.training["learning_rate"], weight_decay=c.training["weight_decay"]
    )
    latest = root / "checkpoints/latest.pt"
    start = 1
    updates = 0
    prior_seconds = 0.0
    last_saved = 0
    generated_total = 0
    saved = None
    meter = ComputeMeter(net, shared.base)
    backward = {"policy_backward_calls": 0, "reference_backward_calls": 0}
    if latest.exists() or latest.with_name("previous.pt").exists():
        if not c.runner["resume"]:
            raise ValueError("Incomplete run exists; set RESUME=True to continue it")
        saved = recover_latest(latest, device)
        if saved["signature"] != expected or saved["shared_signature"] != shared_sig:
            raise ValueError("Checkpoint scientific configuration or shared inputs changed")
        net.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        reward.load_state_dict(saved["reward"])
        restore_rng(saved["rng"])
        logger.restore(saved["histories"])
        start = saved["iteration"] + 1
        last_saved = saved["iteration"]
        updates = saved["optimizer_updates"]
        prior_seconds = saved["elapsed_seconds"]
        generated_total = saved["generated_images"]
        meter.counts = saved["forward_counts"]
        backward = saved["backward_counts"]
        microbatch = min(saved["microbatch"], c.hardware["max_microbatch"])
        profile = saved["profile"]
        # Evaluation writes completed after the last committed policy must be replayed.
        for path in (root / "evaluation").glob("iteration_*"):
            if int(path.name.split("_")[1]) > last_saved:
                destination = root / "recovery" / path.name
                destination.parent.mkdir(exist_ok=True)
                if destination.exists():
                    shutil.rmtree(destination)
                shutil.move(str(path), destination)
        logger.event("Resume", iteration=last_saved, physical_microbatch=microbatch)
    else:
        meter.phase = "profiling"
        profile_started = time.perf_counter()
        microbatch, profile = profile_policy(c, spec, net, shared, reward)
        prior_seconds = time.perf_counter() - profile_started
        # Profiling forwards are counted separately from training forwards.
        logger.event(
            "Initialized",
            experiment=c.experiment,
            device=str(device),
            gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            cuda_visible_devices=__import__("os").environ.get("CUDA_VISIBLE_DEVICES"),
            profile=profile,
        )
    began = time.perf_counter()
    completed = start - 1

    def compute_summary():
        total = prior_seconds + time.perf_counter() - began
        return {
            "wall_clock_seconds": total,
            "gpu_hours": total / 3600 if device.type == "cuda" else None,
            "generated_images": generated_total,
            "optimizer_updates": updates,
            **meter.totals(),
            **backward,
            "peak_gpu_bytes": max(
                [r.get("peak_gpu_bytes") or 0 for r in logger.histories["compute"]], default=0
            )
            if device.type == "cuda"
            else None,
        }

    def save(iteration):
        nonlocal last_saved
        synchronize(device)
        payload = {
            "signature": expected,
            "shared_signature": shared_sig,
            "iteration": iteration,
            "model": net.state_dict(),
            "optimizer": optimizer.state_dict(),
            "optimizer_updates": updates,
            "rng": rng_state(),
            "reward": reward.state_dict(),
            "histories": logger.histories,
            "config": c.to_dict(),
            "sampler_manifest": contract["sampler"],
            "reference_model_hash": contract["reference"],
            "elapsed_seconds": prior_seconds + time.perf_counter() - began,
            "generated_images": generated_total,
            "forward_counts": meter.counts,
            "backward_counts": backward,
            "microbatch": microbatch,
            "profile": profile,
            "compute_summary": compute_summary(),
        }
        require_disk(c, root, checkpoint_estimate(net, logger.histories), "checkpoint")
        backup_latest(latest)
        atomic_save(payload, latest)
        snapshot = {
            k: payload[k]
            for k in (
                "signature",
                "shared_signature",
                "iteration",
                "model",
                "optimizer_updates",
                "reward",
                "compute_summary",
                "sampler_manifest",
                "reference_model_hash",
            )
        }
        atomic_save(snapshot, root / f"checkpoints/iteration_{iteration:05d}.pt")
        last_saved = iteration

    def evaluate(iteration):
        nonlocal generated_total
        meter.phase = "evaluation"
        folder = root / "evaluation" / f"iteration_{iteration:05d}"
        existed = (folder / "completion.json").exists()
        report = evaluate_model(c, shared, net, folder, iteration, updates, reward, compute_summary())
        if not existed:
            generated_total += c.evaluation["samples"]
        logger.append("evaluation", report)
        atomic_json(
            {
                "fixed_seed": c.evaluation["seed"],
                "entries": [
                    {
                        "iteration": r["iteration"],
                        "path": f"../evaluation/iteration_{r['iteration']:05d}/samples",
                    }
                    for r in logger.histories["evaluation"]
                ],
            },
            root / "samples/index.json",
        )

    try:
        if saved is None:
            evaluate(0)
            save(0)
        atomic_json(
            {
                "status": "running",
                "iteration": completed,
                "last_saved_iteration": last_saved,
                "signature": expected,
            },
            status_path,
        )
        for iteration in range(start, c.training["iterations"] + 1):
            synchronize(device)
            tick = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            refresh_seconds = 0.0
            sampling_seconds = 0.0
            count_this_iteration = 0
            if (
                spec["distribution"] in ("mmd", "gkl")
                and (iteration - 1) % c.statistics["refresh_every"] == 0
            ):
                meter.phase = "statistics"
                t = time.perf_counter()
                cond = balanced_labels(
                    c.statistics["buffer_size"], classes=c.model["target_classes"], device=device
                )
                with isolated_rng(stream_seed(c.seed, 100000 + iteration)):
                    buffer = shared.sampler.sample(
                        net, shared.base, len(cond), shared.microbatch, labels=cond
                    )
                reward.refresh(buffer, cond, iteration, shared.microbatch)
                count_this_iteration += len(cond)
                generated_total += len(cond)
                del buffer
                synchronize(device)
                refresh_seconds = time.perf_counter() - t
            rollout = None
            if spec["optimizer"] != "sft":
                meter.phase = "rollout"
                t = time.perf_counter()
                conditions = rollout_labels(c, iteration, device)
                with isolated_rng(stream_seed(c.seed, 200000 + iteration)):
                    rollout = shared.sampler.sample(
                        net, shared.base, len(conditions), shared.microbatch, True, labels=conditions
                    )
                count_this_iteration += len(conditions)
                generated_total += len(conditions)
                synchronize(device)
                sampling_seconds = time.perf_counter() - t
                with torch.no_grad():
                    task = []
                    distribution = []
                    combined = []
                    for part in chunks(len(conditions), microbatch):
                        a, b = reward.components(rollout["images"][part], conditions[part])
                        task.append(a)
                        if b is not None:
                            distribution.append(b)
                        combined.append(reward(rollout["images"][part], conditions[part]))
                    task = torch.cat(task)
                    dist = torch.cat(distribution) if distribution else None
                    combined = torch.cat(combined)
                    calibrated_task = task / reward.calibration["class"]
                    calibrated_dist = (
                        dist / reward.calibration[spec["distribution"]] if dist is not None else None
                    )
                    corr = (
                        float(torch.corrcoef(torch.stack([task, dist]))[0, 1])
                        if dist is not None and task.std() > 0 and dist.std() > 0
                        else None
                    )
                reward_rows = []
                for j in range(len(conditions)):
                    reward_rows.append(
                        {
                            "iteration": iteration,
                            "sample": j,
                            "condition": int(conditions[j]),
                            "raw_task": float(task[j]),
                            "raw_distribution": float(dist[j]) if dist is not None else None,
                            "calibrated_task": float(calibrated_task[j]),
                            "calibrated_distribution": float(calibrated_dist[j])
                            if calibrated_dist is not None
                            else None,
                            "combined_reward": float(combined[j]),
                        }
                    )
                logger.append("reward_samples", reward_rows)
                reward_stats = {
                    **scalar_stats(task, "raw_task"),
                    **scalar_stats(dist, "raw_distribution"),
                    **scalar_stats(calibrated_task, "calibrated_task"),
                    **scalar_stats(calibrated_dist, "calibrated_distribution"),
                    **scalar_stats(
                        calibrated_dist * spec["distribution_weight"]
                        if calibrated_dist is not None
                        else None,
                        "weighted_distribution",
                    ),
                    **scalar_stats(combined, "combined_reward"),
                    "reward_correlation": corr,
                    "discriminator_saturation": float((dist.abs() > 10).float().mean())
                    if spec["distribution"] == "disc"
                    else None,
                }
            else:
                reward_stats = {}
            meter.phase = "optimization"
            t = time.perf_counter()
            with isolated_rng(stream_seed(c.seed, 300000 + iteration)):
                if spec["optimizer"] == "sft":
                    row = sft_update(
                        net,
                        shared.sampler,
                        shared.training_data["target_x"],
                        optimizer,
                        c.training["rollout_size"],
                        microbatch,
                        c.training["max_grad_norm"],
                        shared.training_data["target_y"],
                    )
                else:
                    update = grpo_update if spec["optimizer"] == "grpo" else am_update
                    row = update(
                        net, shared.base, shared.sampler, rollout, reward, optimizer, cfg, microbatch
                    )
            synchronize(device)
            update_seconds = time.perf_counter() - t
            updates += row.pop("optimizer_updates")
            completed = iteration
            for key in backward:
                backward[key] += row.get(key, 0)
            duration = time.perf_counter() - tick
            compute = {
                "iteration": iteration,
                "iteration_seconds": duration,
                "sampling_seconds": sampling_seconds,
                "statistics_seconds": refresh_seconds,
                "policy_update_seconds": update_seconds,
                "adjoint_seconds": row.get("adjoint_seconds"),
                "generated_images": count_this_iteration,
                "generated_images_total": generated_total,
                "optimizer_updates": updates,
                "peak_gpu_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
                "wall_clock_seconds": prior_seconds + time.perf_counter() - began,
                **meter.totals(),
                **backward,
            }
            logger.append("compute", compute)
            logger.append(
                "training",
                {
                    "iteration": iteration,
                    "optimizer_updates": updates,
                    "learning_rate": optimizer.param_groups[0]["lr"],
                    "non_finite_values": 0,
                    **reward_stats,
                    **row,
                },
            )
            if rollout is not None:
                del rollout
            if iteration % c.evaluation["every"] == 0 or iteration == c.training["iterations"]:
                evaluate(iteration)
            if (
                iteration % c.checkpoint["every"] == 0
                or iteration == c.training["iterations"]
                or iteration == stop_after
            ):
                save(iteration)
            atomic_json(
                {
                    "status": "running",
                    "iteration": iteration,
                    "last_saved_iteration": last_saved,
                    "optimizer_updates": updates,
                    "signature": expected,
                },
                status_path,
            )
            if iteration == 1 or iteration % c.checkpoint["every"] == 0:
                measured = logger.histories["compute"]
                avg = float(np.mean([r["iteration_seconds"] - r["statistics_seconds"] for r in measured]))
                refresh = [r["statistics_seconds"] for r in measured if r["statistics_seconds"] > 0]
                refresh_avg = float(np.mean(refresh)) if refresh else 0.0
                eval_cost = float(np.mean([r["evaluation_seconds"] for r in logger.histories["evaluation"]]))
                remaining = c.training["iterations"] - iteration
                refresh_count = (
                    sum(
                        (j - 1) % c.statistics["refresh_every"] == 0
                        for j in range(iteration + 1, c.training["iterations"] + 1)
                    )
                    if spec["distribution"] in ("mmd", "gkl")
                    else 0
                )
                eval_count = sum(
                    j % c.evaluation["every"] == 0 or j == c.training["iterations"]
                    for j in range(iteration + 1, c.training["iterations"] + 1)
                )
                logger.event(
                    "Progress",
                    iteration=iteration,
                    optimizer_updates=updates,
                    estimated_remaining_seconds=remaining * avg
                    + refresh_count * refresh_avg
                    + eval_count * eval_cost,
                    eta_basis="measured iteration and evaluation durations; descriptive estimate",
                )
            if stop_after is not None and iteration >= stop_after and iteration < c.training["iterations"]:
                atomic_json(
                    {"status": "interrupted", "iteration": iteration, "last_saved_iteration": last_saved},
                    status_path,
                )
                return {"status": "interrupted", "iteration": iteration}
        require_disk(c, root, purpose="final model export")
        export_model(net, shared.base, shared.sampler, shared.schedule, root / "final_model")
        result = {
            "status": "complete",
            "signature": expected,
            "experiment": c.experiment,
            "iteration": completed,
            "optimizer_updates": updates,
            "final_model_sha256": model_hash_from_export(root / "final_model"),
            "compute": compute_summary(),
        }
        atomic_json(result, completion)
        atomic_json(result, status_path)
        logger.event("Completed", **result)
        return result
    except BaseException as error:
        atomic_json(
            {
                "status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                "iteration": completed,
                "last_saved_iteration": last_saved,
                "error": repr(error),
                "signature": expected,
                "physical_microbatch": microbatch,
                "sampling_microbatch": shared.microbatch,
                "oom": isinstance(error, torch.cuda.OutOfMemoryError),
            },
            status_path,
        )
        logger.event("Failure", iteration=completed, error=repr(error))
        raise
    finally:
        meter.close()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def model_hash_from_export(folder):
    from distributional_rl.runtime.mnist import tree_hash

    return tree_hash(folder)
