"""Operational checks and recoverable storage; no changes to scientific budgets."""

import json
import os
import shutil
from pathlib import Path

import torch

from distributional_rl.runtime.mnist import atomic_json, load_checkpoint

GIB = 1024**3


def require_disk(c, path, additional_bytes=0, purpose="write") -> int:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(path).free
    reserve = 0 if c.smoke else int(c.runner["min_free_gb"] * GIB)
    if free < reserve + additional_bytes:
        raise OSError(
            f"Insufficient disk space for {purpose}: {free / GIB:.2f} GiB free; need {(reserve + additional_bytes) / GIB:.2f} GiB including reserve. Existing results are retained."
        )
    return free


def storage_plan(c, model) -> dict:
    """Uncompressed planning estimate, not a measured benchmark or disk-space guarantee."""
    weights = sum(p.numel() * p.element_size() for p in model.parameters())
    snapshots = 1 + c.training["iterations"] // c.checkpoint["every"]
    snapshots += int(c.training["iterations"] % c.checkpoint["every"] != 0)
    evaluations = 1 + c.training["iterations"] // c.evaluation["every"]
    evaluations += int(c.training["iterations"] % c.evaluation["every"] != 0)
    numeric_eval = c.evaluation["samples"] * (2 * 28 * 28 * 4 + 2 * 36 * 4 + 256)
    per_run = (
        snapshots * (weights + 256 * 1024) + 2 * (3 * weights + 16 * 1024**2) + evaluations * numeric_eval
    )
    payload = len(c.experiments) * per_run + 256 * 1024**2
    graphics_allowance = 1024**3 if not c.smoke else 0
    compact = len(c.experiments) * evaluations * numeric_eval + graphics_allowance + 256 * 1024**2
    remaining = 2 * (payload + graphics_allowance) + compact
    free = require_disk(c, c.output, 0 if c.smoke else 256 * 1024**2, purpose="suite preflight")
    report = {
        "kind": "uncompressed_planning_estimate_not_runtime_benchmark",
        "free_bytes": free,
        "model_weight_bytes": weights,
        "experiments": len(c.experiments),
        "estimated_results_bytes": payload + graphics_allowance,
        "estimated_total_with_both_archives_bytes": remaining,
        "reserve_bytes": 0 if c.smoke else int(c.runner["min_free_gb"] * GIB),
        "planning_headroom_sufficient": free
        >= remaining + (0 if c.smoke else int(c.runner["min_free_gb"] * GIB)),
        "note": "Compression, histories and vector plots affect actual size. Every checkpoint/export checks live free space. Existing files are never deleted automatically.",
    }
    atomic_json(report, Path(c.output) / "storage_plan.json")
    if not report["planning_headroom_sufficient"]:
        print(
            "DISK SPACE: estimated full suite plus both archives may exceed free space; see storage_plan.json",
            flush=True,
        )
    return report


def backup_latest(path):
    path = Path(path)
    if path.exists():
        backup = path.with_name("previous.pt")
        pending = backup.with_suffix(".pt.pending")
        shutil.copyfile(path, pending)
        os.replace(pending, backup)


def recover_latest(path, device="cpu"):
    """Fall back to the previous complete resume state, preserving an unreadable latest file."""
    path = Path(path)
    try:
        return load_checkpoint(path, device)
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as error:
        # Deserialization can raise pickle.UnpicklingError or version-specific errors.
        previous = path.with_name("previous.pt")
        if not previous.exists():
            raise
        state = load_checkpoint(previous, device)
        recovery = path.parent.parent / "recovery"
        recovery.mkdir(exist_ok=True)
        bad = recovery / "unreadable_latest.pt"
        if path.exists():
            shutil.copyfile(path, bad)
        shutil.copyfile(previous, path)
        atomic_json(
            {
                "reason": repr(error),
                "restored_from": "checkpoints/previous.pt",
                "restored_iteration": state["iteration"],
            },
            recovery / "checkpoint_recovery.json",
        )
        return state


def checkpoint_estimate(model, histories) -> int:
    weights = sum(p.numel() * p.element_size() for p in model.parameters())
    return 8 * weights + len(json.dumps(histories, default=str).encode()) * 2 + 16 * 1024**2
