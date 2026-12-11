"""Atomic artifacts, explicit RNG streams, and content-based provenance."""

import hashlib
import importlib.metadata
import json
import os
import platform
import random
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from distributional_rl.runtime.torch import chunks as chunks
from distributional_rl.runtime.torch import require_finite as require_finite
from distributional_rl.runtime.torch import synchronize as synchronize


def stream_seed(seed, stream):
    return int(np.random.SeedSequence([seed, int(stream)]).generate_state(1, dtype=np.uint32)[0])


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def tree_hash(path):
    path = Path(path)
    return signature({str(p.relative_to(path)): sha256(p) for p in sorted(path.rglob("*")) if p.is_file()})


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def json_safe(obj):
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (tuple, list)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, (float, np.floating)) and not np.isfinite(obj):
        return None
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def atomic_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".pending")
    temp.write_text(json.dumps(json_safe(value), indent=2, allow_nan=False) + "\n")
    os.replace(temp, path)


def atomic_save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".pending")
    torch.save(value, temp)
    os.replace(temp, path)


def load_checkpoint(path, device="cpu"):
    # Full optimizer/RNG checkpoints are pickle files: use only your own trusted artifacts.
    return torch.load(path, map_location=device, weights_only=False)


def rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def environment():
    import subprocess

    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.SubprocessError):
        commit = None
    packages = ["torch", "torchvision", "diffusers", "numpy", "scipy", "scikit-learn", "pandas", "matplotlib"]
    return {
        "python": sys.version,
        "git_commit": commit,
        "platform": platform.platform(),
        "packages": {p: importlib.metadata.version(p) for p in packages},
        "source_sha256": science_hash(),
        "cuda": torch.version.cuda,
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
    }


def bind_run(folder, contract):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "manifest.json"
    expected = signature(contract)
    if manifest.exists() and json.loads(manifest.read_text())["signature"] != expected:
        raise ValueError(f"Incompatible artifacts in {folder}; select a fresh output directory")
    if not manifest.exists():
        atomic_json({"signature": expected, "contract": contract, "environment": environment()}, manifest)
    return expected


def compatible(checkpoint, expected):
    if checkpoint.get("signature") != expected:
        raise ValueError("Checkpoint/config/input signature mismatch")


def save_history(rows, path):
    import pandas as pd

    path = Path(path)
    temp = path.with_suffix(".csv.pending")
    pd.DataFrame(rows).to_csv(temp, index=False)
    os.replace(temp, path)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def freeze(model):
    return model.eval().requires_grad_(False)


def model_hash(model):
    digest = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        digest.update(key.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


@contextmanager
def isolated_rng(seed):
    state = rng_state()
    seed_all(seed)
    try:
        yield
    finally:
        restore_rng(state)


def setup_device(c, logical_device=None):
    torch.set_num_threads(c.hardware["threads"])
    seed_all(c.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if c.hardware["accelerator"] == "cpu" and c.smoke:
        return torch.device("cpu")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required. Select Kaggle T4 × 2; CPU is for synthetic smoke tests only")
    if logical_device is None:
        logical_device = c.hardware["devices"][0]
    if logical_device >= torch.cuda.device_count():
        raise ValueError(f"CUDA device {logical_device} is not visible")
    return torch.device(f"cuda:{logical_device}")


def physical_device_token(logical_device):
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    return visible.split(",")[logical_device].strip() if visible else str(logical_device)


def scientific_config(c):
    value = c.to_dict()
    for key in ("output", "experiments", "experiment", "specs", "methods", "runner", "plotting"):
        value.pop(key)
    # Locations and physical execution do not change the mathematical protocol.
    value["data"].pop("path")
    value["model"].pop("pretrained_path")
    value["classifier"].pop("artifacts")
    value["hardware"] = {"precision": c.training["precision"]}
    return value


@contextmanager
def file_lock(path):
    """POSIX nonblocking process lock; a crashed process releases the lock automatically."""
    import fcntl

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another process owns {path}") from exc
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def science_hash():
    """Identify exact source and reference-data revisions used by the MNIST protocol."""
    root = Path(__file__).resolve().parents[1]
    dependencies = (
        "config/mnist.py",
        "data/mnist.py",
        "data/mnist_audit.py",
        "data/mnist_corpus.py",
        "data/mnist_sources.json",
        "evaluation/mnist.py",
        "methods/adjoint_matching.py",
        "methods/grpo.py",
        "methods/sft.py",
        "methods/transitions.py",
        "metrics/mnist.py",
        "models/mnist.py",
        "rewards/mnist.py",
        "runtime/known_reference.json",
        "runtime/mnist.py",
        "runtime/provenance.py",
        "runtime/torch.py",
        "samplers/ddpm.py",
        "samplers/mnist.py",
        "training/mnist.py",
        "training/mnist_operations.py",
        "training/mnist_preparation.py",
        "training/mnist_profiling.py",
    )
    return signature({name: sha256(root / name) for name in dependencies})
