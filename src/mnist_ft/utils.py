"""Atomic artifacts, explicit RNG streams, and content-based provenance."""

from pathlib import Path
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import sys
import numpy as np
import torch


def stream_seed(seed, stream):
    return int(np.random.SeedSequence([seed, int(stream)]).generate_state(1, dtype=np.uint32)[0])


def setup(c):
    random.seed(c["seed"])
    np.random.seed(c["seed"])
    torch.manual_seed(c["seed"])
    torch.set_num_threads(c["threads"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(c["seed"])
    device = c["device"]
    # CPU default outside CUDA: MPS is deliberately not treated as CUDA.
    return (
        torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if device == "auto"
        else torch.device(device)
    )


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
    packages = ["torch", "torchvision", "diffusers", "numpy", "scipy", "scikit-learn", "pandas", "matplotlib"]
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "packages": {p: importlib.metadata.version(p) for p in packages},
        "source_sha256": signature({p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))}),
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
