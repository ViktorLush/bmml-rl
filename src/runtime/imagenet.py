"""RNG isolation, provenance and atomic artifact writes."""

import hashlib
import json
import os
import random
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch

from distributional_rl.runtime.torch import chunks as chunks
from distributional_rl.runtime.torch import require_finite as require_finite
from distributional_rl.runtime.torch import synchronize as synchronize


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def model_hash(model):
    digest = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        digest.update(key.encode())
        digest.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".pending")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))
    os.replace(temporary, path)


def atomic_torch(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".pending")
    torch.save(value, temporary)
    os.replace(temporary, path)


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
        torch.cuda.set_rng_state_all([item.cpu() for item in state["cuda"]])


@contextmanager
def isolated_rng(seed):
    state = rng_state()
    seed_all(seed)
    try:
        yield
    finally:
        restore_rng(state)


def print_eta(stage, seconds, uncertainty=0.25):
    now = datetime.now(timezone(timedelta(hours=3)))
    low = now + timedelta(seconds=max(0, seconds * (1 - uncertainty)))
    high = now + timedelta(seconds=max(0, seconds * (1 + uncertainty)))
    print(f"{stage}: ориентир завершения {low:%d.%m %H:%M}–{high:%H:%M} МСК")


def freeze(model):
    model.eval()
    model.requires_grad_(False)
    return model


def check_manifest(path, value):
    # Normalize tuples to JSON lists before comparing a resumed protocol.
    normalized = json.loads(json.dumps(value))
    if path.exists():
        previous = json.loads(path.read_text())
        if previous != normalized:
            raise ValueError(f"Protocol changed at {path}. Choose a new experiment name.")
    else:
        atomic_json(path, normalized)
