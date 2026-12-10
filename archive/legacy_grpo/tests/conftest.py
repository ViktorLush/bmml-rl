from pathlib import Path
import numpy as np
import pytest
from mnist_ft.config import load_config
from mnist_ft.data import corrupt
from mnist_ft.utils import setup

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def config(tmp_path):
    c = load_config([ROOT / "configs/smoke.yaml"])
    rng = np.random.default_rng(42)
    labels = np.tile(np.arange(10), 30)
    clean = rng.integers(0, 256, (len(labels), 28, 28), dtype=np.uint8)
    is_test = np.arange(len(labels)) >= 200
    path = tmp_path / "mnist.npz"
    np.savez_compressed(path, **corrupt(clean, labels, is_test))
    c["data"]["path"] = str(path)
    c["output"] = str(tmp_path / "artifacts")
    c["device"] = "cpu"
    setup(c)
    return c
