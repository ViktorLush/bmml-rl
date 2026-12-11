"""Read-only validation of official MNIST source identities; never prepares new data."""

import hashlib
import json
from pathlib import Path

import numpy as np


def official_sources() -> dict:
    return json.loads(Path(__file__).with_name("mnist_sources.json").read_text())


def source_indices(data: dict) -> tuple[np.ndarray, np.ndarray]:
    """Use explicit split-local IDs, or verify canonical partition order before inferring them."""
    test = data["source_is_test"].astype(bool)
    indices = np.empty(len(test), np.int64)
    if "source_index" in data:
        raw = data["source_index"]
        if raw.shape != test.shape or not np.issubdtype(raw.dtype, np.integer):
            raise ValueError("Invalid source_index")
        indices[:] = raw
    else:
        for select in (~test, test):
            indices[select] = np.arange(int(select.sum()))
    uids = indices + np.where(test, 60000, 0)
    if "source_uid" in data and not np.array_equal(data["source_uid"], uids):
        raise ValueError("Inconsistent official source_uid")
    return indices, uids


def audit_sources(data: dict, smoke: bool = False) -> dict:
    """Verify official pixels/labels as well as declared origins and absence of duplicate IDs."""
    test = data["source_is_test"].astype(bool)
    indices, uids = source_indices(data)
    if len(np.unique(uids)) != len(uids):
        raise ValueError("Duplicate official source identities")
    result = {"synthetic": smoke, "source_indices_inferred": "source_index" not in data, "partitions": {}}
    official = official_sources()
    for name, select, count in [("train", ~test, 60000), ("test", test, 10000)]:
        ids = indices[select]
        if (ids < 0).any() or (ids >= count).any():
            raise ValueError(f"Invalid official {name} source index")
        order = np.argsort(ids)
        if not smoke and not np.array_equal(ids[order], np.arange(count)):
            raise ValueError(f"Expected every official {name} source exactly once")
        pixels = data["clean"][select][order].tobytes()
        labels = data["labels"][select][order].astype(np.uint8).tobytes()
        digest = hashlib.sha256(pixels + labels).hexdigest()
        if not smoke and digest != official[f"{name}_payload_sha256"]:
            raise ValueError(
                f"Official {name} pixels/labels do not match source identities; leakage cannot be ruled out"
            )
        result["partitions"][name] = {"count": int(select.sum()), "payload_sha256": digest}
    if np.intersect1d(uids[~test], uids[test]).size:
        raise ValueError("Official train/test source identities overlap")
    result["train_test_overlap"] = 0
    return result
