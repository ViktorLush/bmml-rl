"""Clean-source permission boundary, official-test references, persisted stratified IDs."""

import json
from pathlib import Path

import numpy as np
import torch

from distributional_rl.data.mnist_corpus import source_indices
from distributional_rl.runtime.mnist import atomic_json, sha256, signature

REQUIRED = ("clean", "observed", "labels", "is_corrupted", "source_is_test", "metadata_json")


def load_data(path):
    with np.load(path, allow_pickle=False) as archive:
        missing = set(REQUIRED) - set(archive.files)
        if missing:
            raise ValueError(f"Missing NPZ fields: {sorted(missing)}; official test origins are mandatory")
        data = {k: archive[k].copy() for k in archive.files}
    n = len(data["clean"])
    if data["clean"].shape != (n, 28, 28) or data["observed"].shape != (n, 28, 28):
        raise ValueError("Expected paired N×28×28 MNIST images")
    if data["clean"].dtype != np.uint8 or data["observed"].dtype != np.uint8:
        raise ValueError("Images must be uint8, representing [0,255]")
    if any(data[k].shape != (n,) for k in ("labels", "is_corrupted", "source_is_test")):
        raise ValueError("Source, corruption and label arrays must have length N")
    if (
        not np.issubdtype(data["labels"].dtype, np.integer)
        or not np.isin(data["labels"], np.arange(10)).all()
    ):
        raise ValueError("Invalid MNIST labels")
    for key in ("is_corrupted", "source_is_test"):
        if not np.isin(data[key], [0, 1]).all():
            raise ValueError(f"{key} must be a binary mask")
        data[key] = data[key].astype(bool)
    data["labels"] = data["labels"].astype(np.int64)
    clean = ~data["is_corrupted"]
    if not np.array_equal(data["observed"][clean], data["clean"][clean]):
        raise ValueError("Uncorrupted observed images differ from originals")
    meta = json.loads(str(data["metadata_json"]))
    if "corruption_fraction" in meta and int(data["is_corrupted"].sum()) != round(
        n * meta["corruption_fraction"]
    ):
        raise ValueError("Corruption mask disagrees with metadata")
    if not data["source_is_test"].any() or data["source_is_test"].all():
        raise ValueError("Both train and official test sources are required")
    return data


def make_splits(data, split_seed, validation_fraction):
    allowed = ~data["is_corrupted"] & ~data["source_is_test"]
    rng = np.random.default_rng(split_seed)
    train, validation = [], []
    for digit in range(10):
        ids = np.flatnonzero(allowed & (data["labels"] == digit))
        if len(ids) < 3:
            raise ValueError(f"Insufficient originally clean train images for class {digit}")
        rng.shuffle(ids)
        n = max(1, round(len(ids) * validation_fraction))
        validation.extend(ids[:n])
        train.extend(ids[n:])
    train, validation = np.array(train), np.array(validation)
    test = np.flatnonzero(data["source_is_test"])
    target = np.isin(data["labels"], np.arange(5, 10))
    parts = dict(
        train=train,
        validation=validation,
        test=test,
        target_train=train[target[train]],
        target_validation=validation[target[validation]],
        target_test=test[target[test]],
    )
    for key in ("train", "validation", "target_train", "target_validation"):
        if not allowed[parts[key]].all():
            raise AssertionError("Disallowed clean originals entered reward preparation")
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if np.intersect1d(parts[left], parts[right]).size:
            raise ValueError("Train/validation/test sources overlap")
    return parts


def images(data, ids, device="cpu", source="clean"):
    return (torch.from_numpy(data[source][ids].copy()).unsqueeze(1).float() / 127.5 - 1).to(device)


def labels(data, ids, device="cpu"):
    return torch.from_numpy(data["labels"][ids].copy()).long().to(device)


def validate_dataset(c, data):
    meta = json.loads(str(data["metadata_json"]))
    if not c.smoke and (len(data["labels"]) != 70000 or int(data["source_is_test"].sum()) != 10000):
        raise ValueError("Scientific MNIST input must have 70k sources with 10k official test sources")
    for field, expected in [
        ("corruption_fraction", c.data["corruption_fraction"]),
        ("corruption_sigma", c.data["sigma"]),
    ]:
        if meta.get(field) != expected:
            raise ValueError(f"Dataset metadata {field} must equal {expected}")
    if int(data["is_corrupted"].sum()) != round(len(data["labels"]) * c.data["corruption_fraction"]):
        raise ValueError("Expected exactly 80% corrupted sources")


def persist_splits(c, data, parts):
    root = Path(c.output) / "shared"
    root.mkdir(parents=True, exist_ok=True)
    counts = {k: np.bincount(data["labels"][ids], minlength=10).tolist() for k, ids in parts.items()}
    expected = signature({k: ids.tolist() for k, ids in parts.items()})
    path = root / "splits.npz"
    if path.exists():
        with np.load(path) as old:
            if any(not np.array_equal(old[k], v) for k, v in parts.items()):
                raise ValueError("Shared split indices changed")
    else:
        _, uids = source_indices(data)
        np.savez_compressed(path, **parts, **{f"{key}_source_uid": uids[ids] for key, ids in parts.items()})
    atomic_json(
        {
            "dataset_sha256": sha256(c.data["path"]),
            "metadata": json.loads(str(data["metadata_json"])),
            "split_seed": c.split_seed,
            "split_sha256": expected,
            "counts_by_class": counts,
            "permission": "originally clean AND official training sources only",
            "classifier_sources": "shared training sources, different initialization weights",
            "official_test_used_for_training": False,
            "source_uids_by_role": {k: source_indices(data)[1][ids].tolist() for k, ids in parts.items()},
        },
        root / "dataset_manifest.json",
    )
    return expected
