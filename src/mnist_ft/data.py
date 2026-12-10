"""Fixed corruption, preserved sources, and notebook-compatible stratified splits."""

from pathlib import Path
import json
import os
import shutil
import numpy as np
import torch
from torch.utils.data import Dataset
from .utils import atomic_json, sha256, stream_seed


REQUIRED = ("clean", "observed", "labels", "is_corrupted", "source_is_test", "metadata_json")


def corrupt(clean, labels, source_is_test, fraction=0.8, sigma=0.35, seed=42):
    rng = np.random.default_rng(seed)
    mask = np.zeros(len(clean), dtype=bool)
    mask[rng.choice(len(clean), round(len(clean) * fraction), replace=False)] = True
    observed = clean.copy()
    noisy = clean[mask].astype(np.float32) / 255 + rng.normal(0, sigma, size=clean[mask].shape)
    observed[mask] = (noisy.clip(0, 1) * 255).round().astype(np.uint8)
    metadata = {
        "corruption_fraction": fraction,
        "corruption_sigma": sigma,
        "seed": seed,
        "pixel_domain": "[0,1]",
        "quantization": "round_to_nearest_uint8",
        "train_count": int((~source_is_test).sum()),
        "test_count": int(source_is_test.sum()),
    }
    return dict(
        clean=clean,
        observed=observed,
        labels=labels,
        is_corrupted=mask,
        source_is_test=source_is_test,
        metadata_json=np.array(json.dumps(metadata)),
    )


def load_data(path):
    with np.load(path, allow_pickle=False) as archive:
        missing = set(REQUIRED) - set(archive.files)
        if missing:
            raise ValueError(f"Missing NPZ fields: {missing}")
        data = {k: archive[k].copy() for k in REQUIRED}
    clean, observed = data["clean"], data["observed"]
    n = len(clean)
    if clean.shape != (n, 28, 28) or observed.shape != clean.shape:
        raise ValueError("Expected paired N×28×28 arrays")
    if clean.dtype != np.uint8 or observed.dtype != np.uint8:
        raise ValueError("NPZ image arrays must be uint8")
    if any(data[k].shape != (n,) for k in ("labels", "is_corrupted", "source_is_test")):
        raise ValueError("Invalid source/label array shape")
    if not np.isin(data["labels"], np.arange(10)).all():
        raise ValueError("Invalid MNIST labels")
    data["labels"] = data["labels"].astype(np.int64)
    for key in ("is_corrupted", "source_is_test"):
        data[key] = data[key].astype(bool)
    meta = json.loads(str(data["metadata_json"]))
    if int(data["is_corrupted"].sum()) != round(n * meta["corruption_fraction"]):
        raise ValueError("Corruption mask/count mismatch")
    if not np.array_equal(clean[~data["is_corrupted"]], observed[~data["is_corrupted"]]):
        raise ValueError("Uncorrupted observations differ from originals")
    if not data["source_is_test"].any() or data["source_is_test"].all():
        raise ValueError("Both train and held-out test sources are required")
    return data


def prepare(c):
    cfg = c["data"]
    path = Path(cfg["path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temp = path.with_suffix(".pending.npz")
        if cfg["import_npz"]:
            source = Path(cfg["import_npz"])
            load_data(source)
            shutil.copyfile(source, temp)
        else:
            from torchvision.datasets import MNIST

            train = MNIST(cfg["raw_root"], train=True, download=True)
            test = MNIST(cfg["raw_root"], train=False, download=True)
            clean = np.concatenate([train.data.numpy(), test.data.numpy()])
            labels = np.concatenate([train.targets.numpy(), test.targets.numpy()])
            is_test = np.arange(len(clean)) >= len(train)
            np.savez_compressed(
                temp, **corrupt(clean, labels, is_test, cfg["corruption_fraction"], cfg["sigma"], cfg["seed"])
            )
        # Validate before committing a final path.
        load_data(temp)
        os.replace(temp, path)
    data = load_data(path)
    meta = json.loads(str(data["metadata_json"]))
    if meta["corruption_fraction"] != cfg["corruption_fraction"] or meta["corruption_sigma"] != cfg["sigma"]:
        raise ValueError("Existing dataset has different corruption parameters")
    if meta.get("seed", meta.get("corruption_seed")) != cfg["seed"]:
        raise ValueError("Existing dataset has a different seed")
    if cfg["import_npz"] and sha256(path) != sha256(cfg["import_npz"]):
        raise ValueError("Existing dataset differs from requested import")
    report = {
        "sha256": sha256(path),
        "metadata": meta,
        "count": len(data["labels"]),
        "corrupted_count": int(data["is_corrupted"].sum()),
        "train_count": int((~data["source_is_test"]).sum()),
        "test_count": int(data["source_is_test"].sum()),
    }
    atomic_json(report, path.with_suffix(".json"))
    from .plotting import save_grid

    images = (
        torch.from_numpy(np.stack([data["clean"][:32], data["observed"][:32]], 1)).reshape(-1, 1, 28, 28)
        / 255
    )
    save_grid(images, path.with_suffix(".png"), "Original / fixed observed MNIST")
    print(json.dumps(report, indent=2))
    return report


def stratified_split(indices, labels, fractions, seed, stream):
    if abs(sum(fractions) - 1) > 1e-8:
        raise ValueError("Split fractions must sum to one")
    rng = np.random.default_rng(stream_seed(seed, stream))
    parts = [[] for _ in fractions]
    for digit in range(10):
        ids = np.asarray(indices)[labels[np.asarray(indices)] == digit].copy()
        rng.shuffle(ids)
        cuts = np.cumsum([round(len(ids) * f) for f in fractions[:-1]])
        for destination, values in zip(parts, np.split(ids, cuts)):
            destination.extend(values.tolist())
    return tuple(np.asarray(sorted(part), dtype=np.int64) for part in parts)


def splits(data, seed):
    train, test = np.flatnonzero(~data["source_is_test"]), np.flatnonzero(data["source_is_test"])

    def split(ids, fractions, stream):
        return stratified_split(ids, data["labels"], fractions, seed, stream)

    reward, evaluation = split(train, (0.5, 0.5), 10)
    rt, rv = split(reward, (0.9, 0.1), 11)
    et, ev = split(evaluation, (0.9, 0.1), 12)
    dt, dv = split(train, (0.9, 0.1), 13)
    return dict(
        reward_train=rt,
        reward_val=rv,
        evaluation_train=et,
        evaluation_val=ev,
        discriminator_train=dt,
        discriminator_val=dv,
        train=train,
        test=test,
    )


class Images(Dataset):
    def __init__(self, data, indices, source="clean", model_space=False):
        self.data, self.indices, self.source, self.model_space = data, indices, source, model_space

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        i = self.indices[index]
        x = torch.from_numpy(self.data[self.source][i].copy()).unsqueeze(0).float() / 255
        if self.model_space:
            x = x * 2 - 1
        return x, int(self.data["labels"][i])
