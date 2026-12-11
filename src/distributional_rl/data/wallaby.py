"""Read the canonical uint8 cache and apply the published train/holdout split."""

import hashlib
import json
from importlib.resources import files
from pathlib import Path

import numpy as np
import torch

from distributional_rl.models import imagenet as frozen_networks
from distributional_rl.runtime.imagenet import file_hash, freeze, model_hash

WNID = "n01877812"


def read_split(root, split, target_class):
    """Images and source names of one split of the class set, in the order of its manifest."""
    root = Path(root)
    cache = root / "uint8_cache" / split
    metadata = json.loads((cache / "metadata.json").read_text())
    size = int(metadata["shard_size"])
    shards = sorted(cache.glob("shard_*.npy"))
    pixels = np.concatenate([np.load(path) for path in shards])
    with (root / "manifests" / f"real_{split}_manifest.jsonl").open() as manifest:
        rows = [json.loads(line) for line in manifest]
    if pixels.dtype != np.uint8 or pixels.shape[1:] != (3, 64, 64):
        raise ValueError("The class set must hold uint8 CHW images of 64 by 64 pixels")
    if (
        len(pixels) != int(metadata["count"])
        or len(rows) != len(pixels)
        or len(shards) != -(-len(rows) // size)
    ):
        raise ValueError(f"The shards and the manifest of the {split} split disagree")
    if {row["class_id"] for row in rows} != {target_class} or {row["wnid"] for row in rows} != {WNID}:
        raise ValueError(f"The {split} split holds other classes than {target_class}")
    if any(row["split"] != split for row in rows):
        raise ValueError(f"Incorrect split in {split} manifest")
    for image, row in zip(pixels, rows):
        if hashlib.sha256(image.tobytes()).hexdigest() != row["processed_sha256"]:
            raise ValueError(f"Pixels differ from the manifest: {row['source_filename']}")
    return pixels, [row["source_filename"] for row in rows]


def load_wallaby(cfg, device):
    root = Path(cfg.data_root)
    pixels, names = read_split(root, "train", cfg.target_class)
    val_count = len(read_split(root, "val", cfg.target_class)[1])
    prefix = "pkg://distributional_rl.data/"
    split_path = (
        files(__package__).joinpath(cfg.split_file[len(prefix) :])
        if cfg.split_file.startswith(prefix)
        else Path(cfg.split_file)
    )
    split_bytes = split_path.read_bytes()
    split = json.loads(split_bytes)
    train_names, holdout_names = list(split["train"]), list(split["holdout"])
    if len(names) != len(set(names)) or sorted(train_names + holdout_names) != sorted(names):
        raise ValueError("The split file must name every train image of the class set exactly once")

    def tensors(selected):
        position = {name: index for index, name in enumerate(names)}
        chosen = [position[name] for name in selected]
        x = torch.from_numpy(pixels[chosen].copy()).float().div_(127.5).sub_(1)
        y = torch.full((len(chosen),), cfg.target_class, dtype=torch.long)
        return x.to(device), y.to(device)

    train_x, train_y = tensors(train_names)
    holdout_x, holdout_y = tensors(holdout_names)
    provenance = {
        "data_root": str(root),
        "target_class": cfg.target_class,
        "wnid": WNID,
        "train_manifest_sha256": file_hash(root / "manifests" / "real_train_manifest.jsonl"),
        "val_manifest_sha256": file_hash(root / "manifests" / "real_val_manifest.jsonl"),
        "split_file_sha256": hashlib.sha256(split_bytes).hexdigest(),
        "class_set_train_count": len(names),
        "class_set_val_count": val_count,
        "train_names": train_names,
        "reward_holdout_names": holdout_names,
        "target_train_count": len(train_x),
        "target_holdout_count": len(holdout_x),
        "source_train_test_leakage": True,
    }
    return (
        {
            "train_x": train_x,
            "train_y": train_y,
            "holdout_x": holdout_x,
            "holdout_y": holdout_y,
            "target_x": train_x,
            "target_y": train_y,
            "target_holdout_x": holdout_x,
            "target_holdout_y": holdout_y,
        },
        provenance,
    )


def load_inputs(cfg, device):
    base = frozen_networks.load_uvit(
        architecture=cfg.architecture, checkpoint=cfg.checkpoint, device=device, trainable=False
    )
    data, provenance = load_wallaby(cfg, device)
    provenance.update(
        source_model_sha256=model_hash(base),
        source_checkpoint=Path(cfg.checkpoint).name,
        source_checkpoint_sha256=file_hash(cfg.checkpoint),
    )
    return freeze(base), cfg.schedule, data, provenance
