"""Build and restore-test the full labeled wallaby subset in notebook snapshot format."""

import argparse
import hashlib
import json
import platform
import random
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import PIL
from discriminator_imgnet import common
from discriminator_imgnet.artifacts import export_snapshot, restore_snapshot
from discriminator_imgnet.common import PREPROCESS, UVIT_COMMIT, read_jsonl, sha256, write_json, write_jsonl
from discriminator_imgnet.data import canonical_mapping, real_uint8
from discriminator_imgnet.imagenet_input import IMAGENET_URL, standard_class_index
from discriminator_imgnet.real_cache import load_real_bundle, prepare_real_cache
from fetch_wallaby import DATA, TRAIN_INDEX, VAL_INDEX, WNID, inventory

REVISION = "2e9be37447997789d75678dc017438a25e9fc7d7"
LABEL = "wallaby_real_uint8"
CLASS = 104


def select(raw, paths, reference):
    seen_source, seen_pixels = {}, {}
    splits, rejected = {}, []
    for split, seed in [("train", 42), ("val", 43)]:
        expected = {
            r["path"]: r
            for r in read_jsonl(reference / f"real_{split}_manifest.jsonl")
            if r["class_id"] == CLASS
        }
        if len(expected) != {"train": 100, "val": 10}[split]:
            raise ValueError(f"Incomplete canonical reference for {split}")
        rows = []
        for name in random.Random(seed).sample(paths[split], len(paths[split])):
            source = raw / DATA / name
            image = real_uint8(source)
            if image.dtype != np.uint8 or image.shape != (3, 64, 64):
                raise ValueError(f"Invalid CHW uint8 image: {name}")
            pixels = hashlib.sha256(image.tobytes()).hexdigest()
            digest = sha256(source)
            row = dict(
                path=name,
                split=split,
                class_id=CLASS,
                wnid=WNID,
                sha256=digest,
                source_filename=source.name,
                processed_sha256=pixels,
            )
            if name in expected and row != expected.pop(name):
                raise ValueError(f"Source or pixels differ from the notebook: {name}")
            if digest in seen_source or pixels in seen_pixels:
                reason, match = (
                    ("source_duplicate", seen_source[digest])
                    if digest in seen_source
                    else ("pixel_duplicate", seen_pixels[pixels])
                )
                rejected.append(dict(path=name, split=split, class_id=CLASS, reason=reason, matches=match))
                continue
            seen_source[digest] = seen_pixels[pixels] = name
            rows.append(row)
        if expected:
            raise ValueError(f"Missing reference images: {sorted(expected)}")
        splits[split] = sorted(rows, key=lambda row: row["path"])
    return splits, rejected


def build(raw, reference, output):
    checkout = Path(common.__file__).resolve().parents[2]
    version = subprocess.check_output(["git", "-C", checkout, "rev-parse", "HEAD"], text=True).strip()
    if version != REVISION:
        raise ValueError(f"Expected notebook commit {REVISION}, found {version}")
    paths = inventory(raw)
    splits, rejected = select(raw, paths, reference)
    index = standard_class_index()
    mapping = canonical_mapping(index)[CLASS]
    if mapping["wnid"] != WNID:
        raise ValueError("Wrong class index")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        work = Path(tmp)
        bundle = work / "build/canonical_real"
        manifests = bundle / "manifests"
        manifests.mkdir(parents=True)
        for split, rows in splits.items():
            write_jsonl(manifests / f"real_{split}_manifest.jsonl", rows)
            prepare_real_cache(raw / DATA, rows, bundle / "uint8_cache" / split, shard_size=256)
        write_jsonl(manifests / "rejected_duplicates.jsonl", rejected)
        write_json(manifests / "class_mapping.json", [mapping])
        shutil.copyfile(index, manifests / "canonical_class_index.json")
        settings = dict(
            dataset_version="Kaggle ImageNet Object Localization Challenge / ILSVRC2012",
            algorithm="All labeled wallaby paths, notebook permutation and duplicate filtering",
            seed=42,
            train_per_class=len(splits["train"]),
            val_per_class=len(splits["val"]),
            class_ids=[CLASS],
            canonical_index_sha256=sha256(index),
            preprocess=PREPROCESS,
            validation_layout="flat_csv",
            validation_labels_sha256=sha256(raw / VAL_INDEX),
        )
        write_json(
            manifests / "dataset_metadata.json",
            dict(
                settings=settings,
                split_seeds=dict(train=42, val=43),
                manifest_sha256={p.name: sha256(p) for p in sorted(manifests.iterdir())},
                duplicate_counts=dict(Counter(r["reason"] for r in rejected)),
                source_provenance=dict(
                    source_reference=IMAGENET_URL,
                    project_commit=REVISION,
                    uvit_commit=UVIT_COMMIT,
                    python=platform.python_version(),
                    pillow=PIL.__version__,
                    numpy=np.__version__,
                    train_index=TRAIN_INDEX,
                    train_index_sha256=sha256(raw / TRAIN_INDEX),
                    validation_labels_filename=VAL_INDEX,
                    validation_labels_sha256=sha256(raw / VAL_INDEX),
                ),
            ),
        )
        original = load_real_bundle(bundle, canonical=False)
        staging = work / "export"
        archive = export_snapshot(
            bundle.parent, staging, LABEL, ["canonical_real/manifests", "canonical_real/uint8_cache"]
        )
        restore_snapshot(archive, work / "restored")
        restored = work / "restored/canonical_real"
        verified = load_real_bundle(restored, canonical=False, expected_identity=original.identity)
        checked = set()
        for split, dataset in [("train", verified.train), ("val", verified.validation)]:
            for start in range(0, len(dataset), dataset.shard_size):
                shard = restored / "uint8_cache" / split / f"shard_{start // dataset.shard_size:06}.npy"
                for row, image in zip(dataset.rows[start:], np.load(shard, allow_pickle=False)):
                    digest = hashlib.sha256(image.tobytes()).hexdigest()
                    if digest != row["processed_sha256"] or digest in checked:
                        raise ValueError(f"Pixel checksum mismatch or duplicate: {row['path']}")
                    checked.add(digest)
        report = dict(
            archive=archive.name,
            archive_sha256=sha256(archive),
            identity=original.identity,
            candidates={s: len(p) for s, p in paths.items()},
            accepted={s: len(r) for s, r in splits.items()},
            rejected=len(rejected),
            reference_matches=dict(train=100, val=10),
            unique_pixels_verified=len(checked),
            round_trip_verified=True,
        )
        write_json(staging / "dataset_build_report.json", report)
        staging.rename(output)
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "reference_manifests", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    build(args.raw, args.reference_manifests, args.output)
