"""Shared, frozen reward/evaluation classifiers with disjoint source pools."""

from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from .data import Images, load_data, splits
from .diffusion import to_image01
from .networks import MNISTClassifier
from .utils import (
    atomic_json,
    atomic_save,
    bind_run,
    compatible,
    load_checkpoint,
    sha256,
    stream_seed,
    rng_state,
    restore_rng,
    save_history,
)


@torch.no_grad()
def classifier_outputs(model, images, device, batch_size=512):
    logits, features = [], []
    model.eval()
    for begin in range(0, len(images), batch_size):
        output, embedding = model(
            to_image01(images[begin : begin + batch_size]).to(device), return_features=True
        )
        logits.append(output.float().cpu())
        features.append(embedding.float().cpu())
    return torch.cat(logits), torch.cat(features)


@torch.no_grad()
def accuracy(model, data, ids, device, source="clean"):
    model.eval()
    correct = 0
    for x, y in DataLoader(Images(data, ids, source), batch_size=512):
        correct += int((model(x.to(device)).argmax(1).cpu() == y).sum())
    return correct / len(ids)


def run(c, device, resume=False, stop_after=None):
    data = load_data(c["data"]["path"])
    split = splits(data, c["seed"])
    root, cfg = Path(c["output"]) / "classifiers", c["classifiers"]
    contract = {
        "stage": "classifiers-v1",
        "seed": c["seed"],
        "config": cfg,
        "dataset": sha256(c["data"]["path"]),
        "architecture": "notebook-cell9",
        "splits": {k: v.tolist() for k, v in split.items() if k.startswith(("reward_", "evaluation_"))},
    }
    expected = bind_run(root, contract)
    np.savez_compressed(root / "splits.npz", **split)
    report = {}
    for name, init_stream, loader_stream in [("reward", 100, 300), ("evaluation", 200, 400)]:
        torch.manual_seed(stream_seed(c["seed"], init_stream))
        model = MNISTClassifier().to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]
        )
        latest, final = root / f"{name}_latest.pt", root / f"{name}.pt"
        if latest.exists() and not resume and not final.exists():
            raise ValueError("Interrupted classifier training; use --resume")
        generator = torch.Generator().manual_seed(stream_seed(c["seed"], loader_stream))
        loader = DataLoader(
            Images(data, split[f"{name}_train"]),
            batch_size=cfg["batch_size"],
            shuffle=True,
            generator=generator,
            num_workers=0,
        )
        history, start = [], 1
        if latest.exists() and (resume or final.exists()):
            state = load_checkpoint(latest, device)
            compatible(state, expected)
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            history, start = state["history"], state["epoch"] + 1
            restore_rng(state["rng"])
            generator.set_state(state["loader_rng"].cpu())
        for epoch in range(start, cfg["epochs"] + 1):
            model.train()
            loss_sum = 0.0
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(x), y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                loss_sum += float(loss.detach()) * len(x)
            history.append(
                {
                    "epoch": epoch,
                    "loss": loss_sum / len(loader.dataset),
                    "validation_accuracy": accuracy(model, data, split[f"{name}_val"], device),
                }
            )
            atomic_save(
                {
                    "signature": expected,
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "rng": rng_state(),
                    "loader_rng": generator.get_state(),
                    "history": history,
                },
                latest,
            )
            save_history(history, root / f"{name}_history.csv")
            print(name, history[-1], flush=True)
            if stop_after is not None and epoch >= stop_after and epoch < cfg["epochs"]:
                return
        if not final.exists():
            atomic_save(model.state_dict(), final)
        else:
            model.load_state_dict(torch.load(final, map_location=device, weights_only=True))
        report[name] = {
            "clean_test_accuracy": accuracy(model, data, split["test"], device),
            "observed_test_accuracy": accuracy(model, data, split["test"], device, "observed"),
            "corrupted_test_accuracy": accuracy(
                model, data, split["test"][data["is_corrupted"][split["test"]]], device, "observed"
            ),
            "validation_accuracy": history[-1]["validation_accuracy"],
            "sha256": sha256(final),
        }
    report["source_overlap"] = int(len(np.intersect1d(split["reward_train"], split["evaluation_train"])))
    report["test_used_for_training"] = False
    report["smoke"] = c["smoke"]
    atomic_json(report, root / "report.json")
    enforce_quality(c, report)
    atomic_json({"signature": expected}, root / "COMPLETED.json")
    return report


def enforce_quality(c, report):
    if not c["smoke"] and any(
        report[name]["validation_accuracy"] < c["classifiers"]["minimum_accuracy"]
        for name in ("reward", "evaluation")
    ):
        raise ValueError(
            "Classifier validation accuracy is insufficient; report saved. Increase training in a fresh run."
        )


def load_shared(c, device):
    root = Path(c["output"]) / "classifiers"
    import json

    report = json.loads((root / "report.json").read_text())
    enforce_quality(c, report)
    if report["smoke"] != c["smoke"]:
        raise ValueError("Smoke classifiers cannot be used for a scientific run")
    models = []
    for name in ("reward", "evaluation"):
        if sha256(root / f"{name}.pt") != report[name]["sha256"]:
            raise ValueError("Shared classifier artifact changed")
        model = MNISTClassifier().to(device)
        model.load_state_dict(torch.load(root / f"{name}.pt", map_location=device, weights_only=True))
        models.append(model.eval().requires_grad_(False))
    return tuple(models)
