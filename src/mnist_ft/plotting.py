"""Plots only measured artifacts; safe on headless Kaggle and CI."""

from pathlib import Path
import math
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORS = {"pretrained": "#4C78A8", "baseline": "#F58518", "discriminator": "#54A24B"}


def save_grid(images, path, title="", n=64, columns=8):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    images = images[:n].squeeze(1).cpu().numpy()
    rows = math.ceil(len(images) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(columns, rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, image in zip(axes.flat, images):
        ax.imshow(image, cmap="gray", vmin=0, vmax=1)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def training_plots(folder):
    folder = Path(folder)
    path = folder / "history.csv"
    if not path.exists():
        return
    history = pd.read_csv(path)
    fields = [
        k
        for k in (
            "loss",
            "task_reward_mean",
            "combined_reward_mean",
            "policy_loss",
            "gradient_norm",
            "ratio_mean",
            "clip_fraction",
            "combined_active_groups",
            "discriminator_loss",
            "disc_val_auc",
            "real_logit_mean",
            "fake_logit_mean",
            "evaluation_success",
            "effective_modes",
        )
        if k in history
    ]
    if not fields:
        return
    fig, axes = plt.subplots(
        math.ceil(len(fields) / 3), 3, figsize=(14, 3 * math.ceil(len(fields) / 3)), squeeze=False
    )
    for ax in axes.flat:
        ax.set_visible(False)
    for ax, field in zip(axes.flat, fields):
        ax.set_visible(True)
        ax.plot(history.get("iteration", history.get("epoch")), history[field])
        ax.set_title(field)
        ax.set_xlabel("iteration" if "iteration" in history else "epoch")
    fig.tight_layout()
    fig.savefig(folder / "training.png", dpi=160)
    plt.close(fig)


def comparison_plots(table, folder):
    folder = Path(folder)
    labels = table["method"].tolist()
    fields = ["evaluation_task_success", "fid_data", "effective_target_class_modes", "background_std_mean"]
    smoke_title = (
        "SMOKE: mechanics only; classifiers are unqualified"
        if table.get("smoke", pd.Series([False])).any()
        else ""
    )
    fig, axes = plt.subplots(1, len(fields), figsize=(16, 4))
    fig.suptitle(smoke_title)
    for ax, field in zip(axes, fields):
        ax.bar(labels, table[field], color=[COLORS[x] for x in labels])
        ax.set_title(field)
        ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(folder / "comparison.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 4))
    fig.suptitle(smoke_title)
    x = np.arange(10)
    for i, method in enumerate(labels):
        masses = np.load(folder.parent / "evaluation" / method / "class_masses.npy")
        ax.bar(x + (i - 1) * 0.25, masses, width=0.25, label=method, color=COLORS[method])
    ax.set_xticks(x)
    ax.set_xlabel("Evaluation-classifier prediction")
    ax.set_ylabel("Generated mass")
    ax.legend()
    fig.tight_layout()
    fig.savefig(folder / "class_distribution.png", dpi=160)
    plt.close(fig)
