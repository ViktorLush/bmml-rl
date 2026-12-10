"""Stage 2: epsilon-MSE DDPM pretraining or immutable local checkpoint import."""

from pathlib import Path
import math
import shutil
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from .data import Images, load_data, splits
from .diffusion import build_model, build_scheduler, amp_context, load_pipeline, save_pipeline
from .plotting import training_plots
from .utils import (
    atomic_json,
    atomic_save,
    bind_run,
    compatible,
    load_checkpoint,
    rng_state,
    restore_rng,
    save_history,
    sha256,
    stream_seed,
    tree_hash,
)


def run(c, device, resume=False, stop_after=None):
    root = Path(c["output"]) / "pretrain"
    data = load_data(c["data"]["path"])
    contract = {
        "stage": "pretrain-v1",
        "seed": c["seed"],
        "model": c["model"],
        "scheduler": c["scheduler"],
        "pretrain": c["pretrain"],
        "dataset": sha256(c["data"]["path"]),
        "split": c["data"]["pretrain_split"],
    }
    source = c["pretrain"]["pretrained_path"]
    if source:
        contract["source_tree"] = tree_hash(source)
    expected = bind_run(root, contract)
    destination = root / "pipeline"
    if source:
        model, scheduler = load_pipeline(source, device, c["model"]["conditional"])
        # Import takes the actual architecture/scheduler, but requires the configured transition protocol.
        for k, v in c["scheduler"].items():
            if scheduler.config[k] != v:
                raise ValueError(f"Imported scheduler disagrees with config: {k}")
        if destination.exists() and tree_hash(destination) != contract["source_tree"]:
            raise ValueError("Imported pipeline artifact was modified")
        if not destination.exists():
            shutil.copytree(source, destination)
        atomic_json(
            {
                "kind": "external_import",
                "source": str(Path(source).resolve()),
                "pipeline_hash": tree_hash(destination),
                "historical_train_test_exposure": "unknown; consult source provenance",
                "signature": expected,
            },
            root / "COMPLETED.json",
        )
        return
    checkpoint = root / "latest.pt"
    if checkpoint.exists() and not resume:
        raise ValueError("Pretrain checkpoint exists; use --resume or a new output directory")
    model, scheduler = build_model(c).to(device), build_scheduler(c)
    cfg = c["pretrain"]
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]
    )
    ids = (
        splits(data, c["seed"])["train"]
        if c["data"]["pretrain_split"] == "train"
        else list(range(len(data["labels"])))
    )
    dataset = Images(data, ids, "observed", model_space=True)
    steps_per_epoch = math.ceil(len(dataset) / cfg["batch_size"])
    total_steps = steps_per_epoch * cfg["epochs"]

    def lr_factor(step):
        if step < cfg["warmup_steps"]:
            return step / max(1, cfg["warmup_steps"])
        progress = (step - cfg["warmup_steps"]) / max(1, total_steps - cfg["warmup_steps"])
        return max(0.0, 0.5 * (1 + math.cos(math.pi * progress)))

    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg["use_amp"] and device.type == "cuda")
    start, history = 1, []
    if resume and checkpoint.exists():
        state = load_checkpoint(checkpoint, device)
        compatible(state, expected)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        lr_scheduler.load_state_dict(state["lr_scheduler"])
        scaler.load_state_dict(state["scaler"])
        history, start = state["history"], state["epoch"] + 1
        restore_rng(state["rng"])
    for epoch in range(start, cfg["epochs"] + 1):
        generator = torch.Generator().manual_seed(stream_seed(c["seed"], 1000 + epoch))
        loader = DataLoader(
            dataset, batch_size=cfg["batch_size"], shuffle=True, generator=generator, num_workers=0
        )
        model.train()
        loss_sum = 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            noise = torch.randn_like(x)
            t = torch.randint(0, scheduler.config.num_train_timesteps, (len(x),), device=device)
            noisy = scheduler.add_noise(x, noise, t)
            optimizer.zero_grad(set_to_none=True)
            with amp_context(device, cfg["use_amp"]):
                prediction = model(noisy, t, class_labels=y if c["model"]["conditional"] else None).sample
                loss = F.mse_loss(prediction.float(), noise)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["max_grad_norm"])
            scaler.step(optimizer)
            scaler.update()
            lr_scheduler.step()
            loss_sum += float(loss.detach()) * len(x)
        history.append(
            {"epoch": epoch, "loss": loss_sum / len(dataset), "learning_rate": lr_scheduler.get_last_lr()[0]}
        )
        atomic_save(
            {
                "signature": expected,
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "lr_scheduler": lr_scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "rng": rng_state(),
                "history": history,
            },
            checkpoint,
        )
        save_history(history, root / "history.csv")
        print("pretrain", history[-1], flush=True)
        if stop_after is not None and epoch >= stop_after and epoch < cfg["epochs"]:
            training_plots(root)
            return
    save_pipeline(model.eval(), scheduler, destination)
    atomic_json(
        {
            "signature": expected,
            "kind": "from_scratch",
            "pipeline_hash": tree_hash(destination),
            "epochs": cfg["epochs"],
            "train_test_exposure": c["data"]["pretrain_split"],
        },
        root / "COMPLETED.json",
    )
    training_plots(root)
