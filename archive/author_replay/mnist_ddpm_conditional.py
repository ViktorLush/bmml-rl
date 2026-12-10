"""Class conditional DDPM on the corrupted MNIST of the unconditional source model, trained as that model was.

The source checkpoint is the unconditional U-Net of `1aurent/ddpm-mnist` trained by the notebook
`mnist_1aurent_noisy_colab` for 17 856 updates on 70 000 MNIST images of which 80 percent carry Gaussian noise.
This script is that notebook with one change in the model: `num_class_embeds` is 10, so the label of the image
enters the U-Net through an embedding that is added to the time embedding. The data set, the batch size, the
optimizer, the warmup and cosine learning rate plan, the number of updates, the seed and the mixed precision are
those of the notebook. There is no drop of the label, the model is always conditional.

The output is a source folder for `mnist_distributional_rl`: `run_name/pipeline` with the U-Net and the scheduler,
the data set file, its metadata, `provenance.json` and `run_name/checkpoint_latest/progress.json`."""

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

DATASET_NAME = "mnist_train_test_p0.80_sigma0.35_seed42.npz"
DIFFUSERS_VERSION = "0.35.2"
DATASET_SHA256 = "6e78e2eb72e592059f3325ea1e41471d0e902ad92185a3f24d0b009b55228b96"
AUTHOR_REPO = "1aurent/ddpm-mnist"
AUTHOR_REVISION = "e6ee37a720cd5c9b48fa5be809e5926f49f38246"
AUTHOR_UNET_CONFIG = {
    "_class_name": "UNet2DModel",
    "act_fn": "silu",
    "add_attention": True,
    "attention_head_dim": 8,
    "attn_norm_num_groups": None,
    "block_out_channels": [32, 64, 32],
    "center_input_sample": False,
    "class_embed_type": None,
    "down_block_types": ["DownBlock2D", "AttnDownBlock2D", "DownBlock2D"],
    "downsample_padding": 1,
    "downsample_type": "conv",
    "dropout": 0.0,
    "flip_sin_to_cos": True,
    "freq_shift": 0,
    "in_channels": 1,
    "layers_per_block": 2,
    "mid_block_scale_factor": 1,
    "norm_eps": 1e-05,
    "norm_num_groups": 32,
    "num_class_embeds": None,
    "out_channels": 1,
    "resnet_time_scale_shift": "default",
    "sample_size": 28,
    "time_embedding_type": "positional",
    "up_block_types": ["UpBlock2D", "AttnUpBlock2D", "UpBlock2D"],
    "upsample_type": "conv",
}
AUTHOR_SCHEDULER_CONFIG = {
    "_class_name": "DDPMScheduler",
    "beta_end": 0.02,
    "beta_schedule": "linear",
    "beta_start": 0.0001,
    "clip_sample": True,
    "clip_sample_range": 1.0,
    "dynamic_thresholding_ratio": 0.995,
    "num_train_timesteps": 1000,
    "prediction_type": "epsilon",
    "sample_max_value": 1.0,
    "steps_offset": 0,
    "thresholding": False,
    "timestep_spacing": "leading",
    "trained_betas": None,
    "variance_type": "fixed_small",
}


@dataclass
class TrainingConfig:
    """The `TrainingConfig` of the notebook, `num_class_embeds` and `run_name` apart."""
    train_batch_size: int = 64
    num_epochs: int = 50
    max_steps: int = 17_856
    learning_rate: float = 1e-4
    lr_warmup_steps: int = 500
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    weight_decay: float = 0.01
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 1.0
    mixed_precision: str = "fp16" if torch.cuda.is_available() else "no"
    seed: int = 0
    corruption_seed: int = 42
    corruption_fraction: float = 0.8
    corruption_sigma: float = 0.35
    dataset_split: str = "train+test"
    eval_batch_size: int = 16
    num_inference_steps: int = 1000
    sample_seed: int = 0
    save_image_epochs: int = 10
    num_workers: int = 0
    resume: bool = True
    run_name: str = "p080_sigma035_train_test_seed0_conditional"
    num_class_embeds: int = 10


def file_digest(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def conditional_unet_config(num_class_embeds):
    """The published U-Net config with class embeddings, `class_embed_type` stays None as with `num_class_embeds`."""
    return {**AUTHOR_UNET_CONFIG, "num_class_embeds": num_class_embeds}


class ObservedMNIST(Dataset):
    """The observed mixture with the label of every image, the condition of the model."""

    def __init__(self, images, labels):
        self.images, self.labels = images, labels

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        # [0,255] -> [-1,1]. The clean originals and the corruption mask never enter this batch.
        image = torch.from_numpy(self.images[index].copy()).unsqueeze(0).float() / 127.5 - 1
        return {"images": image, "labels": int(self.labels[index])}


def load_dataset(path):
    """The stored mixture of the notebook, checked against the saved corruption settings and the hash."""
    with np.load(path, allow_pickle=False) as data:
        observed, labels = data["observed"].copy(), data["labels"].copy()
        clean, is_corrupted = data["clean"].copy(), data["is_corrupted"].astype(bool)
        metadata = json.loads(str(data["metadata_json"]))
    assert observed.dtype == np.uint8 and observed.shape == (70000, 28, 28)
    assert labels.shape == (70000,)
    assert int(is_corrupted.sum()) == round(len(clean) * 0.8)
    assert np.array_equal(observed[~is_corrupted], clean[~is_corrupted])
    dataset_config = {
        "schema_version": 1,
        "dataset_split": "train+test",
        "size": len(clean),
        "corruption_fraction": 0.8,
        "corruption_sigma": 0.35,
        "corruption_seed": 42,
        "corruption": "additive_gaussian_clipped_uint8",
        "source_md5": metadata["source_md5"],
    }
    assert {key: value for key, value in metadata.items()} == dataset_config, "Dataset settings differ"
    return observed, labels, is_corrupted, dataset_config


def training_loss(net, noise_scheduler, observed_images, labels):
    """The noise MSE of the notebook, the label of every image goes into the U-Net."""
    noise = torch.randn(observed_images.shape).to(observed_images.device)
    timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (len(observed_images),),
                              device=observed_images.device).long()
    noisy_images = noise_scheduler.add_noise(observed_images, noise, timesteps)
    noise_pred = net(noisy_images, timesteps, class_labels=labels, return_dict=False)[0]
    return F.mse_loss(noise_pred.float(), noise.float())


def sample_labels(count, classes, device):
    """Fixed labels of the sample grid: the classes in order, repeated."""
    return torch.arange(count, device=device) % classes


def train(cfg, model, noise_scheduler, loader, optimizer, lr_scheduler, accelerator, run, total_schedule_steps,
          training_limit, classes):
    """The training loop of the notebook without its resume machinery: the same batches, losses and learning rate
    steps, one optimizer update per batch."""
    assert cfg.gradient_accumulation_steps == 1, "This script implements one update per batch"
    assert training_limit > 0 and cfg.eval_batch_size > 0
    net, opt, schedule = accelerator.prepare(model, optimizer, lr_scheduler)
    global_step = 0
    epoch_loss_sum, epoch_images = 0.0, 0
    step_history, epoch_history = [], []
    per_step = []
    for epoch in range(cfg.num_epochs):
        if global_step >= training_limit:
            break
        net.train()
        # Deterministic per-epoch shuffle, the one of the notebook
        loader.sampler.generator.manual_seed(cfg.seed + epoch)
        last = time.perf_counter()
        for batch_index, batch in enumerate(loader):
            observed_images = batch["images"].to(accelerator.device)
            labels = batch["labels"].to(accelerator.device)
            with accelerator.accumulate(net):
                loss = training_loss(net, noise_scheduler, observed_images, labels)
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite training loss")
                accelerator.backward(loss)
                accelerator.clip_grad_norm_(net.parameters(), cfg.max_grad_norm)
                opt.step()
                schedule.step()
                opt.zero_grad()
            global_step += 1
            epoch_loss_sum += loss.detach().item() * len(observed_images)
            epoch_images += len(observed_images)
            row = {"step": global_step, "epoch": epoch + 1, "batch": batch_index + 1,
                   "loss": loss.detach().item(), "lr": schedule.get_last_lr()[0]}
            step_history.append(row)
            per_step.append(time.perf_counter() - last)
            last = time.perf_counter()
            accelerator.log({"loss": row["loss"], "lr": row["lr"]}, step=global_step)
            epoch_finished = batch_index + 1 == len(loader)
            budget_finished = global_step >= training_limit
            if epoch_finished or budget_finished:
                if epoch_finished:
                    epoch_history.append({"epoch": epoch + 1, "step": global_step,
                                          "train_mse": epoch_loss_sum / epoch_images, "complete_epoch": True})
                    epoch_loss_sum, epoch_images = 0.0, 0
                unwrapped = accelerator.unwrap_model(net)
                save_pipeline(unwrapped, run, DIFFUSERS_VERSION)
                save_histories(run, step_history, epoch_history, global_step, epoch, batch_index, epoch_finished)
                mean_step = sum(per_step) / len(per_step)
                print(json.dumps({"epoch": epoch + 1, "step": global_step, "train_mse": epoch_history[-1]["train_mse"]
                                  if epoch_finished else None, "seconds_per_step": round(mean_step, 4),
                                  "remaining_minutes": round((training_limit - global_step) * mean_step / 60, 1)}), flush=True)
                if epoch_finished and epoch % cfg.save_image_epochs == 0 and not budget_finished:
                    evaluate_samples(unwrapped, accelerator.device, f"epoch_{epoch + 1:03d}", global_step, cfg, classes, run)
            if budget_finished:
                break
    return accelerator.unwrap_model(net), step_history, epoch_history


def save_pipeline(unwrapped, run, diffusers_version):
    """The folder `DDPMPipeline.save_pretrained` writes: the U-Net, the scheduler and the index of the pipeline."""
    from diffusers import DDPMScheduler

    pipeline = run / "pipeline"
    unwrapped.save_pretrained(str(pipeline / "unet"))
    DDPMScheduler.from_config(AUTHOR_SCHEDULER_CONFIG).save_pretrained(str(pipeline / "scheduler"))
    index = {"_class_name": "DDPMPipeline", "_diffusers_version": diffusers_version,
             "scheduler": ["diffusers", "DDPMScheduler"], "unet": ["diffusers", "UNet2DModel"]}
    (pipeline / "model_index.json").write_text(json.dumps(index, indent=2) + "\n")


def save_histories(run, step_history, epoch_history, global_step, epoch, batch_index, epoch_finished):
    latest = run / "checkpoint_latest"
    latest.mkdir(exist_ok=True)
    next_epoch, next_batch = (epoch + 1, 0) if epoch_finished else (epoch, batch_index + 1)
    (latest / "progress.json").write_text(json.dumps({"global_step": global_step, "next_epoch": next_epoch, "next_batch": next_batch}))
    pd.DataFrame(step_history).to_csv(run / "training_steps.csv", index=False)
    pd.DataFrame(epoch_history, columns=["epoch", "step", "train_mse", "complete_epoch"]).to_csv(run / "training_epochs.csv", index=False)


def show_samples(images, labels, title, path):
    side = math.ceil(math.sqrt(len(images)))
    fig, axes = plt.subplots(side, side, figsize=(6, 6), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, image, label in zip(axes.flat, images, labels):
        ax.imshow(image, cmap="gray", vmin=0, vmax=1)
        ax.set_title(str(int(label)), fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


@torch.no_grad()
def conditional_sample(unwrapped, scheduler, batch_size, labels, generator, num_inference_steps):
    """The DDPM sampling loop of `DDPMPipeline`, which takes no class labels, with the labels in every call of the
    U-Net. Images in [0, 1] of shape [batch, height, width, channels]."""
    device = next(unwrapped.parameters()).device
    config = unwrapped.config
    image_shape = (batch_size, config.in_channels, config.sample_size, config.sample_size)
    # The generator is on the processor, as in the notebook: the noise is drawn there and moved to the device
    image = torch.randn(image_shape, generator=generator, dtype=unwrapped.dtype).to(device)
    scheduler.set_timesteps(num_inference_steps)
    for timestep in scheduler.timesteps:
        model_output = unwrapped(image, timestep, class_labels=labels, return_dict=False)[0]
        image = scheduler.step(model_output, timestep, image, generator=generator).prev_sample
    image = image.clamp(-1, 1)
    return ((image + 1) / 2).permute(0, 2, 3, 1).float().cpu().numpy()


@torch.no_grad()
def evaluate_samples(unwrapped, device, suffix, step, cfg, classes, run):
    """Samples of 1 000 DDPM steps from a fixed seed with the classes in order, saved with the grid of the notebook."""
    from diffusers import DDPMScheduler

    was_training = unwrapped.training
    unwrapped.eval()
    # Separate scheduler: sampling should not mutate the training scheduler.
    scheduler = DDPMScheduler.from_config(AUTHOR_SCHEDULER_CONFIG)
    # CPU generator is supported by Diffusers and uses a separate RNG stream.
    generator = torch.Generator(device="cpu").manual_seed(cfg.sample_seed)
    labels = sample_labels(cfg.eval_batch_size, classes, device)
    images = conditional_sample(unwrapped, scheduler, cfg.eval_batch_size, labels, generator, cfg.num_inference_steps)
    np.save(run / f"samples_{suffix}.npy", images)
    np.save(run / f"samples_{suffix}_labels.npy", labels.cpu().numpy())
    show_samples(images, labels.cpu().numpy(), f"DDPM: {step:,} updates, seed {cfg.sample_seed}", run / f"samples_{suffix}.png")
    unwrapped.train(was_training)
    return images


def lr_factor(step, cfg, total_schedule_steps):
    if step < cfg.lr_warmup_steps:
        return step / max(1, cfg.lr_warmup_steps)
    fraction = (step - cfg.lr_warmup_steps) / max(1, total_schedule_steps - cfg.lr_warmup_steps)
    return max(0.0, 0.5 * (1 + math.cos(math.pi * fraction)))


class PlainAccelerator:
    """The few methods of `Accelerator` the loop uses, for the tests on one device without mixed precision."""

    num_processes = 1

    def __init__(self, device):
        self.device = device

    def prepare(self, model, optimizer, lr_scheduler):
        return model.to(self.device), optimizer, lr_scheduler

    @contextmanager
    def accumulate(self, net):
        yield

    def backward(self, loss):
        loss.backward()

    def clip_grad_norm_(self, parameters, max_norm):
        return torch.nn.utils.clip_grad_norm_(parameters, max_norm)

    def unwrap_model(self, net):
        return net

    def log(self, values, step):
        pass


def make_accelerator(cfg):
    """`Accelerator` of the notebook with its mixed precision, one process, the histories go to CSV instead of TensorBoard."""
    from accelerate import Accelerator

    return Accelerator(mixed_precision=cfg.mixed_precision, gradient_accumulation_steps=cfg.gradient_accumulation_steps)


def plot_curves(step_history, epoch_history, run):
    """The training curves of the notebook: batch and mean noise MSE, the MSE of completed epochs, the learning rate."""
    steps_history, epochs_history = pd.DataFrame(step_history), pd.DataFrame(epoch_history)
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    thin = steps_history.iloc[::max(1, len(steps_history) // 2000)]
    axes[0].plot(thin.step, thin.loss, alpha=0.25, label="batch loss")
    axes[0].plot(steps_history.step, steps_history.loss.rolling(100, min_periods=1).mean(), label="mean of 100 batches")
    axes[0].legend()
    axes[0].set(title="Training noise MSE", xlabel="Update", ylabel="MSE")
    if len(epochs_history):
        axes[1].plot(epochs_history.epoch, epochs_history.train_mse, "o-")
    axes[1].set(title="Completed epochs", xlabel="Epoch", ylabel="Mean noise MSE")
    axes[2].plot(steps_history.step, steps_history.lr)
    axes[2].set(title="Learning rate", xlabel="Update", ylabel="LR")
    fig.tight_layout()
    fig.savefig(run / "training_curves.png", dpi=140)
    plt.close(fig)


def final_report(run_name, step_history, epoch_history, parameters, started):
    """The summary of a finished run: the budget, the time, the noise MSE of the last completed epoch and of the last batches."""
    losses = [row["loss"] for row in step_history]
    return {"run_name": run_name, "updates": len(step_history), "seconds": round(time.time() - started, 1),
            "final_epoch_mse": epoch_history[-1]["train_mse"] if epoch_history else None,
            "last_losses_mean_100": sum(losses[-100:]) / max(1, len(losses[-100:])), "parameters": parameters,
            "complete": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, help="the stored mixture of the notebook, checked by its hash")
    parser.add_argument("--output-root", required=True, help="becomes the `source_root` of the RL notebook")
    parser.add_argument("--run-name", default=TrainingConfig.run_name)
    parser.add_argument("--max-steps", type=int, default=TrainingConfig.max_steps, help="training limit in updates, the learning rate plan is not changed by it")
    parser.add_argument("--num-epochs", type=int, default=TrainingConfig.num_epochs)
    parser.add_argument("--mixed-precision", default=None, help="override: fp16 as the notebook, or no")
    args = parser.parse_args()

    cfg = TrainingConfig(run_name=args.run_name, max_steps=args.max_steps, num_epochs=args.num_epochs)
    if args.mixed_precision:
        cfg.mixed_precision = args.mixed_precision
    dataset_path, output_root = Path(args.dataset), Path(args.output_root)
    RUN = output_root / cfg.run_name
    RUN.mkdir(parents=True, exist_ok=True)
    started = time.time()
    from accelerate.utils import set_seed
    from diffusers import DDPMScheduler, UNet2DModel
    from diffusers.optimization import get_cosine_schedule_with_warmup

    set_seed(cfg.seed)
    if not torch.cuda.is_available():
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    checksum = file_digest(dataset_path)
    if checksum != DATASET_SHA256:
        raise ValueError("The data set is not the stored mixture of the source model")
    observed, labels, is_corrupted, dataset_config = load_dataset(dataset_path)
    config = conditional_unet_config(cfg.num_class_embeds)
    model = UNet2DModel.from_config(config)
    noise_scheduler = DDPMScheduler.from_config(AUTHOR_SCHEDULER_CONFIG)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    for filename, content in [("author_unet_config.json", AUTHOR_UNET_CONFIG), ("unet_config.json", config),
                              ("author_scheduler_config.json", AUTHOR_SCHEDULER_CONFIG)]:
        (RUN / filename).write_text(json.dumps(content, indent=2))
    print(json.dumps({"device": device_name, "parameters": parameters, "num_class_embeds": cfg.num_class_embeds,
                      "corrupted": int(is_corrupted.sum()), "clean": int((~is_corrupted).sum()),
                      "labels_per_class": np.bincount(labels).tolist()}), flush=True)

    train_dataloader = DataLoader(ObservedMNIST(observed, labels), batch_size=cfg.train_batch_size, shuffle=True,
                                  generator=torch.Generator().manual_seed(cfg.seed), num_workers=cfg.num_workers,
                                  pin_memory=torch.cuda.is_available(), drop_last=False)
    total_schedule_steps = len(train_dataloader) * cfg.num_epochs
    training_limit = min(cfg.max_steps, total_schedule_steps)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, betas=(cfg.adam_beta1, cfg.adam_beta2),
                                  eps=cfg.adam_epsilon, weight_decay=cfg.weight_decay)
    lr_scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=cfg.lr_warmup_steps,
                                                   num_training_steps=total_schedule_steps)
    provenance = {
        "author_repo": AUTHOR_REPO, "author_revision": AUTHOR_REVISION,
        "model_and_diffusion_config": "published with num_class_embeds 10",
        "learning_rate_and_warmup": "reconstructed_from_tensorboard",
        "batch_and_train_test_union": "inferred_from_1094_batches_per_epoch",
        "optimizer_precision_and_seed": "official_tutorial_defaults_not_author_verified",
        "published_log_steps": 17856, "published_log_elapsed_seconds": 2486.327752828598,
        "published_log_batches_per_epoch": 1094, "inferred_lr_horizon": 54700,
        "dataset_sha256": checksum, "parameters": parameters,
        "differences_from_the_notebook": ["num_class_embeds 10 and the label of the image in every forward pass",
                                          "no TensorBoard, the histories are CSV files",
                                          "no resume of the optimizer state, the progress file is written every epoch",
                                          "num_workers 0"],
        "environment": {"torch": torch.__version__, "device": device_name},
    }
    (RUN / "provenance.json").write_text(json.dumps(provenance, indent=2))
    print(json.dumps({"batches_per_epoch": len(train_dataloader), "lr_horizon": total_schedule_steps,
                      "training_limit": training_limit, "mixed_precision": cfg.mixed_precision}), flush=True)

    accelerator = make_accelerator(cfg)
    final_model, step_history, epoch_history = train(cfg, model, noise_scheduler, train_dataloader, optimizer, lr_scheduler,
                                                     accelerator, RUN, total_schedule_steps, training_limit,
                                                     cfg.num_class_embeds)
    final_images = evaluate_samples(final_model, accelerator.device, "final", len(step_history), cfg, cfg.num_class_embeds, RUN)
    save_pipeline(final_model, RUN, DIFFUSERS_VERSION)

    plot_curves(step_history, epoch_history, RUN)

    # The source folder of the RL notebook: the data set and its metadata next to the run
    shutil.copy2(dataset_path, output_root / DATASET_NAME)
    (RUN / "dataset_metadata.json").write_text(json.dumps({**dataset_config, "sha256": checksum}, indent=2))
    report = final_report(cfg.run_name, step_history, epoch_history, parameters, started)
    (RUN / "complete.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
