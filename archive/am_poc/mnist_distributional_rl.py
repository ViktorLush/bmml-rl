# %% [markdown]
# # MNIST: GRPO, distributional rewards and Adjoint Matching
#
# Самодостаточный Colab POC, 2026-12-03. Использует ваш сохранённый DDPM.
# По умолчанию цель — чистые восьмёрки. `target_digit=None` выбирает все чистые цифры.
#
# Методы: supervised diffusion fine-tuning, GRPO с classifier reward, categorical KL,
# Gaussian feature KL, MMD и frozen discriminator. Adjoint Matching доступен с
# Gaussian feature KL и MMD. По умолчанию выполняются SFT, classifier-GRPO,
# GRPO-GKL и AM-GKL.
# Остальные методы выбираются в `runs`. Каждая ветка начинает с одного checkpoint.
#
# Это подготовленный код, не результаты эксперимента. `iterations` — число rollout
# итераций. Реальные optimizer updates сохраняются отдельно. POC использует checkpoint,
# который уже видел MNIST train+test. Holdout ниже независим от обучения reward, но не
# от предобучения генератора. Метрики нельзя выдавать за оценку на невиденном MNIST test.
#
# Порядок: GPU runtime, проверить пути и конфигурацию, Run all. Данные и модели
# сохраняются в новой папке Drive. Предобучение не перезаписывается. Повторный запуск
# продолжает полностью сохранённую итерацию, включая optimizer, RNG и reward buffer.

# %%
if __name__ == "__main__":
    import subprocess
    import sys
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-q",
        "diffusers==0.35.2", "huggingface-hub==0.36.0",
        "safetensors==0.6.2", "transformers==4.57.1", "numpy", "matplotlib", "gdown==5.2.0"
    ])

# %%
import copy
import gc
import hashlib
import json
import math
import os
import random
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class Config:
    source_root: str = "/content/drive/MyDrive/mnist_ddpm_1aurent"
    source_run: str = "p080_sigma035_train_test_seed0"
    dataset_name: str = "mnist_train_test_p0.80_sigma0.35_seed42.npz"
    output_root: str = "/content/drive/MyDrive/mnist_distributional_rl"
    experiment: str = "clean8_v1"
    download_shared_if_missing: bool = True
    shared_folder: str = "https://drive.google.com/drive/folders/1FYuEu2oFMNileqp9khNWiS32D861chLw"
    target_digit: int | None = 8
    # A class conditional source UNet generates every image with a label from `target_digits`
    conditional: bool = False
    target_digits: tuple = (5, 6, 7, 8, 9)
    runs: tuple = ("sft", "grpo_class", "grpo_gkl", "am_gkl")
    seeds: tuple = (0,)
    split_seed: int = 2026
    holdout_fraction: float = 0.2
    classifier_epochs: int = 12
    discriminator_updates: int = 400
    feature_dim: int = 32
    sampler_steps: int = 100
    clip_x0: bool = True
    iterations: int = 100
    rollout_size: int = 64
    group_size: int = 16
    training_times: int = 8
    ppo_epochs: int = 2
    learning_rate: float = 1e-5
    clip_ratio: float = 0.1
    advantage_normalization: str = "group_std"
    reference_strength: float = 0.1
    max_grad_norm: float = 1.0
    stats_size: int = 512
    stats_refresh_every: int = 5
    covariance_ridge: float = 0.05
    category_smoothing: float = 0.01
    mmd_bandwidths: tuple = (0.5, 1.0, 2.0)
    eval_size: int = 512
    eval_every: int = 20
    eval_seed: int = 81023
    save_every: int = 5
    max_microbatch: int = 256
    memory_fraction: float = 0.80
    initial_eta_minutes: tuple = (120, 360)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def model_hash(model):
    digest = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        digest.update(key.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".pending")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))
    os.replace(temporary, path)


def atomic_torch(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".pending")
    torch.save(value, temporary)
    os.replace(temporary, path)


def rng_state():
    return {
        "python": random.getstate(), "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    }


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([item.cpu() for item in state["cuda"]])


@contextmanager
def isolated_rng(seed):
    state = rng_state()
    seed_all(seed)
    try:
        yield
    finally:
        restore_rng(state)


def print_eta(stage, seconds, uncertainty=0.25):
    now = datetime.now(timezone(timedelta(hours=3)))
    low = now + timedelta(seconds=max(0, seconds * (1 - uncertainty)))
    high = now + timedelta(seconds=max(0, seconds * (1 + uncertainty)))
    print(f"{stage}: ориентир завершения {low:%d.%m %H:%M}–{high:%H:%M} МСК")


def require_finite(name, tensor):
    if not torch.isfinite(tensor).all():
        raise FloatingPointError(f"Non-finite {name}. Run is not complete.")


def freeze(model):
    model.eval()
    model.requires_grad_(False)
    return model


def chunks(length, size):
    return (slice(start, min(start + size, length)) for start in range(0, length, size))


# %% [markdown]
# ## Данные и происхождение checkpoint
#
# Reward использует только первоначально чистую часть смеси. Чистые оригиналы
# зашумлённых объектов не добавляются. Classifier обучается на всех доступных чистых
# классах. Target distribution и SFT используют одинаковый target subset.
# Независимый evaluator имеет другую инициализацию и собственную сеть.
#
# Shared-folder fallback загружает публичную папку, если её нет в вашем MyDrive.
# Если Drive ограничит скачивание, добавьте папку в MyDrive или укажите локальные пути.

# %%
def load_inputs(cfg, device):
    from diffusers import UNet2DModel
    root = Path(cfg.source_root)
    if not (root / cfg.source_run / "pipeline" / "unet" / "config.json").exists():
        if not cfg.download_shared_if_missing:
            raise FileNotFoundError(f"Set source_root to the source files: {root}")
        import gdown
        root = Path("/content/mnist_shared")
        root.mkdir(parents=True, exist_ok=True)
        gdown.download_folder(cfg.shared_folder, output=str(root), quiet=False,
                              remaining_ok=True)
        if not (root / cfg.source_run).exists():
            candidates = list(root.rglob(cfg.source_run))
            if len(candidates) != 1:
                raise FileNotFoundError("Cannot locate the downloaded run. Set source_root explicitly")
            root = candidates[0].parent
    run = root / cfg.source_run
    dataset_path = root / cfg.dataset_name
    with np.load(dataset_path, allow_pickle=False) as data:
        clean = data["clean"].copy()
        labels = data["labels"].copy()
        mask = ~data["is_corrupted"].astype(bool)
        observed = data["observed"]
        assert np.array_equal(observed[mask], clean[mask])
        metadata = json.loads(str(data["metadata_json"]))
    assert clean.shape[1:] == (28, 28)
    checksum = file_hash(dataset_path)
    saved_metadata = json.loads((run / "dataset_metadata.json").read_text())
    if saved_metadata.get("sha256") != checksum:
        raise ValueError("Source dataset hash does not match the saved run")
    generator = np.random.default_rng(cfg.split_seed)
    train_ids, holdout_ids = [], []
    for digit in range(10):
        indices = np.flatnonzero(mask & (labels == digit))
        generator.shuffle(indices)
        n_holdout = max(1, round(len(indices) * cfg.holdout_fraction))
        holdout_ids.extend(indices[:n_holdout].tolist())
        train_ids.extend(indices[n_holdout:].tolist())
    train_ids = np.array(train_ids)
    holdout_ids = np.array(holdout_ids)
    assert not np.intersect1d(train_ids, holdout_ids).size
    def tensors(indices):
        x = torch.from_numpy(clean[indices].copy()).unsqueeze(1).float() / 127.5 - 1
        y = torch.from_numpy(labels[indices].copy()).long()
        return x.to(device), y.to(device)
    train_x, train_y = tensors(train_ids)
    holdout_x, holdout_y = tensors(holdout_ids)
    choose = torch.ones_like(train_y, dtype=torch.bool)
    choose_holdout = torch.ones_like(holdout_y, dtype=torch.bool)
    if cfg.target_digit is not None:
        choose = train_y == cfg.target_digit
        choose_holdout = holdout_y == cfg.target_digit
    if cfg.conditional:
        if cfg.target_digit is not None or not cfg.target_digits or not set(cfg.target_digits) <= set(range(10)):
            raise ValueError("A conditional run takes its target from one to ten distinct target_digits")
        names = torch.tensor(sorted(set(cfg.target_digits)), device=train_y.device)
        choose = torch.isin(train_y, names)
        choose_holdout = torch.isin(holdout_y, names)
    model = UNet2DModel.from_pretrained(run / "pipeline" / "unet").float().to(device)
    schedule_config = json.loads((run / "pipeline" / "scheduler" / "scheduler_config.json").read_text())
    if schedule_config["prediction_type"] != "epsilon":
        raise ValueError("This notebook requires an epsilon-prediction checkpoint")
    if schedule_config["variance_type"] != "fixed_small":
        raise ValueError("This notebook implements fixed_small DDPM variance")
    if cfg.conditional and model.config.num_class_embeds != 10:
        raise ValueError("conditional=True needs a source UNet with 10 class embeddings")
    if not cfg.conditional and model.config.num_class_embeds is not None:
        raise ValueError("This notebook expects the unconditional source UNet")
    progress_path = run / "checkpoint_latest" / "progress.json"
    source_progress = None
    if progress_path.exists():
        source_progress = json.loads(progress_path.read_text())
        source_progress = {key: source_progress.get(key) for key in ["global_step", "next_epoch", "next_batch"]}
    provenance = {
        "dataset_sha256": checksum, "source_model_sha256": model_hash(model),
        "dataset_metadata": metadata, "source_progress": source_progress,
        "train_ids": train_ids.tolist(), "reward_holdout_ids": holdout_ids.tolist(),
        "source_run": str(run), "source_train_test_leakage": True,
        "conditional": cfg.conditional, "target_digits": sorted(set(cfg.target_digits)) if cfg.conditional else None,
        "target_train_count": int(choose.sum()),
        "target_holdout_count": int(choose_holdout.sum())
    }
    return freeze(model), schedule_config, {
        "train_x": train_x, "train_y": train_y,
        "holdout_x": holdout_x, "holdout_y": holdout_y,
        "target_x": train_x[choose], "target_y": train_y[choose],
        "target_holdout_x": holdout_x[choose_holdout], "target_y": train_y[choose]
    }, provenance


# %% [markdown]
# ## Общий sampler и последняя детерминированная операция
#
# Все ветки используют одну сетку DDPM и fixed_small variance. Сеть предсказывает
# epsilon. Стохастические переходы имеют Gaussian density. Последний шаг t=0
# вычисляется замороженным исходным UNet. Это фиксированный decoder для всех веток,
# поэтому он не добавляет неизвестный policy-gradient член и не требует log(0).
# Для AM градиент terminal reward проходит через этот decoder по входу.
#
# Это изменение относительно обычного DDPMPipeline с обучаемым последним шагом.
# Результаты экспортируются вместе с sampler manifest, их нельзя автоматически
# считать результатами обычного DDPMPipeline. Сетка 100 шагов также отличается от
# исходных 1000. До сравнения обученных моделей сохраняется baseline этой же сетки.

# %%
def reward_values(reward, images, labels=None):
    """The reward of images, with the requested label of every image when the run is conditional."""
    return reward(images) if labels is None else reward(images, labels)


def epsilon_prediction(net, x, t, labels=None):
    """The noise the network predicts, with the class labels of the images when the network is conditional."""
    if labels is None:
        return net(x, t, return_dict=False)[0].float()
    return net(x, t, class_labels=labels, return_dict=False)[0].float()


def condition_labels(cfg, count, device):
    """The labels of the samples of a conditional run: the target classes in order, repeated, none otherwise."""
    if not cfg.conditional:
        return None
    names = torch.tensor(sorted(set(cfg.target_digits)), device=device)
    return names[torch.arange(count, device=device) % len(names)]


class DDPMSampler:
    def __init__(self, config, steps, device, clip_x0=True):
        if config.get("trained_betas") is not None:
            betas = torch.tensor(config["trained_betas"], dtype=torch.float64)
        elif config["beta_schedule"] == "linear":
            betas = torch.linspace(config["beta_start"], config["beta_end"],
                                   config["num_train_timesteps"], dtype=torch.float64)
        else:
            raise ValueError("Source beta schedule must be linear")
        self.abar = (1 - betas).cumprod(0).float().to(device)
        self.times = torch.linspace(len(betas) - 1, 0, steps).round().long().to(device)
        if not (self.times[:-1] > self.times[1:]).all():
            raise ValueError("Sampling timesteps must be strictly decreasing")
        self.clip_x0 = clip_x0
        self.device = device
        self.steps = steps
        self.num_actions = steps - 1
        self.coefficients = []
        for t, previous in zip(self.times[:-1], self.times[1:]):
            a, ap = self.abar[t], self.abar[previous]
            alpha = a / ap
            beta = 1 - alpha
            variance = (1 - ap) / (1 - a) * beta
            if variance <= 0:
                raise ValueError("A trainable transition has zero variance")
            self.coefficients.append((ap.sqrt() * beta / (1 - a),
                                      alpha.sqrt() * (1 - ap) / (1 - a),
                                      variance.sqrt()))
        self.coefficient_tensor = torch.stack([torch.stack(row) for row in self.coefficients])

    def mean_std(self, net, x, k, labels=None):
        t = self.times[k]
        epsilon = epsilon_prediction(net, x, t, labels)
        a = self.abar[t]
        x0 = (x - (1 - a).sqrt() * epsilon) / a.sqrt()
        if self.clip_x0:
            x0 = x0.clamp(-1, 1)
        c0, cx, std = self.coefficients[k]
        return c0 * x0 + cx * x, std

    def decode(self, base, x, labels=None):
        t = self.times[-1]
        a = self.abar[t]
        epsilon = epsilon_prediction(base, x, t, labels)
        return ((x - (1 - a).sqrt() * epsilon) / a.sqrt()).clamp(-1, 1)

    @torch.no_grad()
    def sample(self, net, base, count, microbatch, keep_trajectory=False, labels=None):
        net.eval()
        if labels is not None and len(labels) != count:
            raise ValueError("One label per sampled image is required")
        pieces = []
        # Generate the same random inputs regardless of physical microbatch size.
        initial = torch.randn(count, 1, 28, 28, device=self.device)
        innovations = torch.randn(count, self.num_actions, 1, 28, 28, device=self.device)
        for part in chunks(count, microbatch):
            x = initial[part]
            states, old_logps = [], []
            for k in range(self.num_actions):
                mean, std = self.mean_std(net, x, k, None if labels is None else labels[part])
                next_x = mean + std * innovations[part, k]
                if keep_trajectory:
                    states.append(x)
                    old_logps.append(normal_log_prob(next_x, mean, std))
                x = next_x
            images = self.decode(base, x, None if labels is None else labels[part])
            require_finite("samples", images)
            if keep_trajectory:
                states.append(x)
                pieces.append({"states": torch.stack(states, 1),
                               "old_logps": torch.stack(old_logps, 1), "images": images,
                               "labels": None if labels is None else labels[part]})
            else:
                pieces.append(images)
        if keep_trajectory:
            whole = {key: torch.cat([piece[key] for piece in pieces]) for key in pieces[0] if pieces[0][key] is not None}
            return whole if labels is None else {**whole, "labels": labels}
        return torch.cat(pieces)


def normal_log_prob(value, mean, std):
    return (-0.5 * ((value.float() - mean.float()) / std).square()
            - torch.log(std) - 0.5 * math.log(2 * math.pi)).flatten(1).sum(1)


def transition_kl(mean, reference_mean, std):
    return 0.5 * ((mean - reference_mean) / std).square().flatten(1).sum(1)


# %% [markdown]
# ## Замороженные признаки и независимый evaluator
#
# Одна небольшая CNN даёт признаки reward и class probability. Другая CNN,
# обученная с другим seed, используется только для оценки. Оба classifier видят
# одни и те же разрешённые clean train данные. Это дополнительная разметка,
# одинаково доступная всем reward-веткам, её стоимость учитывается отдельно.
# К признакам добавлены статистики фона и соседних пикселей: один classifier
# может быть нечувствителен к шуму. Эти признаки являются нашей адаптацией.

# %%
class DigitNet(nn.Module):
    def __init__(self, feature_dim=32):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.SiLU(), nn.AvgPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.SiLU(), nn.AvgPool2d(2),
            nn.Flatten(), nn.Linear(64 * 7 * 7, feature_dim), nn.SiLU()
        )
        self.head = nn.Linear(feature_dim, 10)

    def forward(self, x):
        feature = self.body(x)
        return self.head(feature), feature


def noise_features(x):
    x = (x + 1) / 2
    border = torch.cat([x[:, :, :3].flatten(1), x[:, :, -3:].flatten(1),
                        x[:, :, 3:-3, :3].flatten(1), x[:, :, 3:-3, -3:].flatten(1)], 1)
    horizontal = (x[:, :, :, 1:] - x[:, :, :, :-1]).square().mean((1, 2, 3))
    vertical = (x[:, :, 1:, :] - x[:, :, :-1, :]).square().mean((1, 2, 3))
    return torch.stack([border.mean(1), border.square().mean(1), horizontal, vertical], 1)


class FeatureMap(nn.Module):
    def __init__(self, encoder, clean_x):
        super().__init__()
        self.encoder = freeze(encoder)
        with torch.no_grad():
            raw = torch.cat([self.raw(clean_x[part]) for part in chunks(len(clean_x), 256)])
        self.register_buffer("center", raw.mean(0))
        self.register_buffer("scale", raw.std(0).clamp_min(0.05))

    def raw(self, x):
        return torch.cat([self.encoder(x)[1], noise_features(x)], 1)

    def forward(self, x):
        return (self.raw(x) - self.center) / self.scale


def profile_microbatch(model, step_fn, cfg, device, label, work_items=None):
    if device.type != "cuda":
        return 4, {"label": label, "microbatch": 4, "device": "cpu"}
    state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    random_state = rng_state()
    records = []
    size = 4
    try:
        while size <= cfg.max_microbatch:
            model.load_state_dict(state)
            optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
            try:
                torch.cuda.reset_peak_memory_stats(device)
                synchronize(device)
                started = time.perf_counter()
                step_fn(size, optimizer)
                synchronize(device)
                elapsed = time.perf_counter() - started
                peak = torch.cuda.max_memory_allocated(device)
                total = torch.cuda.get_device_properties(device).total_memory
                if peak > cfg.memory_fraction * total:
                    break
                records.append({"microbatch": size, "seconds": elapsed,
                                "examples_per_second": (size if work_items is None else work_items) / elapsed,
                                "peak_bytes": peak})
                size *= 2
            except torch.cuda.OutOfMemoryError:
                model.zero_grad(set_to_none=True)
                break
            finally:
                del optimizer
                gc.collect()
                torch.cuda.empty_cache()
    finally:
        model.load_state_dict(state)
        model.zero_grad(set_to_none=True)
        restore_rng(random_state)
    if not records:
        raise RuntimeError(f"No safe microbatch for {label}")
    best_rate = max(row["examples_per_second"] for row in records)
    best = max((row for row in records if row["examples_per_second"] >= 0.90 * best_rate),
               key=lambda row: row["microbatch"])
    report = {"label": label, "selected": best, "trials": records}
    print(json.dumps(report, ensure_ascii=False))
    return best["microbatch"], report


def train_classifier(cfg, data, path, seed, device):
    seed_all(seed)
    net = DigitNet(cfg.feature_dim).to(device)
    if path.exists():
        saved = torch.load(path, map_location=device, weights_only=False)
        if saved["epochs"] == cfg.classifier_epochs and saved["seed"] == seed:
            net.load_state_dict(saved["model"])
            return freeze(net), saved["report"]
        raise ValueError("Classifier config changed. Use a new experiment directory")
    x, y = data["train_x"], data["train_y"]
    def profile_step(size, optimizer):
        ids = torch.arange(size, device=device) % len(x)
        optimizer.zero_grad(set_to_none=True)
        F.cross_entropy(net(x[ids])[0], y[ids]).backward()
        optimizer.step()
    microbatch, profile = profile_microbatch(net, profile_step, cfg, device, f"classifier_{seed}")
    # Keep a fixed effective batch despite physical microbatch changes.
    batch = 256
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    updates, history = 0, []
    started = time.perf_counter()
    for epoch in range(cfg.classifier_epochs):
        net.train()
        order = torch.randperm(len(x), device=device)
        for part in chunks(len(x), batch):
            ids = order[part]
            optimizer.zero_grad(set_to_none=True)
            for inner in chunks(len(ids), microbatch):
                selected = ids[inner]
                loss = F.cross_entropy(net(x[selected])[0], y[selected], reduction="sum") / len(ids)
                loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1)
            optimizer.step()
            updates += 1
        net.eval()
        with torch.no_grad():
            predictions = torch.cat([net(data["holdout_x"][part])[0].argmax(1)
                                     for part in chunks(len(data["holdout_x"]), microbatch)])
        accuracy = float((predictions == data["holdout_y"]).float().mean())
        history.append({"epoch": epoch + 1, "updates": updates, "reward_holdout_accuracy": accuracy})
        print(history[-1])
        if epoch == 0:
            print_eta(f"Classifier {seed}, оставшиеся эпохи и validation",
                      (time.perf_counter() - started) * (cfg.classifier_epochs - 1))
    report = {"epochs": cfg.classifier_epochs, "optimizer_updates": updates,
              "seconds": time.perf_counter() - started, "seed": seed,
              "profile": profile, "history": history, "complete": True}
    atomic_torch(path, {"model": net.state_dict(), "epochs": cfg.classifier_epochs,
                        "seed": seed, "report": report})
    return freeze(net), report


# %% [markdown]
# ## Rewards
#
# Gaussian feature KL: F(p)=KL(N(mu_p,Sigma_p) || N(mu_q,Sigma_q)). Его отрицательная
# первая вариация по исходному распределению даёт log N_q(z) - log N_p(z), до
# константы. Это сравнение первых двух моментов, не истинная image KL.
#
# MMD: r(x)=2 E_q k(phi(x),phi(y)) - 2 E_p k(phi(x),phi(y)).
# Statistics buffer генерируется отдельно от rollout. Он обновляется каждые
# `stats_refresh_every` итераций, поэтому при значении больше 1 reward использует
# lagged approximation. Все статистики фиксируются внутри обновления.
#
# Categorical KL использует soft class frequencies. Reward равен сумме
# C(c|x)(log q_c - log p_c). Сглаживание цели и p явно задаётся конфигурацией.
# Classifier reward — log C(target|x). Он не гарантирует чистоту или разнообразие.
# Frozen discriminator различает target clean и генерации исходного checkpoint.
# Он обучается в том же признаковом пространстве, затем замораживается.
#
# AM не использует групповые ranks или std: ему нужен градиент reward по изображению.
# Фиксированный scalar reward_scale калибруется на базе и одинаков для GRPO и AM.

# %%
def fit_gaussian(z, ridge):
    z = z.detach().double()
    mean = z.mean(0)
    delta = z - mean
    covariance = delta.T @ delta / len(z)
    covariance = covariance + ridge * torch.eye(z.shape[1], device=z.device, dtype=z.dtype)
    return {"mean": mean, "covariance": covariance,
            "precision": torch.linalg.inv(covariance),
            "logdet": torch.linalg.slogdet(covariance)[1]}


def gaussian_log_density(z, gaussian):
    delta = z.double() - gaussian["mean"]
    quadratic = torch.einsum("bi,ij,bj->b", delta, gaussian["precision"], delta)
    return (-0.5 * (quadratic + gaussian["logdet"] + z.shape[1] * math.log(2 * math.pi))).float()


def gaussian_kl(p, q):
    delta = p["mean"] - q["mean"]
    return 0.5 * (torch.trace(q["precision"] @ p["covariance"])
                  + delta @ q["precision"] @ delta - len(delta)
                  + q["logdet"] - p["logdet"])


def kernel_matrix(x, y, bandwidths):
    distance = (x.square().sum(1, keepdim=True) + y.square().sum(1)[None]
                - 2 * x @ y.T).clamp_min(0) / x.shape[1]
    return sum(torch.exp(-distance / (2 * bandwidth ** 2)) for bandwidth in bandwidths) / len(bandwidths)


def mmd_squared(x, y, bandwidths):
    xx, yy = kernel_matrix(x, x, bandwidths), kernel_matrix(y, y, bandwidths)
    xy = kernel_matrix(x, y, bandwidths)
    return ((xx.sum() - xx.diagonal().sum()) / (len(x) * (len(x) - 1))
            + (yy.sum() - yy.diagonal().sum()) / (len(y) * (len(y) - 1)) - 2 * xy.mean())


class Reward:
    def __init__(self, kind, features, target_x, cfg, discriminator=None):
        self.kind, self.features, self.cfg = kind, features, cfg
        self.discriminator = discriminator
        with torch.no_grad():
            self.target_z = torch.cat([features(target_x[part]) for part in chunks(len(target_x), 256)])
            self.target_probabilities = torch.cat([
                features.encoder(target_x[part])[0].softmax(1) for part in chunks(len(target_x), 256)
            ]).mean(0)
        self.target_gaussian = fit_gaussian(self.target_z, cfg.covariance_ridge)
        if cfg.target_digit is not None:
            self.target_probabilities = torch.zeros_like(self.target_probabilities)
            self.target_probabilities[cfg.target_digit] = 1
        self.target_probabilities = self.smooth(self.target_probabilities)
        self.current_z = None
        self.current_gaussian = None
        self.current_probabilities = None
        self.scale = 1.0

    def smooth(self, probabilities):
        epsilon = self.cfg.category_smoothing
        return (1 - epsilon) * probabilities + epsilon / len(probabilities)

    @torch.no_grad()
    def refresh(self, images):
        self.current_z = torch.cat([self.features(images[part]) for part in chunks(len(images), 256)])
        self.current_gaussian = fit_gaussian(self.current_z, self.cfg.covariance_ridge)
        probabilities = torch.cat([self.features.encoder(images[part])[0].softmax(1)
                                   for part in chunks(len(images), 256)]).mean(0)
        self.current_probabilities = self.smooth(probabilities)

    def raw(self, images, labels=None):
        if self.kind == "class":
            log_probabilities = self.features.encoder(images)[0].log_softmax(1)
            if self.cfg.conditional:
                if labels is None or len(labels) != len(images):
                    raise ValueError("The classifier reward of a conditional run needs the requested label of every image")
                return log_probabilities.gather(1, labels.view(-1, 1)).flatten()
            if self.cfg.target_digit is None:
                raise ValueError("Classifier reward needs a target_digit")
            return log_probabilities[:, self.cfg.target_digit]
        if self.kind == "catkl":
            probability = self.features.encoder(images)[0].softmax(1)
            direction = self.target_probabilities.log() - self.current_probabilities.log()
            return (1 - self.cfg.category_smoothing) * (probability * direction).sum(1)
        z = self.features(images)
        if self.kind == "gkl":
            return gaussian_log_density(z, self.target_gaussian) - gaussian_log_density(z, self.current_gaussian)
        if self.kind == "mmd":
            return 2 * (kernel_matrix(z, self.target_z, self.cfg.mmd_bandwidths).mean(1)
                        - kernel_matrix(z, self.current_z, self.cfg.mmd_bandwidths).mean(1))
        if self.kind == "disc":
            return self.discriminator(z).flatten()
        raise ValueError(self.kind)

    def __call__(self, images, labels=None):
        return self.raw(images, labels) / self.scale

    def state_dict(self):
        return {"current_z": self.current_z, "current_gaussian": self.current_gaussian,
                "current_probabilities": self.current_probabilities, "scale": self.scale}

    def load_state_dict(self, state):
        for key, value in state.items():
            setattr(self, key, value)


def train_discriminator(cfg, features, target_x, base_images, path, device):
    seed_all(119)
    dimension = cfg.feature_dim + 4
    net = nn.Sequential(nn.Linear(dimension, 64), nn.SiLU(), nn.Linear(64, 1)).to(device)
    if path.exists():
        saved = torch.load(path, map_location=device, weights_only=False)
        net.load_state_dict(saved["model"])
        return freeze(net), saved["report"]
    with torch.no_grad():
        real = torch.cat([features(target_x[part]) for part in chunks(len(target_x), 256)])
        fake = torch.cat([features(base_images[part]) for part in chunks(len(base_images), 256)])
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    started = time.perf_counter()
    for update in range(cfg.discriminator_updates):
        real_batch = real[torch.randint(len(real), (256,), device=device)]
        fake_batch = fake[torch.randint(len(fake), (256,), device=device)]
        optimizer.zero_grad(set_to_none=True)
        real_logits, fake_logits = net(real_batch).flatten(), net(fake_batch).flatten()
        loss = 0.5 * (F.softplus(-real_logits).mean() + F.softplus(fake_logits).mean())
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1)
        optimizer.step()
    report = {"optimizer_updates": cfg.discriminator_updates, "seconds": time.perf_counter() - started,
              "real_count": len(real), "fake_count": len(fake), "negative_source": "frozen_base",
              "complete": True}
    atomic_torch(path, {"model": net.state_dict(), "report": report})
    return freeze(net), report


# %% [markdown]
# ## GRPO и lean Adjoint Matching
#
# GRPO: log-probabilities суммируются по всем 784 координатам. Loss и analytic
# transition KL усредняются по выбранным переходам. `ppo_epochs=2` означает два
# optimizer updates по одному rollout. Advantages и old log-probabilities фиксированы.
# `group_std` является практической нормировкой и меняет эффективную силу KL.
# `center` оставляет только центрирование, но тоже использует clipped surrogate.
#
# AM: используем дискретную адаптацию lean adjoint из Appendix E.4 исходной работы.
# Обозначим mean замороженной базы m0, std перехода s, fixed decoder d.
# a_K = -grad_x r(d(x_K)) / reference_strength
# a_k = J_m0(x_k)^T a_(k+1)
# L_AM = mean 0.5 ||(m_theta - m0)/s + s a_k||²
#
# Траектории, m0 и полученные adjoints отсоединены при регрессии. VJP проходит
# через замороженную базу по входу. Это не backprop через всю обучаемую траекторию.
# Positive reward означает cost=-reward. Никаких ranks или detach по изображению
# внутри terminal reward для AM нет. Фиксируются только распределительные статистики.
#
# Конечная сетка, clipping x0 и fixed decoder — адаптации. Мы не заявляем точную
# memoryless-теорему или точную минимизацию endpoint KL на этой дискретизации.
# Для проверки чувствительности к сетке доступны sampler_steps=100, 250, 1000.
# Это разные протоколы, они должны иметь разные experiment directories.

# %%
def group_advantages(rewards, group_size, normalization):
    grouped = rewards.reshape(-1, group_size)
    centered = grouped - grouped.mean(1, keepdim=True)
    std = grouped.std(1, unbiased=False, keepdim=True)
    if normalization == "group_std":
        centered = torch.where(std > 1e-6, centered / std.clamp_min(1e-6), torch.zeros_like(centered))
    elif normalization != "center":
        raise ValueError(normalization)
    return centered.flatten().detach()


def select_transitions(rollout, sampler, count):
    batch = len(rollout["images"])
    selected = torch.randperm(sampler.num_actions, device=sampler.device)[:min(count, sampler.num_actions)]
    sample_ids = torch.arange(batch, device=sampler.device).repeat_interleave(len(selected))
    step_ids = selected.repeat(batch)
    return sample_ids, step_ids


def batch_means(net, sampler, x, step_ids, labels=None):
    # One physical batch can contain different times without changing the transitions.
    times = sampler.times[step_ids]
    epsilon = epsilon_prediction(net, x, times, labels)
    a = sampler.abar[times].view(-1, 1, 1, 1)
    x0 = (x - (1 - a).sqrt() * epsilon) / a.sqrt()
    if sampler.clip_x0:
        x0 = x0.clamp(-1, 1)
    coefficients = sampler.coefficient_tensor[step_ids]
    c0, cx, std = [coefficients[:, index].view(-1, 1, 1, 1) for index in range(3)]
    return c0 * x0 + cx * x, std


def grpo_update(net, base, sampler, rollout, reward, optimizer, cfg, microbatch):
    labels = rollout.get("labels")
    with torch.no_grad():
        values = torch.cat([reward_values(reward, rollout["images"][part], None if labels is None else labels[part])
                           for part in chunks(len(rollout["images"]), microbatch)])
        require_finite("reward", values)
        advantages = group_advantages(values, cfg.group_size, cfg.advantage_normalization)
    sample_ids, step_ids = select_transitions(rollout, sampler, cfg.training_times)
    order = torch.argsort(step_ids)
    sample_ids, step_ids = sample_ids[order], step_ids[order]
    x = rollout["states"][sample_ids, step_ids].detach()
    next_x = rollout["states"][sample_ids, step_ids + 1].detach()
    old_logps = rollout["old_logps"][sample_ids, step_ids].detach()
    with torch.no_grad():
        reference_mean = torch.cat([batch_means(base, sampler, x[part], step_ids[part], None if labels is None else labels[sample_ids[part]])[0]
                                    for part in chunks(len(x), microbatch)])
    stats = []
    net.eval()
    for epoch in range(cfg.ppo_epochs):
        optimizer.zero_grad(set_to_none=True)
        total_loss, total_kl, total_clipped = 0.0, 0.0, 0.0
        for part in chunks(len(x), microbatch):
            mean, std = batch_means(net, sampler, x[part], step_ids[part], None if labels is None else labels[sample_ids[part]])
            logp = normal_log_prob(next_x[part], mean, std)
            log_ratio = logp - old_logps[part]
            require_finite("log ratio", log_ratio)
            if log_ratio.abs().max() > 60:
                raise FloatingPointError("Policy ratio overflow risk. Reduce learning rate and inspect the run.")
            ratio = log_ratio.exp()
            advantage = advantages[sample_ids[part]]
            unclipped = ratio * advantage
            clipped = ratio.clamp(1 - cfg.clip_ratio, 1 + cfg.clip_ratio) * advantage
            kl = transition_kl(mean, reference_mean[part], std)
            loss = (-torch.minimum(unclipped, clipped) + cfg.reference_strength * kl).sum() / len(x)
            require_finite("GRPO loss", loss)
            loss.backward()
            total_loss += float(loss.detach())
            total_kl += float(kl.detach().sum()) / len(x)
            total_clipped += float((ratio.detach().sub(1).abs() > cfg.clip_ratio).sum()) / len(x)
        norm = nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad_norm)
        require_finite("GRPO gradient", norm)
        optimizer.step()
        stats.append({"loss": total_loss, "transition_kl": total_kl, "clip_fraction": total_clipped})
    return {**stats[-1], "reward_mean": float(values.mean()), "reward_std": float(values.std()),
            "optimizer_updates": cfg.ppo_epochs}


def lean_adjoints(base, sampler, rollout, reward, strength, microbatch):
    states = rollout["states"]
    labels = rollout.get("labels")
    adjoints = torch.empty_like(states[:, :-1])
    reference_means = torch.empty_like(adjoints)
    for part in chunks(len(states), microbatch):
        with torch.enable_grad():
            terminal = states[part, -1].detach().requires_grad_(True)
            part_labels = None if labels is None else labels[part]
            cost = -reward_values(reward, sampler.decode(base, terminal, part_labels), part_labels).sum() / strength
            a = torch.autograd.grad(cost, terminal)[0].detach()
        for k in range(sampler.num_actions - 1, -1, -1):
            with torch.enable_grad():
                x = states[part, k].detach().requires_grad_(True)
                mean, _ = sampler.mean_std(base, x, k, None if labels is None else labels[part])
                a = torch.autograd.grad(mean, x, grad_outputs=a, create_graph=False)[0].detach()
            require_finite("lean adjoint", a)
            adjoints[part, k] = a
            reference_means[part, k] = mean.detach()
    return adjoints.detach(), reference_means.detach()


def am_update(net, base, sampler, rollout, reward, optimizer, cfg, microbatch):
    labels = rollout.get("labels")
    adjoints, reference_means = lean_adjoints(base, sampler, rollout, reward,
                                             cfg.reference_strength, microbatch)
    sample_ids, step_ids = select_transitions(rollout, sampler, cfg.training_times)
    order = torch.argsort(step_ids)
    sample_ids, step_ids = sample_ids[order], step_ids[order]
    x = rollout["states"][sample_ids, step_ids].detach()
    a = adjoints[sample_ids, step_ids]
    ref = reference_means[sample_ids, step_ids]
    optimizer.zero_grad(set_to_none=True)
    total_loss, control_norm = 0.0, 0.0
    net.eval()
    for part in chunks(len(x), microbatch):
        mean, std = batch_means(net, sampler, x[part], step_ids[part], None if labels is None else labels[sample_ids[part]])
        control = (mean - ref[part]) / std
        residual = control + std * a[part]
        loss = 0.5 * residual.square().flatten(1).sum(1).sum() / len(x)
        require_finite("AM loss", loss)
        loss.backward()
        total_loss += float(loss.detach())
        control_norm += float(control.detach().square().flatten(1).sum(1).sum()) / len(x)
    norm = nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad_norm)
    require_finite("AM gradient", norm)
    optimizer.step()
    with torch.no_grad():
        values = torch.cat([reward_values(reward, rollout["images"][part], None if labels is None else labels[part])
                           for part in chunks(len(rollout["images"]), microbatch)])
    return {"loss": total_loss, "reward_mean": float(values.mean()),
            "reward_std": float(values.std()), "transition_kl": 0.5 * control_norm,
            "adjoint_rms": float(adjoints.square().mean().sqrt()), "optimizer_updates": 1}


def sft_update(net, sampler, target_x, optimizer, batch_size, microbatch, grad_clip, target_y=None):
    selected = torch.randint(len(target_x), (batch_size,), device=target_x.device)
    if target_y is not None:
        target_y = target_y[selected]
    clean = target_x[selected]
    epsilon = torch.randn_like(clean)
    timesteps = torch.randint(len(sampler.abar), (batch_size,), device=target_x.device)
    a = sampler.abar[timesteps].view(-1, 1, 1, 1)
    noisy = a.sqrt() * clean + (1 - a).sqrt() * epsilon
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    for part in chunks(batch_size, microbatch):
        prediction = epsilon_prediction(net, noisy[part], timesteps[part], None if target_y is None else target_y[part])
        loss = F.mse_loss(prediction, epsilon[part], reduction="sum") / epsilon.numel()
        loss.backward()
        total += float(loss.detach())
    norm = nn.utils.clip_grad_norm_(net.parameters(), grad_clip)
    require_finite("SFT gradient", norm)
    optimizer.step()
    return {"loss": total, "optimizer_updates": 1}


# %% [markdown]
# ## Оценка, сохранение и восстановление
#
# Метрики считаются другой CNN на одинаковых случайных входах sampler. Проверяем
# долю целевого класса, Gaussian feature KL, MMD, фон, внутриклассовое разнообразие
# и расстояние до ближайших clean train объектов. Низкое расстояние само по себе
# не доказывает запоминание, поэтому рядом сохраняется расстояние до holdout.
# Даже независимая CNN может ошибаться на adversarial или шумных изображениях.
# Смотрите также фиксированную сетку примеров. Метрики не заменяют друг друга.
#
# `complete=true` появляется только после всех итераций и итоговой оценки.
# После остановки возобновляется последний атомарно сохранённый checkpoint.
# Работа после него повторяется. Неполные результаты имеют отдельный статус.
# Равные iterations не означают равные optimizer updates или равное время.
# SFT и AM делают один update, GRPO делает `ppo_epochs` updates на итерацию.

# %%
ALLOWED_RUNS = {
    "sft", "grpo_class", "grpo_catkl", "grpo_gkl", "grpo_mmd", "grpo_disc",
    "am_gkl", "am_mmd", "am_disc", "am_class"
}


def validate_config(cfg):
    if not cfg.runs or set(cfg.runs) - ALLOWED_RUNS:
        raise ValueError(f"Choose runs from {sorted(ALLOWED_RUNS)}")
    if len(set(cfg.runs)) != len(cfg.runs) or len(set(cfg.seeds)) != len(cfg.seeds):
        raise ValueError("Duplicate methods or seeds")
    if cfg.target_digit is not None and cfg.target_digit not in range(10):
        raise ValueError("target_digit must be None or an integer from 0 to 9")
    if cfg.conditional and cfg.target_digit is not None:
        raise ValueError("A conditional run takes its target from target_digits, set target_digit to None")
    if cfg.target_digit is None and not cfg.conditional and {"grpo_class", "am_class"} & set(cfg.runs):
        raise ValueError("grpo_class and am_class require a target_digit or a conditional model")
    if cfg.rollout_size % cfg.group_size or cfg.group_size < 2:
        raise ValueError("rollout_size must be divisible by group_size >= 2")
    positive = [cfg.iterations, cfg.training_times, cfg.ppo_epochs, cfg.learning_rate,
                cfg.reference_strength, cfg.stats_refresh_every, cfg.eval_every,
                cfg.save_every, cfg.classifier_epochs, cfg.discriminator_updates]
    if min(positive) <= 0 or cfg.stats_size < 2 or cfg.eval_size < 2:
        raise ValueError("Positive training budgets and at least two evaluation samples required")
    if not 2 <= cfg.sampler_steps <= 1000:
        raise ValueError("sampler_steps must be between 2 and 1000")
    if not 0 < cfg.holdout_fraction < 1 or not 0 < cfg.category_smoothing < 1:
        raise ValueError("holdout_fraction and category_smoothing must be in (0,1)")
    if cfg.covariance_ridge <= 0 or min(cfg.mmd_bandwidths) <= 0:
        raise ValueError("Positive covariance ridge and kernel bandwidths required")
    if not 0 < cfg.clip_ratio < 1 or not 0 < cfg.memory_fraction < 1:
        raise ValueError("Invalid clip_ratio or memory_fraction")
    if cfg.max_microbatch < 4 or cfg.advantage_normalization not in {"center", "group_std"}:
        raise ValueError("Invalid microbatch cap or advantage normalization")


def check_manifest(path, value):
    # Normalize tuples to JSON lists before comparing a resumed protocol.
    normalized = json.loads(json.dumps(value))
    if path.exists():
        previous = json.loads(path.read_text())
        if previous != normalized:
            raise ValueError(f"Protocol changed at {path}. Choose a new experiment name.")
    else:
        atomic_json(path, normalized)


def objective_config(cfg):
    result = asdict(cfg)
    for key in ["runs", "seeds", "initial_eta_minutes"]:
        result.pop(key)
    return result


@torch.no_grad()
def encode_batch(features, images, microbatch):
    return torch.cat([features(images[part]) for part in chunks(len(images), microbatch)])


def save_image_grid(images, path):
    import matplotlib.pyplot as plt
    images = images[:64].detach().cpu()
    columns = 8
    rows = math.ceil(len(images) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(columns, rows), squeeze=False)
    for index, ax in enumerate(axes.flat):
        ax.axis("off")
        if index < len(images):
            ax.imshow((images[index, 0] + 1) / 2, cmap="gray", vmin=0, vmax=1)
    fig.tight_layout(pad=0.1)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def mmd_evaluation_reference(target):
    """Real images for the MMD of the evaluation: as many as the evaluation sample, a fixed seeded choice."""
    if len(target) < 2:
        raise ValueError("MMD evaluation requires at least two reference images")
    count = min(512, len(target))
    positions = np.sort(np.random.default_rng(20261204).choice(len(target), count, replace=False))
    return target[torch.as_tensor(positions, device=target.device)]


@torch.no_grad()
def nearest_distance(query, reference, microbatch=128):
    return torch.cat([torch.cdist(query[part], reference).amin(1)
                      for part in chunks(len(query), microbatch)]).mean()


@torch.no_grad()
def evaluate(net, base, sampler, evaluator, data, cfg, microbatch, folder, iteration, updates):
    started = time.perf_counter()
    with isolated_rng(cfg.eval_seed):
        requested = condition_labels(cfg, cfg.eval_size, sampler.device)
        images = sampler.sample(net, base, cfg.eval_size, microbatch, labels=requested)
    z = encode_batch(evaluator, images, microbatch)
    target = encode_batch(evaluator, data["target_holdout_x"], microbatch)
    train = encode_batch(evaluator, data["target_x"], microbatch)
    mmd_target = mmd_evaluation_reference(target)
    probabilities = torch.cat([evaluator.encoder(images[part])[0].softmax(1)
                               for part in chunks(len(images), microbatch)])
    labels = probabilities.argmax(1)
    mean_probabilities = probabilities.mean(0)
    hard_frequencies = torch.bincount(labels, minlength=10).float() / len(images)
    selected = torch.ones(len(images), device=images.device, dtype=torch.bool)
    if cfg.target_digit is not None:
        selected = labels == cfg.target_digit
    elif cfg.conditional:
        selected = torch.isin(labels, requested.unique())
    within_class_variance = None
    if selected.sum() >= 2:
        within_class_variance = float(z[selected].var(0, unbiased=False).sum())
    report = {
        "iteration": iteration, "optimizer_updates": updates, "sample_count": len(images),
        "eval_seed": cfg.eval_seed, "sampler_steps": cfg.sampler_steps,
        "gaussian_feature_kl": float(gaussian_kl(fit_gaussian(z, cfg.covariance_ridge),
                                                fit_gaussian(target, cfg.covariance_ridge))),
        "mmd2_unbiased": float(mmd_squared(z, mmd_target, cfg.mmd_bandwidths)),
        "mmd_generated_count": len(z), "mmd_reference_count": len(mmd_target), "mmd_reference_seed": 20261204,
        "target_class_rate": float(selected.float().mean()) if cfg.target_digit is not None or cfg.conditional else None,
        "conditioning_accuracy": float((labels == requested).float().mean()) if cfg.conditional else None,
        "class_frequencies": hard_frequencies.tolist(),
        "soft_class_frequencies": mean_probabilities.tolist(),
        "mean_classifier_confidence": float(probabilities.amax(1).mean()),
        "background_energy": float(noise_features(images)[:, 1].mean()),
        "feature_variance_trace": float(z.var(0, unbiased=False).sum()),
        "target_class_feature_variance_trace": within_class_variance,
        "nearest_train_feature_distance": float(nearest_distance(z, train)),
        "nearest_holdout_feature_distance": float(nearest_distance(z, target)),
        "reward_holdout_is_independent_of_pretraining": False
    }
    synchronize(sampler.device)
    report["seconds"] = time.perf_counter() - started
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"eval_{iteration:05d}"
    save_image_grid(images, folder / f"{stem}.png")
    atomic_torch(folder / f"{stem}_samples.pt", images.cpu())
    # Include metrics, image export and serialization in the evaluation cost.
    report["seconds"] = time.perf_counter() - started
    atomic_json(folder / f"{stem}.json", report)
    print({key: report[key] for key in ["iteration", "optimizer_updates", "gaussian_feature_kl",
                                      "mmd2_unbiased", "target_class_rate"]})
    return report


@torch.no_grad()
def validate_discriminator(discriminator, features, holdout_x, fresh_fake, microbatch):
    real_logits = discriminator(encode_batch(features, holdout_x, microbatch)).flatten()
    fake_logits = discriminator(encode_batch(features, fresh_fake, microbatch)).flatten()
    return {
        "holdout_real_count": len(real_logits), "fresh_fake_count": len(fake_logits),
        "balanced_accuracy": float(0.5 * ((real_logits > 0).float().mean()
                                           + (fake_logits < 0).float().mean())),
        "balanced_bce": float(0.5 * (F.softplus(-real_logits).mean() + F.softplus(fake_logits).mean()))
    }


def sample_cached(path, sampler, base, count, microbatch, seed, cfg=None):
    """Cached images of the base model with their labels, `cfg` sets the labels of a conditional run."""
    if path.exists():
        return torch.load(path, map_location=sampler.device, weights_only=True)
    with isolated_rng(seed):
        images = sampler.sample(base, base, count, microbatch, labels=condition_labels(cfg, count, sampler.device) if cfg is not None else None)
    atomic_torch(path, images.cpu())
    return images


def profile_sampling(base, sampler, cfg):
    if sampler.device.type != "cuda":
        return 4, {"device": "cpu", "microbatch": 4}
    rows = []
    with isolated_rng(662):
        size = 4
        while size <= cfg.max_microbatch:
            try:
                torch.cuda.reset_peak_memory_stats(sampler.device)
                synchronize(sampler.device)
                start = time.perf_counter()
                sampler.sample(base, base, size, size, labels=condition_labels(cfg, size, sampler.device))
                synchronize(sampler.device)
                seconds = time.perf_counter() - start
                peak = torch.cuda.max_memory_allocated(sampler.device)
                total = torch.cuda.get_device_properties(sampler.device).total_memory
                if peak > cfg.memory_fraction * total:
                    break
                rows.append({"microbatch": size, "seconds": seconds,
                             "samples_per_second": size / seconds, "peak_bytes": peak})
            except torch.cuda.OutOfMemoryError:
                break
            finally:
                gc.collect()
                torch.cuda.empty_cache()
            size *= 2
    if not rows:
        raise RuntimeError("Not enough memory to sample even four images")
    best_rate = max(row["samples_per_second"] for row in rows)
    best = max((row for row in rows if row["samples_per_second"] >= 0.90 * best_rate),
               key=lambda row: row["microbatch"])
    return best["microbatch"], {"selected": best, "trials": rows}


def profile_policy(net, base, sampler, reward, data, cfg, method, sampling_microbatch):
    # Benchmark complete optimizer steps, with fixed effective batch and real VJPs.
    with isolated_rng(771):
        rollout = None
        if method != "sft":
            rollout = sampler.sample(net, base, cfg.rollout_size, sampling_microbatch, True,
                                     labels=condition_labels(cfg, cfg.rollout_size, sampler.device))
        def step(size, optimizer):
            if method == "sft":
                sft_update(net, sampler, data["target_x"], optimizer, cfg.rollout_size, size, cfg.max_grad_norm,
                       data.get("target_y"))
            elif method.startswith("grpo_"):
                grpo_update(net, base, sampler, rollout, reward, optimizer, cfg, size)
            else:
                am_update(net, base, sampler, rollout, reward, optimizer, cfg, size)
        items = cfg.rollout_size * (1 if method == "sft" else min(cfg.training_times, sampler.num_actions))
        result = profile_microbatch(net, step, cfg, sampler.device, method, work_items=items)
    return result


def run_method(method, seed, base, sampler, features, evaluator, discriminator,
               data, cfg, root, base_statistics, calibration, sampling_microbatch):
    folder = root / f"{method}_seed{seed}"
    folder.mkdir(exist_ok=True)
    check_manifest(folder / "protocol.json", {
        "method": method, "seed": seed, "config": objective_config(cfg),
        "source_model_sha256": model_hash(base),
        "initialization": "same_frozen_noisy_checkpoint",
        "optimizer": "AdamW", "weight_decay": 0, "schedule": "constant",
        "effective_sft_batch": cfg.rollout_size, "sampling_microbatch": sampling_microbatch,
        "reference_penalty": "mean_selected_transition_KL" if method.startswith("grpo") else
                             "AM_control_cost" if method.startswith("am") else "none"
    })
    report_path = folder / "report.json"
    if report_path.exists():
        report = json.loads(report_path.read_text())
        if report["complete"]:
            print(f"Already complete: {folder.name}")
            return report
    seed_all(seed)
    net = copy.deepcopy(base).requires_grad_(True).eval()
    reward = None
    if method != "sft":
        reward = Reward(method.split("_", 1)[1], features, data["target_x"], cfg, discriminator)
        reward.refresh(base_statistics)
        with torch.no_grad():
            calibration_labels = condition_labels(cfg, len(calibration), sampler.device)
            scores = torch.cat([reward_values(reward.raw, calibration[part], None if calibration_labels is None else calibration_labels[part])
                               for part in chunks(len(calibration), sampling_microbatch)])
            reward.scale = max(float(scores.std(unbiased=False)), 1e-3)
    checkpoint_path = folder / "checkpoint.pt"
    history, evaluations = [], []
    completed, updates, prior_seconds = 0, 0, 0.0
    saved = None
    if checkpoint_path.exists():
        saved = torch.load(checkpoint_path, map_location=sampler.device, weights_only=False)
        net.load_state_dict(saved["model"])
        microbatch, profile = saved["microbatch"], saved["profile"]
    else:
        profiling_started = time.perf_counter()
        microbatch, profile = profile_policy(net, base, sampler, reward, data, cfg, method, sampling_microbatch)
        prior_seconds = time.perf_counter() - profiling_started
    optimizer = torch.optim.AdamW(net.parameters(), lr=cfg.learning_rate, weight_decay=0)
    if saved is not None:
        optimizer.load_state_dict(saved["optimizer"])
        if reward is not None:
            reward.load_state_dict(saved["reward"])
        completed, updates = saved["iteration"], saved["optimizer_updates"]
        history, evaluations = saved["history"], saved["evaluations"]
        prior_seconds = saved["seconds_including_profile_eval_checkpoints"]
        restore_rng(saved["rng"])
        del saved
    start = time.perf_counter()
    last_saved = completed

    def save_checkpoint():
        nonlocal last_saved
        atomic_torch(checkpoint_path, {
            "model": net.state_dict(), "optimizer": optimizer.state_dict(),
            "iteration": completed, "optimizer_updates": updates, "rng": rng_state(),
            "reward": reward.state_dict() if reward is not None else None,
            "microbatch": microbatch, "profile": profile, "history": history,
            "evaluations": evaluations,
            "seconds_including_profile_eval_checkpoints": prior_seconds + time.perf_counter() - start
        })
        last_saved = completed

    atomic_json(report_path, {"complete": False, "status": "running", "iteration": completed,
                              "last_saved_iteration": last_saved, "configured_iterations": cfg.iterations})
    try:
        for iteration in range(completed + 1, cfg.iterations + 1):
            synchronize(sampler.device)
            tick = time.perf_counter()
            if sampler.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(sampler.device)
            refresh_seconds = 0.0
            if reward is not None and reward.kind in {"gkl", "mmd", "catkl"}:
                if (iteration - 1) % cfg.stats_refresh_every == 0:
                    refresh_start = time.perf_counter()
                    buffer = sampler.sample(net, base, cfg.stats_size, sampling_microbatch,
                                        labels=condition_labels(cfg, cfg.stats_size, sampler.device))
                    reward.refresh(buffer)
                    del buffer
                    synchronize(sampler.device)
                    refresh_seconds = time.perf_counter() - refresh_start
            sample_seconds = 0.0
            if method == "sft":
                row = sft_update(net, sampler, data["target_x"], optimizer,
                                 cfg.rollout_size, microbatch, cfg.max_grad_norm, data.get("target_y"))
            else:
                sample_start = time.perf_counter()
                rollout = sampler.sample(net, base, cfg.rollout_size, sampling_microbatch, True,
                                     labels=condition_labels(cfg, cfg.rollout_size, sampler.device))
                synchronize(sampler.device)
                sample_seconds = time.perf_counter() - sample_start
                update = grpo_update if method.startswith("grpo") else am_update
                row = update(net, base, sampler, rollout, reward, optimizer, cfg, microbatch)
                del rollout
            synchronize(sampler.device)
            completed = iteration
            updates += row.pop("optimizer_updates")
            row.update({"iteration": iteration, "optimizer_updates": updates,
                        "seconds": time.perf_counter() - tick, "statistics_seconds": refresh_seconds,
                        "rollout_seconds": sample_seconds,
                        "peak_bytes": torch.cuda.max_memory_allocated(sampler.device)
                        if sampler.device.type == "cuda" else None})
            history.append(row)
            if iteration % cfg.eval_every == 0 or iteration == cfg.iterations:
                evaluations.append(evaluate(net, base, sampler, evaluator, data, cfg,
                                            sampling_microbatch, folder, iteration, updates))
            if iteration % cfg.save_every == 0 or iteration == cfg.iterations:
                save_checkpoint()
                atomic_json(report_path, {"complete": False, "status": "running",
                                          "iteration": completed, "optimizer_updates": updates,
                                          "last_saved_iteration": last_saved,
                                          "configured_iterations": cfg.iterations})
            if iteration == 1 or iteration % cfg.save_every == 0:
                print(folder.name, row)
                # The first refresh makes the early estimate deliberately conservative.
                mean_step = sum(item["seconds"] for item in history) / len(history)
                eval_file = root / "base" / "eval_00000.json"
                eval_seconds = evaluations[-1]["seconds"] if evaluations else (
                    json.loads(eval_file.read_text())["seconds"] if eval_file.exists() else mean_step)
                remaining = cfg.iterations - iteration
                print_eta(f"{folder.name}, обучение, оставшиеся оценки и экспорт",
                          remaining * mean_step + math.ceil(remaining / cfg.eval_every) * eval_seconds + 60)
        if not evaluations or evaluations[-1]["iteration"] != cfg.iterations:
            evaluations.append(evaluate(net, base, sampler, evaluator, data, cfg,
                                        sampling_microbatch, folder, completed, updates))
        if hasattr(net, "save_pretrained"):
            net.save_pretrained(folder / "unet")
        else:
            atomic_torch(folder / "unet.pt", net.state_dict())
        atomic_json(folder / "sampler_manifest.json", {
            "sampler": "DDPMSampler defined in this notebook", "timesteps": sampler.times.tolist(),
            "clip_x0": sampler.clip_x0, "terminal_decoder": "frozen_source_UNet_t0",
            "source_root": cfg.source_root, "source_run": cfg.source_run,
            "source_model_sha256": model_hash(base), "epsilon_prediction": True,
            "requires_frozen_source_weights_for_inference": True
        })
        save_checkpoint()
        report = {
            "complete": True, "status": "complete", "method": method, "seed": seed,
            "iterations": completed, "configured_iterations": cfg.iterations,
            "optimizer_updates": updates, "schedule": "constant_lr",
            "seconds_including_profile_eval_checkpoints": prior_seconds + time.perf_counter() - start,
            "training_and_rollout_seconds": sum(row["seconds"] for row in history),
            "evaluation_seconds": sum(row["seconds"] for row in evaluations),
            "shared_reward_preparation_included": False,
            "sft_data_presentations": completed * cfg.rollout_size if method == "sft" else 0,
            "sft_effective_epochs": completed * cfg.rollout_size / len(data["target_x"]) if method == "sft" else None,
            "history": history, "evaluations": evaluations, "profile": profile,
            "reward_scale": reward.scale if reward is not None else None,
            "final_evaluation": evaluations[-1]
        }
        atomic_json(report_path, report)
        return report
    except BaseException as error:
        atomic_json(report_path, {
            "complete": False, "status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
            "iteration": completed, "optimizer_updates": updates, "last_saved_iteration": last_saved,
            "configured_iterations": cfg.iterations, "error": repr(error),
            "resume_from": str(checkpoint_path) if checkpoint_path.exists() else "initialization"
        })
        raise
    finally:
        del optimizer, net
        gc.collect()
        if sampler.device.type == "cuda":
            torch.cuda.empty_cache()


# %% [markdown]
# ## Запуск выбранных веток
#
# Сначала выполняются обучение двух classifier, профиль sampler, baseline и
# подготовка reward buffers. Затем каждая ветка и seed запускаются независимо.
# Физический microbatch измеряется на полном шаге с backward и optimizer update.
# Для AM профиль включает полный проход lean adjoint по всем временам.
# Пробные обновления откатываются и учитываются только в затратах profiling.
#
# Начальный диапазон времени в Config — грубый пользовательский резерв,
# не измеренная скорость T4. После подготовки и первых итераций печатается
# уточнённый ETA в московском времени. Окончательный бюджет включает оценку.
# Не меняйте протокол внутри существующего experiment directory.
# Можно добавлять новые methods и seeds, остальные изменения требуют новой папки.

# %%
def plot_results(root, reports):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    keys = ["gaussian_feature_kl", "mmd2_unbiased", "target_class_rate"]
    for report in reports:
        if not report.get("complete"):
            continue
        points = report["evaluations"]
        for ax, key in zip(axes, keys):
            pairs = [(point["optimizer_updates"], point[key]) for point in points if point[key] is not None]
            if pairs:
                ax.plot(*zip(*pairs), marker="o", label=f'{report["method"]}, seed {report["seed"]}')
            ax.set_xlabel("Actual optimizer updates")
            ax.set_ylabel(key)
    for ax in axes:
        if ax.lines:
            ax.legend(fontsize=7)
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(root / "metrics.png", dpi=140)
    plt.show()
    plt.close(fig)


def run_suite(cfg):
    validate_config(cfg)
    if not torch.cuda.is_available():
        raise RuntimeError("Enable a GPU runtime in Colab before running the experiment")
    from diffusers import __version__ as diffusers_version
    device = torch.device("cuda")
    seed_all(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # These settings improve reproducibility, they do not guarantee bitwise identity across GPUs.
    started = time.perf_counter()
    low, high = cfg.initial_eta_minutes
    print_eta("Весь выбранный набор, подготовка, profiling, обучение и оценки. Пока без замера",
              (low + high) * 30, uncertainty=(high - low) / (high + low))
    print("GPU:", torch.cuda.get_device_name(device))
    root = Path(cfg.output_root) / cfg.experiment
    root.mkdir(parents=True, exist_ok=True)
    base, scheduler_config, data, provenance = load_inputs(cfg, device)
    if min(len(data["target_x"]), len(data["target_holdout_x"])) < 2:
        raise ValueError("Not enough target samples for training and held-out MMD")
    environment = {
        "torch": torch.__version__, "diffusers": diffusers_version, "numpy": np.__version__,
        "gpu": torch.cuda.get_device_name(device), "precision": "float32",
        "implementation": "mnist_distributional_rl_v1_2026_12_03"
    }
    check_manifest(root / "manifest.json", {"config": objective_config(cfg), "provenance": provenance,
                                           "scheduler": scheduler_config, "environment": environment})
    atomic_json(root / "suite_status.json", {"complete": False, "status": "preparing",
                                             "selected_methods": cfg.runs, "seeds": cfg.seeds})
    aux = root / "auxiliary"
    aux.mkdir(exist_ok=True)
    classifier, classifier_report = train_classifier(cfg, data, aux / "reward_classifier.pt", 101, device)
    evaluator_net, evaluator_report = train_classifier(cfg, data, aux / "evaluation_classifier.pt", 307, device)
    features = FeatureMap(classifier, data["train_x"]).to(device)
    evaluator = FeatureMap(evaluator_net, data["train_x"]).to(device)
    atomic_torch(aux / "feature_normalization.pt", {
        "reward_center": features.center.cpu(), "reward_scale": features.scale.cpu(),
        "evaluator_center": evaluator.center.cpu(), "evaluator_scale": evaluator.scale.cpu()
    })
    sampler = DDPMSampler(scheduler_config, cfg.sampler_steps, device, cfg.clip_x0)
    profile_path = aux / "sampling_profile.json"
    if profile_path.exists():
        sampling_profile = json.loads(profile_path.read_text())
        sampling_microbatch = sampling_profile["selected"]["microbatch"]
    else:
        sampling_microbatch, sampling_profile = profile_sampling(base, sampler, cfg)
        atomic_json(profile_path, sampling_profile)
    print("Sampling microbatch:", sampling_microbatch)
    # Independent random streams for statistics, reward calibration, discriminator and evaluation.
    base_statistics = sample_cached(aux / "base_statistics.pt", sampler, base,
                                    cfg.stats_size, sampling_microbatch, 71001, cfg)
    calibration = sample_cached(aux / "reward_calibration.pt", sampler, base,
                                max(128, cfg.rollout_size), sampling_microbatch, 71002, cfg)
    baseline_path = root / "base" / "eval_00000.json"
    if baseline_path.exists():
        baseline = json.loads(baseline_path.read_text())
    else:
        baseline = evaluate(base, base, sampler, evaluator, data, cfg, sampling_microbatch,
                            root / "base", 0, 0)
    discriminator, discriminator_report = None, None
    if {"grpo_disc", "am_disc"} & set(cfg.runs):
        fake = sample_cached(aux / "discriminator_train_fake.pt", sampler, base,
                             max(2048, cfg.stats_size), sampling_microbatch, 71003, cfg)
        discriminator, discriminator_report = train_discriminator(
            cfg, features, data["target_x"], fake, aux / "discriminator.pt", device)
        fresh_fake = sample_cached(aux / "discriminator_holdout_fake.pt", sampler, base,
                                   cfg.stats_size, sampling_microbatch, 71004, cfg)
        discriminator_report["validation"] = validate_discriminator(
            discriminator, features, data["target_holdout_x"], fresh_fake, sampling_microbatch)
        atomic_json(aux / "discriminator_report.json", discriminator_report)
        del fake, fresh_fake
    preparation = {
        "current_invocation_seconds": time.perf_counter() - started,
        "reward_classifier": classifier_report, "independent_evaluator": evaluator_report,
        "discriminator": discriminator_report, "sampling_profile": sampling_profile,
        "source_pretraining": {"reported_optimizer_updates": 17856, "approximate_epochs": 16.3218,
                               "configured_lr_horizon_updates": 54700,
                               "reported_training_call_minutes": 31.3,
                               "source": "saved pretraining notebook outputs, not rerun here"},
        "note": "Cached auxiliary reports retain their original training duration. Current invocation time includes cache reads."
    }
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    atomic_json(aux / f"preparation_{stamp}.json", preparation)
    # Rollout and refresh costs are measurable now. AM and GRPO compute is still estimated.
    sampling_rate = sampling_profile["selected"]["samples_per_second"]
    sample_estimate = cfg.iterations * cfg.rollout_size + math.ceil(cfg.iterations / cfg.stats_refresh_every) * cfg.stats_size
    per_rl_method = sample_estimate / sampling_rate + math.ceil(cfg.iterations / cfg.eval_every) * baseline["seconds"]
    print_eta("Оставшиеся ветки, оценки и экспорт, предварительно по скорости sampler",
              len(cfg.seeds) * sum((2.5 * per_rl_method if method.startswith("am") else
                                    1.5 * per_rl_method if method.startswith("grpo") else
                                    math.ceil(cfg.iterations / cfg.eval_every) * baseline["seconds"] + 300)
                                   for method in cfg.runs), uncertainty=0.5)
    reports = []
    for method in cfg.runs:
        for seed in cfg.seeds:
            report = run_method(method, seed, base, sampler, features, evaluator, discriminator,
                                data, cfg, root, base_statistics, calibration, sampling_microbatch)
            reports.append(report)
            atomic_json(root / "suite_status.json", {
                "complete": False, "status": "running",
                "finished": [{"method": item["method"], "seed": item["seed"],
                              "optimizer_updates": item["optimizer_updates"]} for item in reports],
                "selected_methods": cfg.runs, "seeds": cfg.seeds
            })
    if not all(report["complete"] and report["iterations"] == cfg.iterations and
               report["final_evaluation"]["iteration"] == cfg.iterations for report in reports):
        raise RuntimeError("Incomplete suite. Do not interpret it as a completed comparison")
    plot_results(root, reports)
    summary = {
        "complete": True, "status": "complete", "config": asdict(cfg), "baseline": baseline,
        "preparation_report": str(aux / f"preparation_{stamp}.json"),
        "current_invocation_seconds": time.perf_counter() - started,
        "comparability": {
            "shared": ["source checkpoint", "target clean data", "sampler and frozen terminal decoder",
                       "evaluation encoder and random inputs", "float32", "constant learning rate"],
            "different": ["objective and optimizer update count", "reward and advantage normalization",
                          "reference regularization mechanism", "number of generated samples",
                          "physical training microbatch", "total compute and preparation requirements"],
            "controlled_equal_compute_ablation": False,
            "extra_label_access": "Reward and evaluation CNNs use labels of the allowed clean training split"
        },
        "runs": [{key: report[key] for key in ["method", "seed", "iterations", "optimizer_updates",
                                                "training_and_rollout_seconds", "evaluation_seconds",
                                                "seconds_including_profile_eval_checkpoints",
                                                "sft_effective_epochs", "final_evaluation"]}
                 for report in reports]
    }
    atomic_json(root / "summary.json", summary)
    atomic_json(root / "suite_status.json", {"complete": True, "status": "complete",
                                             "summary": str(root / "summary.json")})
    print("All configured training and evaluation stages finished:", root / "summary.json")
    print("This is not an equal-time comparison. Check actual updates, durations and preparation costs.")
    return summary


# %% [markdown]
# ## Редактируемая конфигурация
#
# Для первого запуска оставлены четыре ветки с целью clean-8.
# Чтобы включить остальные, добавьте `grpo_catkl`, `grpo_mmd`, `grpo_disc`, `am_mmd`.
# Для цели всех чистых цифр задайте `target_digit=None`, уберите `grpo_class` и
# смените `experiment`. Для сравнения seeds задайте `(0, 1, 2)`.
#
# Гиперпараметры ниже — стартовые инженерные настройки, не найденный оптимум.
# Число 100 iterations является бюджетом POC, не утверждением о сходимости.
# Если качество или ratio diagnostic не подходят, сохраните неудачный протокол
# и выберите новое имя эксперимента перед изменением настроек.

# %%
if __name__ == "__main__":
    cfg = Config(
        target_digit=8,
        experiment="clean8_v1",
        runs=("sft", "grpo_class", "grpo_gkl", "am_gkl"),
        seeds=(0,),
        sampler_steps=100,
        iterations=100,
        stats_refresh_every=5,
        reference_strength=0.1
    )
    print(json.dumps(asdict(cfg), indent=2, ensure_ascii=False))

# %%
if __name__ == "__main__":
    try:
        from google.colab import drive
        drive.mount("/content/drive")
    except ImportError:
        print("Outside Colab. Check source_root and output_root before continuing.")

# %%
if __name__ == "__main__":
    summary = run_suite(cfg)

# %% [markdown]
# ## Что именно реализовано и как читать результат
#
# 1. `grpo_class`: r(x)=log C(8|x). Проверяет управление классом.
# 2. `grpo_catkl`: reverse KL сглаженных soft-class frequencies к цели 8.
#    Используем q_bar=(1-epsilon)*one_hot(8)+epsilon/10 и аналогичное сглаживание p.
#    Поэтому коэффициент (1-epsilon) включён в первую вариацию.
# 3. `grpo_gkl` и `am_gkl`: Gaussian feature KL к чистым восьмёркам. В reward есть
#    log target density и отрицательный log current density. Один log target
#    без второго члена был бы другой целью и не защищал бы от концентрации.
# 4. `grpo_mmd` и `am_mmd`: MMD к тому же target subset, без Gaussian approximation.
# 5. `grpo_disc`: замороженный logit clean-8 против генераций исходной модели.
#    При оптимальном balanced discriminator это log q_clean8 - log p_base.
#    Он не является текущим log q_clean8 - log p_theta.
# 6. `sft`: обычный epsilon MSE на том же clean-8 subset, с той же инициализацией.
#
# GRPO даёт clipped surrogate. Нормировка по группе и lagged statistics дополнительно
# меняют обновления, поэтому называть его точной минимизацией image KL нельзя.
# Gaussian feature KL и MMD на фиксированных CNN-признаках не исключают reward hacking.
# MMD U-statistic на конечной выборке может быть немного отрицательной.
# Только рост доли восьмёрок не показывает улучшения распределительного качества.
#
# Online discriminator и path KL к separately trained clean diffusion teacher здесь
# не реализованы. Это отдельные постановки. В тетрадке есть выбранные доступные
# оценки KL, MMD, frozen discriminator и AM с distributional terminal reward.
#
# Для генерации после восстановления нужны и fine-tuned UNet, и исходный frozen UNet:
# загрузите оба, создайте DDPMSampler с timesteps из sampler_manifest и вызовите
# sampler.sample(tuned, base, count, microbatch). Обычный DDPMPipeline использует
# другой последний переход и не воспроизводит данный протокол.
#
# ## Основание и границы переноса
#
# Проверены цели и методы первоисточников. Ниже указаны проверенные venue и статус.
# Число цитирований недоступно через Semantic Scholar, это не означает ноль.
# Наши адаптации: unconditional epsilon-DDPM, fixed terminal decoder, clean-8 subset,
# небольшие MNIST CNN с признаками шума, Gaussian feature KL и конечная сетка AM.
# Эффективность этих адаптаций на вашем checkpoint ещё не проверена.
#
# - [Adjoint Matching: Fine-tuning Flow and Diffusion Generative Models with Memoryless
#   Stochastic Optimal Control](https://arxiv.org/abs/2409.08861), ICLR 2025, main conference.
#   [Venue](https://proceedings.iclr.cc/paper_files/paper/2025/hash/852f50969a9e523ec41d26f2f68bd456-Abstract-Conference.html).
#   Цитирования: недоступны, Semantic Scholar, проверено 2026-12-02.
#   Для реализации использованы lean adjoint и дискретизация из Appendix E.4.
# - [Flow-GRPO: Training Flow Matching Models via Online RL](https://arxiv.org/abs/2505.05470),
#   NeurIPS 2025, main conference.
#   [Venue](https://proceedings.neurips.cc/paper_files/paper/2025/hash/3a10c46572628d58cb44fb705f25cbbf-Abstract-Conference.html).
#   Цитирования: недоступны, Semantic Scholar, проверено 2026-12-02.
#   Стохастические переходы и group-relative surrogate адаптированы к DDPM.
# - [The Reward Was in Your Data All Along: Correcting Flow Matching with Discriminator-Guided RL](https://arxiv.org/abs/2606.19162),
#   arXiv preprint 2026, конференционная публикация не подтверждена.
#   Цитирования: недоступны, Semantic Scholar, проверено 2026-12-03.
#   Использована идея frozen discriminator logit между target и base.
# - [Distribution-Based Regularization for Reward Fine-Tuning Diffusion and Flow Models](https://arxiv.org/abs/2610.24897),
#   arXiv preprint 2026, конференционная публикация не подтверждена.
#   Цитирования: недоступны, Semantic Scholar, проверено 2026-12-03.
#   Использована первая вариация функционала распределения как per-sample reward.
