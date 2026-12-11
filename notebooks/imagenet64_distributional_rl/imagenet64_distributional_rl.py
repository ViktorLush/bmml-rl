# %% [markdown]
# # ImageNet64, один класс (wallaby): Adjoint Matching с распределительными наградами
#
# Перенос тетрадки `mnist_distributional_rl` на ImageNet64, 2026-12-11. Алгоритм AM, гиперпараметры,
# протокол запуска и оценки взяты из тетрадки MNIST без изменений. Отличаются модель, данные и готовые
# сети наград, все они из прежних прогонов проекта на ImageNet64:
#
# * генератор — U-ViT-M/4 (официальный чекпоинт), все условия — один класс, wallaby (id 104, `n01877812`),
# * данные — набор Wallaby репозитория (`scripts/wallaby`): 1 300 train и 50 val изображений класса
#   в формате канонического набора, файл `split_file` делит train на 1 000 train и 300 holdout,
# * класс — готовый классификатор `timm` EVA-02-Base 448, награда равна логарифму вероятности класса,
# * MMD — в единичных признаках замороженного DINOv2 ViT-B/14, ширина ядра — медианное расстояние
#   между реальными изображениями класса,
# * дискриминатор — готовая замороженная голова этапа 1 базового прогона AM на признаках DINOv2,
#   награда равна её логиту для класса.
#
# Оценка: независимый классификатор EVA-02-Large 448 даёт долю класса, признаки DINOv2 дают MMD, KL и
# расстояния до ближайших реальных изображений. Три руки: `am_mmd`, `am_disc`, `am_class`.
# Это подготовленный код, не результаты эксперимента. U-ViT предобучен на всём ImageNet train, поэтому
# holdout не зависит от обучения с наградой, но зависит от предобучения генератора.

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


import frozen_networks


@dataclass
class Config:
    # The class set of the repository (scripts/wallaby). Its train images are divided by `split_file`
    data_root: str = "inputs/wallaby_real_uint8/data/canonical_real"
    split_file: str = "inputs/wallaby_split_train1000_holdout300.json"
    # The generator: the repository of U-ViT holds `libs/uvit.py`
    uvit_repo: str = "inputs/U-ViT"
    checkpoint: str = "inputs/imagenet64_uvit_mid.pth"
    # The frozen networks of the rewards, the repository of dinov2 holds `dinov2/hub/backbones.py`
    dinov2_repo: str = "inputs/dinov2"
    dinov2_weights: str = "inputs/dinov2_vitb14_pretrain.pth"
    discriminator_head: str = "inputs/discriminator_dino_r1_step_1000.pt"
    # The canonical set of the project: its val images are the real reference for random classes
    canonical_root: str = "inputs/canonical_real"
    classifier: str = "eva02_base_patch14_448.mim_in22k_ft_in1k"
    evaluator_classifier: str = "eva02_large_patch14_448.mim_in22k_ft_in1k"
    output_root: str = "results"
    experiment: str = "wallaby_am_v1"
    target_class: int = 104
    runs: tuple = ("am_mmd", "am_disc", "am_class")
    seeds: tuple = (0,)
    # The rest is the configuration of the notebook on MNIST. An empty `mmd_bandwidths` takes the
    # median distance between two real train images of the class
    feature_microbatch: int = 32
    sampler_steps: int = 100
    clip_x0: bool = False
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
    mmd_bandwidths: tuple = ()
    eval_size: int = 512
    eval_every: int = 50
    eval_seed: int = 81023
    save_every: int = 50
    max_microbatch: int = 64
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
# Набор класса лежит в формате канонического набора проекта: `uint8_cache/<split>/shard_*.npy` с рядами
# uint8 CHW и `manifests/real_<split>_manifest.jsonl`. При загрузке хеш пикселей каждого изображения
# сверяется с манифестом. Файл разбивки называет каждое train-изображение набора ровно один раз:
# 1 000 попадают в train (реальная сторона наград), 300 в holdout (реальная сторона оценки).
# Все 1 350 реальных изображений класса (1 300 train и 50 val) остаются для эталона Fréchet-расстояний.
# Канонический набор проекта даёт реальные val-изображения случайных классов для второй пары расстояний.
# U-ViT заморожен как исходная модель, в каждой ветке обучается её копия.

# %%
WNID = "n01877812"


def read_split(root, split, target_class):
    """Images and source names of one split of the class set, in the order of its manifest."""
    root = Path(root)
    cache = root / "uint8_cache" / split
    metadata = json.loads((cache / "metadata.json").read_text())
    size = int(metadata["shard_size"])
    shards = sorted(cache.glob("shard_*.npy"))
    pixels = np.concatenate([np.load(path) for path in shards])
    rows = [json.loads(line) for line in (root / "manifests" / f"real_{split}_manifest.jsonl").open()]
    if pixels.dtype != np.uint8 or pixels.shape[1:] != (3, 64, 64):
        raise ValueError("The class set must hold uint8 CHW images of 64 by 64 pixels")
    if len(pixels) != int(metadata["count"]) or len(rows) != len(pixels) or len(shards) != -(-len(rows) // size):
        raise ValueError(f"The shards and the manifest of the {split} split disagree")
    if {row["class_id"] for row in rows} != {target_class} or {row["wnid"] for row in rows} != {WNID}:
        raise ValueError(f"The {split} split holds other classes than {target_class}")
    for image, row in zip(pixels, rows):
        if hashlib.sha256(image.tobytes()).hexdigest() != row["processed_sha256"]:
            raise ValueError(f"Pixels differ from the manifest: {row['source_filename']}")
    return pixels, [row["source_filename"] for row in rows]


def read_canonical_split(root, split):
    """Images and class ids of one split of the canonical set of the project, uint8, kept on the processor."""
    root = Path(root)
    cache = root / "uint8_cache" / split
    metadata = json.loads((cache / "metadata.json").read_text())
    shards = sorted(cache.glob("shard_*.npy"))
    pixels = np.concatenate([np.load(path) for path in shards])
    rows = [json.loads(line) for line in (root / "manifests" / f"real_{split}_manifest.jsonl").open()]
    if pixels.dtype != np.uint8 or len(pixels) != int(metadata["count"]) or len(rows) != len(pixels):
        raise ValueError(f"The shards and the manifest of the {split} split of the canonical set disagree")
    return torch.from_numpy(pixels), torch.tensor([row["class_id"] for row in rows], dtype=torch.long)


def to_images(pixels):
    """uint8 pixels to the [-1, 1] range of the sampler."""
    return pixels.float().div(127.5).sub(1)


def load_inputs(cfg, device):
    base = frozen_networks.load_uvit(cfg.uvit_repo, cfg.checkpoint, device)
    root = Path(cfg.data_root)
    pixels, names = read_split(root, "train", cfg.target_class)
    val_pixels, val_names = read_split(root, "val", cfg.target_class)
    split = json.loads(Path(cfg.split_file).read_text())
    train_names, holdout_names = list(split["train"]), list(split["holdout"])
    if sorted(train_names + holdout_names) != sorted(names):
        raise ValueError("The split file must name every train image of the class set exactly once")

    def tensors(selected):
        position = {name: index for index, name in enumerate(names)}
        chosen = [position[name] for name in selected]
        x = to_images(torch.from_numpy(pixels[chosen].copy()))
        y = torch.full((len(chosen),), cfg.target_class, dtype=torch.long)
        return x.to(device), y.to(device)

    train_x, train_y = tensors(train_names)
    holdout_x, holdout_y = tensors(holdout_names)
    provenance = {
        "source_model_sha256": model_hash(base), "source_checkpoint": Path(cfg.checkpoint).name,
        "source_checkpoint_sha256": file_hash(cfg.checkpoint),
        "data_root": str(root), "target_class": cfg.target_class, "wnid": WNID,
        "train_manifest_sha256": file_hash(root / "manifests" / "real_train_manifest.jsonl"),
        "val_manifest_sha256": file_hash(root / "manifests" / "real_val_manifest.jsonl"),
        "split_file_sha256": file_hash(cfg.split_file),
        "canonical_val_manifest_sha256": file_hash(Path(cfg.canonical_root) / "manifests" / "real_val_manifest.jsonl"),
        "class_set_train_count": len(names), "class_set_val_count": len(val_names),
        "train_names": train_names, "reward_holdout_names": holdout_names,
        "target_train_count": len(train_x), "target_holdout_count": len(holdout_x),
        "source_train_test_leakage": True
    }
    schedule = {"schedule": "vp", "beta_min": 0.1, "beta_max": 20.0, "num_train_timesteps": 1000,
                "prediction_type": "epsilon", "timestep_spacing": "trailing", "image_shape": [3, 64, 64]}
    return freeze(base), schedule, {
        "train_x": train_x, "train_y": train_y,
        "holdout_x": holdout_x, "holdout_y": holdout_y,
        "target_x": train_x, "target_y": train_y,
        "target_holdout_x": holdout_x, "target_holdout_y": holdout_y,
        # Every real image of the class, train and val, for the Frechet references of the evaluation
        "real_pixels": torch.from_numpy(np.concatenate([pixels, val_pixels]))
    }, provenance


# %% [markdown]
# ## Общий sampler и последняя детерминированная операция
#
# Сетка и переходы те же, что в прежних прогонах AM на ImageNet64: непрерывное VP-расписание U-ViT на
# целых шагах и сетка из `sampler_steps` точек (для 100 это 999, 989, ..., 9). Переход между соседними
# точками — шаг DDIM с eta=1, он совпадает с апостериорным переходом DDPM. Предсказание x0 не
# обрезается (`clip_x0=False`). Последний шаг вычисляет замороженный исходный U-ViT: это фиксированный
# decoder для всех веток, как в тетрадке MNIST, поэтому он не добавляет неизвестный policy-gradient
# член. Для AM градиент terminal reward проходит через этот decoder по входу.
#
# До сравнения обученных моделей сохраняется baseline этой же сетки.

# %%
def reward_values(reward, images, labels=None):
    """The reward of images, with the requested label of every image when the run is conditional."""
    return reward(images) if labels is None else reward(images, labels)


def epsilon_prediction(net, x, t, labels=None):
    """The noise the U-ViT predicts for the images at the timesteps `t`, with the class labels when they are given.

    The U-ViT takes one timestep per image, a single timestep is repeated over the images."""
    t = t.reshape(-1)
    if len(t) == 1:
        t = t.expand(len(x))
    if labels is None:
        return net(x, t, y=None).float()
    return net(x, t, y=labels).float()


def condition_labels(cfg, count, device):
    """The labels of the samples: the target class for every image."""
    return torch.full((count,), cfg.target_class, dtype=torch.long, device=device)


class DDPMSampler:
    def __init__(self, config, steps, device, clip_x0=True):
        if config["schedule"] != "vp":
            raise ValueError("This notebook samples on the continuous VP schedule of the U-ViT")
        count = config["num_train_timesteps"]
        # The schedule on the integer timesteps the U-ViT takes, and its trailing grid with offset 1,
        # the grid of the Adjoint Matching runs of the project
        clock = torch.arange(count, dtype=torch.float64) / (count - 1)
        self.abar = torch.exp(-config["beta_min"] * clock
                              - 0.5 * (config["beta_max"] - config["beta_min"]) * clock.square()).float().to(device)
        if count % steps:
            raise ValueError("sampler_steps must be a divisor of the number of timesteps")
        # The expression of the scheduler of the project, so that the grid is the same for every count of steps
        self.times = torch.from_numpy(np.round(np.arange(count, 0, -count / steps)).astype(np.int64) - 1).to(device)
        if len(self.times) != steps:
            raise RuntimeError("The trailing grid came out with another number of timesteps")

        if not (self.times[:-1] > self.times[1:]).all():
            raise ValueError("Sampling timesteps must be strictly decreasing")
        self.clip_x0 = clip_x0
        self.device = device
        self.steps = steps
        self.shape = tuple(config["image_shape"])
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
        initial = torch.randn(count, *self.shape, device=self.device)
        innovations = torch.randn(count, self.num_actions, *self.shape, device=self.device)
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
# ## Замороженные сети наград и независимый evaluator
#
# Готовые сети прежних прогонов проекта, ни одна не обучается здесь. Признаки — CLS-токен замороженного
# DINOv2 ViT-B/14 (изображение растягивается бикубически до 224), приведённый к единичной норме: в нём
# считаются MMD и Gaussian feature KL. Класс — готовый классификатор `timm` EVA-02-Base 448, его
# логарифм вероятности класса награждает за класс. Оценивает другой готовый классификатор, EVA-02-Large
# 448: доля класса считается по нему. Признаки оценки те же, что у награды MMD, второй сети DINOv2 в
# проекте нет, поэтому для руки `am_mmd` оценка MMD не независима. Все вызовы идут микробатчами и хранят
# граф, так что градиент награды доходит до изображения.

# %%
class Backbone(nn.Module):
    """The frozen networks of the earlier ImageNet64 runs behind the interface of the notebook.

    `forward(images)` are the unit CLS features of DINOv2 ViT-B/14, the space of the MMD and Gaussian rewards
    and of the evaluation. `logits(images)` are the logits over the ImageNet classes of a ready classifier of
    `timm`. Every call runs in microbatches and keeps the graph, so the gradient of a reward reaches the images."""

    def __init__(self, dinov2_repo, dinov2_weights, classifier, microbatch, arch="vit_base", size=224):
        super().__init__()
        self.encoder = freeze(frozen_networks.DinoV2RewardEncoder(dinov2_repo, dinov2_weights, arch, size))
        self.net = freeze(frozen_networks.ClassClassifier(classifier))
        self.microbatch = microbatch
        self.feature_dim = self.encoder.feature_dim

    def forward(self, images):
        parts = [frozen_networks.unit(self.encoder(images[part])) for part in chunks(len(images), self.microbatch)]
        return torch.cat(parts)

    def logits(self, images):
        return torch.cat([self.net(images[part]) for part in chunks(len(images), self.microbatch)])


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


def frozen_report(backbone, target_class, data):
    """What a ready classifier is and how often it names the target class on real images."""
    with torch.no_grad():
        def rate(images):
            return float((backbone.logits(images).argmax(1) == target_class).float().mean())
        return {"classifier": backbone.net.name, "input_size": backbone.net.size,
                "parameters": sum(parameter.numel() for parameter in backbone.net.parameters()),
                "trained_here": False,
                "target_class_rate_on_real_train": rate(data["target_x"]),
                "target_class_rate_on_real_holdout": rate(data["target_holdout_x"])}


# %% [markdown]
# ## Rewards
#
# Gaussian feature KL: F(p)=KL(N(mu_p,Sigma_p) || N(mu_q,Sigma_q)). Его отрицательная первая вариация
# по исходному распределению даёт log N_q(z) - log N_p(z), до константы. Признаки — единичный CLS-токен
# DINOv2, это сравнение первых двух моментов, не истинная image KL.
#
# MMD: r(x)=2 E_q k(phi(x),phi(y)) - 2 E_p k(phi(x),phi(y)). Ядро гауссово на расстоянии между
# единичными признаками, ширина — медианное расстояние между реальными изображениями класса (пустой
# кортеж `mmd_bandwidths` в конфигурации означает эту медиану). Statistics buffer генерируется отдельно
# от rollout. Он обновляется каждые `stats_refresh_every` итераций, поэтому при значении больше 1 reward
# использует lagged approximation. Все статистики фиксируются внутри обновления.
#
# Categorical KL использует soft class frequencies. Reward равен сумме
# C(c|x)(log q_c - log p_c). Сглаживание цели и p явно задаётся конфигурацией.
# Classifier reward — log C(target|x). Он не гарантирует реализм или разнообразие.
# Frozen discriminator — готовый логит головы этапа 1 за целевой класс. Голова обучалась отличать
# реальные train-изображения от генераций исходного checkpoint, здесь она заморожена.
#
# AM не использует групповые ranks или std: ему нужен градиент reward по изображению.
# Фиксированный scalar reward_scale калибруется на базе и одинаков для GRPO и AM.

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
    """Gaussian kernels on the squared distance between features, one kernel per width."""
    distance = torch.cdist(x.float(), y.float()).square()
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
        self.target_gaussian = fit_gaussian(self.target_z, cfg.covariance_ridge)
        # The target of the categorical KL is the target class alone, smoothed
        self.target_probabilities = torch.zeros(1000, device=self.target_z.device)
        self.target_probabilities[cfg.target_class] = 1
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
        # The class probabilities of the buffer are needed by the categorical KL alone
        self.current_probabilities = None
        if self.kind == "catkl":
            probabilities = torch.cat([self.features.logits(images[part]).softmax(1)
                                       for part in chunks(len(images), 256)]).mean(0)
            self.current_probabilities = self.smooth(probabilities)

    def raw(self, images, labels=None):
        if self.kind == "class":
            if labels is None or len(labels) != len(images):
                raise ValueError("The classifier reward needs the requested label of every image")
            return self.features.logits(images).log_softmax(1).gather(1, labels.view(-1, 1)).flatten()
        if self.kind == "catkl":
            probability = self.features.logits(images).softmax(1)
            direction = self.target_probabilities.log() - self.current_probabilities.log()
            return (1 - self.cfg.category_smoothing) * (probability * direction).sum(1)
        z = self.features(images)
        if self.kind == "gkl":
            return gaussian_log_density(z, self.target_gaussian) - gaussian_log_density(z, self.current_gaussian)
        if self.kind == "mmd":
            return 2 * (kernel_matrix(z, self.target_z, self.cfg.mmd_bandwidths).mean(1)
                        - kernel_matrix(z, self.current_z, self.cfg.mmd_bandwidths).mean(1))
        if self.kind == "disc":
            if labels is None or len(labels) != len(images):
                raise ValueError("The discriminator reward needs the requested label of every image")
            return self.discriminator(images, labels).flatten()
        raise ValueError(self.kind)

    def __call__(self, images, labels=None):
        return self.raw(images, labels) / self.scale

    def state_dict(self):
        return {"current_z": self.current_z, "current_gaussian": self.current_gaussian,
                "current_probabilities": self.current_probabilities, "scale": self.scale}

    def load_state_dict(self, state):
        for key, value in state.items():
            setattr(self, key, value)


class FrozenDiscriminator(nn.Module):
    """The saved head of stage 1 on the DINOv2 features: `forward(images, labels)` is its logit.

    The call runs in microbatches and keeps the graph, so the logit can be the terminal reward of AM."""

    def __init__(self, encoder, head, microbatch):
        super().__init__()
        self.encoder, self.head = freeze(encoder), freeze(head)
        self.microbatch = microbatch
        self.eval()

    def forward(self, images, labels):
        parts = [frozen_networks.reward_values(self.head, self.encoder, images[part], labels[part])
                 for part in chunks(len(images), self.microbatch)]
        return torch.cat(parts)


def load_discriminator(cfg, features, device):
    """The frozen head of stage 1 of the AM baseline of the project, with the report of where it comes from."""
    head = frozen_networks.load_head(cfg.discriminator_head, device)
    report = {"source": Path(cfg.discriminator_head).name, "sha256": file_hash(cfg.discriminator_head),
              "parameters": sum(parameter.numel() for parameter in head.parameters()),
              "classes": head.class_embedding.num_embeddings, "frozen": True, "trained_here": False,
              "recipe": "stage 1 of the AM baseline on ImageNet64: real train images of every class against "
                        "the fakes of the base model, logistic loss, Adam 1e-4, batch 512, 1000 steps, R1 weight 0",
              "complete": True}
    return FrozenDiscriminator(features.encoder, head, cfg.feature_microbatch).to(device), report


# %% [markdown]
# ## GRPO и lean Adjoint Matching
#
# GRPO: log-probabilities суммируются по всем координатам изображения. Loss и analytic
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
# Метрики считаются другим готовым классификатором и признаками DINOv2 на одинаковых случайных
# входах sampler. Проверяем
# долю целевого класса, Gaussian feature KL, MMD, внутриклассовое разнообразие
# и расстояние до ближайших clean train объектов. Низкое расстояние само по себе
# не доказывает запоминание, поэтому рядом сохраняется расстояние до holdout.
# Даже независимый классификатор может ошибаться на adversarial изображениях.
# Смотрите также фиксированную сетку примеров. Метрики не заменяют друг друга.
#
# `complete=true` появляется только после всех итераций и итоговой оценки.
# После остановки возобновляется последний атомарно сохранённый checkpoint.
# Работа после него повторяется. Неполные результаты имеют отдельный статус.
# Равные iterations не означают равные optimizer updates или равное время.
# SFT и AM делают один update, GRPO делает `ppo_epochs` updates на итерацию.

ALLOWED_RUNS = {
    "sft", "grpo_class", "grpo_catkl", "grpo_gkl", "grpo_mmd", "grpo_disc",
    "am_gkl", "am_mmd", "am_disc", "am_class"
}


def validate_config(cfg):
    if not cfg.runs or set(cfg.runs) - ALLOWED_RUNS:
        raise ValueError(f"Choose runs from {sorted(ALLOWED_RUNS)}")
    if len(set(cfg.runs)) != len(cfg.runs) or len(set(cfg.seeds)) != len(cfg.seeds):
        raise ValueError("Duplicate methods or seeds")
    if cfg.target_class not in range(1000):
        raise ValueError("target_class must be an integer from 0 to 999")
    if cfg.rollout_size % cfg.group_size or cfg.group_size < 2:
        raise ValueError("rollout_size must be divisible by group_size >= 2")
    positive = [cfg.iterations, cfg.training_times, cfg.ppo_epochs, cfg.learning_rate,
                cfg.reference_strength, cfg.stats_refresh_every, cfg.eval_every,
                cfg.save_every, cfg.feature_microbatch]
    if min(positive) <= 0 or cfg.stats_size < 2 or cfg.eval_size < 2:
        raise ValueError("Positive training budgets and at least two evaluation samples required")
    if not 2 <= cfg.sampler_steps <= 1000:
        raise ValueError("sampler_steps must be between 2 and 1000")
    if not 0 < cfg.category_smoothing < 1:
        raise ValueError("category_smoothing must be in (0,1)")
    if cfg.covariance_ridge <= 0 or (cfg.mmd_bandwidths and min(cfg.mmd_bandwidths) <= 0):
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
    images = images[:64].detach().cpu().clamp(-1, 1)
    columns = 8
    rows = math.ceil(len(images) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(columns, rows), squeeze=False)
    for index, ax in enumerate(axes.flat):
        ax.axis("off")
        if index < len(images):
            ax.imshow((images[index].permute(1, 2, 0) + 1) / 2, vmin=0, vmax=1)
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


def random_classes(count, seed=7401):
    """A fixed random subset of the ImageNet classes, for the evaluation of the policy on classes other than the target."""
    return torch.randperm(1000, generator=torch.Generator().manual_seed(seed))[:count]


def one_per_class(labels, wanted, seed, taken=()):
    """Rows of one image per wanted class, the same for every run with this seed, none of them in `taken`."""
    generator = torch.Generator().manual_seed(seed)
    used, rows = set(taken), []
    for label in wanted.tolist():
        free = [row for row in labels.eq(label).nonzero().flatten().tolist() if row not in used]
        if not free:
            raise ValueError(f"Class {label} has no image of that split left")
        rows.append(free[int(torch.randint(len(free), (1,), generator=generator))])
        used.add(rows[-1])
    return rows


@torch.no_grad()
def pairwise_distance(z):
    """Mean distance between two different images of a sample in a feature space, the diversity of the sample."""
    distances = torch.cdist(z, z)
    return float((distances.sum() - distances.diagonal().sum()) / (len(z) * (len(z) - 1)))


class References:
    """The real samples of the distances of the evaluation and their floors, prepared once.

    `wallaby` and `wallaby_second` are disjoint samples of real images of the target class, drawn from every image
    of the class set (train and val): the Frechet distances of the generated images of the class go to the first,
    the distance between the two samples is the floor, what two genuine samples give. `classes` is a fixed random
    subset of the ImageNet classes, `others` and `others_second` are one held out image of the canonical val split
    per class, they serve the generated images of those classes in the same way."""

    def __init__(self, cfg, data, evaluator, inception, device):
        count = cfg.eval_size
        order = torch.randperm(len(data["real_pixels"]), generator=torch.Generator().manual_seed(20261211))
        if len(order) < 2 * count:
            raise ValueError("The class set holds too few real images for the reference and its floor")
        self.wallaby = to_images(data["real_pixels"][order[:count]]).to(device)
        self.wallaby_second = to_images(data["real_pixels"][order[count:2 * count]]).to(device)
        self.classes = random_classes(count).to(device)
        val_pixels, val_labels = read_canonical_split(cfg.canonical_root, "val")
        first = one_per_class(val_labels, self.classes, 0)
        second = one_per_class(val_labels, self.classes, 1, taken=first)
        self.others = to_images(val_pixels[first]).to(device)
        self.others_second = to_images(val_pixels[second]).to(device)
        microbatch = cfg.feature_microbatch
        with torch.no_grad():
            features = encode_batch(evaluator.encoder, self.wallaby, microbatch)
            second_features = encode_batch(evaluator.encoder, self.wallaby_second, microbatch)
            other_features = encode_batch(evaluator.encoder, self.others, microbatch)
            other_second_features = encode_batch(evaluator.encoder, self.others_second, microbatch)
            scored = encode_batch(inception, self.wallaby, microbatch)
            second_scored = encode_batch(inception, self.wallaby_second, microbatch)
            other_scored = encode_batch(inception, self.others, microbatch)
            other_second_scored = encode_batch(inception, self.others_second, microbatch)
            # What two genuine samples of the class give for the diversity
            self.diversity_real = [pairwise_distance(evaluator(self.wallaby)), pairwise_distance(evaluator(self.wallaby_second))]
        self.floors = {
            "wallaby_fd_floor": frozen_networks.frechet(second_features, features),
            "wallaby_fid_floor": frozen_networks.frechet(second_scored, scored),
            "random_classes_fd_floor": frozen_networks.frechet(other_second_features, other_features),
            "random_classes_fid_floor": frozen_networks.frechet(other_second_scored, other_scored),
        }
        # The second samples served the floors, the first ones stay for the distances of the generated images
        self.wallaby_features, self.wallaby_inception = features, scored
        self.others_features, self.others_inception = other_features, other_scored
        del self.wallaby_second, self.others_second


@torch.no_grad()
def evaluate(net, base, sampler, evaluator, inception, data, cfg, references, microbatch, folder, iteration, updates):
    started = time.perf_counter()
    with isolated_rng(cfg.eval_seed):
        requested = condition_labels(cfg, cfg.eval_size, sampler.device)
        images = sampler.sample(net, base, cfg.eval_size, microbatch, labels=requested)
    with isolated_rng(cfg.eval_seed + 1):
        # The policy on random classes, with fixed classes and fixed initial noise
        others = sampler.sample(net, base, len(references.classes), microbatch, labels=references.classes)
    z = encode_batch(evaluator, images, microbatch)
    target = encode_batch(evaluator, data["target_holdout_x"], microbatch)
    train = encode_batch(evaluator, data["target_x"], microbatch)
    mmd_target = mmd_evaluation_reference(target)
    probabilities = torch.cat([evaluator.logits(images[part]).softmax(1)
                               for part in chunks(len(images), microbatch)])
    other_probabilities = torch.cat([evaluator.logits(others[part]).softmax(1)
                                     for part in chunks(len(others), microbatch)])
    labels = probabilities.argmax(1)
    mean_probabilities = probabilities.mean(0)
    # Every image was asked for the target class, the share is its rate under the evaluator
    selected = labels == cfg.target_class
    within_class_variance = None
    if selected.sum() >= 2:
        within_class_variance = float(z[selected].var(0, unbiased=False).sum())
    # Generated images go to the uint8 grid of the real data before the encoders of the distances
    scored = frozen_networks.quantize_like_training(images)
    other_scored = frozen_networks.quantize_like_training(others)
    encoder_microbatch = cfg.feature_microbatch
    report = {
        "iteration": iteration, "optimizer_updates": updates, "sample_count": len(images),
        "eval_seed": cfg.eval_seed, "sampler_steps": cfg.sampler_steps,
        "gaussian_feature_kl": float(gaussian_kl(fit_gaussian(z, cfg.covariance_ridge),
                                                fit_gaussian(target, cfg.covariance_ridge))),
        "mmd2_unbiased": float(mmd_squared(z, mmd_target, cfg.mmd_bandwidths)),
        "mmd_generated_count": len(z), "mmd_reference_count": len(mmd_target), "mmd_reference_seed": 20261204,
        "target_class_rate": float(selected.float().mean()),
        "conditioning_accuracy": float((labels == requested).float().mean()),
        "mean_target_probability": float(mean_probabilities[cfg.target_class]),
        "mean_classifier_confidence": float(probabilities.amax(1).mean()),
        "feature_variance_trace": float(z.var(0, unbiased=False).sum()),
        "target_class_feature_variance_trace": within_class_variance,
        "nearest_train_feature_distance": float(nearest_distance(z, train)),
        "nearest_holdout_feature_distance": float(nearest_distance(z, target)),
        # The diversity of the generated images of the class in the unit features of DINOv2
        "diversity": pairwise_distance(z),
        # Frechet distances on samples of one size: 512 generated against 512 real images
        "wallaby_fd": frozen_networks.frechet(encode_batch(evaluator.encoder, scored, encoder_microbatch),
                                              references.wallaby_features),
        "wallaby_fid": frozen_networks.frechet(encode_batch(inception, scored, encoder_microbatch),
                                               references.wallaby_inception),
        "random_classes_fd": frozen_networks.frechet(encode_batch(evaluator.encoder, other_scored, encoder_microbatch),
                                                     references.others_features),
        "random_classes_fid": frozen_networks.frechet(encode_batch(inception, other_scored, encoder_microbatch),
                                                      references.others_inception),
        "random_classes_class_rate": float((other_probabilities.argmax(1) == references.classes).float().mean()),
        "random_classes_count": len(references.classes),
        # The same distances between two genuine samples, and the diversity of two genuine samples
        **references.floors,
        "diversity_real": references.diversity_real,
        "reward_holdout_is_independent_of_pretraining": False
    }
    synchronize(sampler.device)
    report["seconds"] = time.perf_counter() - started
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"eval_{iteration:05d}"
    save_image_grid(images, folder / f"{stem}.png")
    atomic_torch(folder / f"{stem}_samples.pt", images.cpu())
    atomic_torch(folder / f"{stem}_random_classes.pt", others.cpu())
    # Include metrics, image export and serialization in the evaluation cost.
    report["seconds"] = time.perf_counter() - started
    atomic_json(folder / f"{stem}.json", report)
    print({key: report[key] for key in ["iteration", "optimizer_updates", "target_class_rate", "diversity",
                                      "wallaby_fd", "wallaby_fid", "random_classes_fd", "random_classes_fid"]})
    return report


@torch.no_grad()
def validate_discriminator(discriminator, holdout_x, fresh_fake, target_class):
    """The frozen discriminator on real holdout images and on fresh fakes of the base model, all of the class."""
    real_labels = torch.full((len(holdout_x),), target_class, dtype=torch.long, device=holdout_x.device)
    fake_labels = torch.full((len(fresh_fake),), target_class, dtype=torch.long, device=fresh_fake.device)
    real_logits = discriminator(holdout_x, real_labels).flatten()
    fake_logits = discriminator(fresh_fake, fake_labels).flatten()
    return {
        "holdout_real_count": len(real_logits), "fresh_fake_count": len(fake_logits),
        "balanced_accuracy": float(0.5 * ((real_logits > 0).float().mean()
                                           + (fake_logits < 0).float().mean())),
        "balanced_bce": float(0.5 * (F.softplus(-real_logits).mean() + F.softplus(fake_logits).mean())),
        "mean_logit_real": float(real_logits.mean()), "mean_logit_fake": float(fake_logits.mean())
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


# %% [markdown]
# ## Расстояния до реальных изображений, diversity и реворд
#
# Каждые `eval_every` итераций (и на исходной модели) генерируются две фиксированные выборки по `eval_size`
# картинок: класс wallaby и случайные классы, по одному изображению на класс, классы и начальный шум фиксированы.
#
# * `wallaby_fd` и `wallaby_fid`: Fréchet-расстояния сгенерированных wallaby до реальных wallaby, в CLS-признаках
#   DINOv2 ViT-B/14 (FD) и в pool-3 признаках Inception-v3 (FID). Реальный эталон — фиксированная выборка из всех
#   реальных изображений класса.
# * `random_classes_fd` и `random_classes_fid`: то же для сгенерированных изображений случайных классов до одного
#   реального val-изображения каждого класса из канонического набора.
# * `_floor`: те же расстояния между двумя непересекающимися реальными выборками того же размера, то есть то,
#   что дают две настоящие выборки.
# * `diversity`: среднее попарное расстояние между сгенерированными wallaby в единичных признаках DINOv2,
#   `diversity_real` — то же для двух реальных выборок.
# * `reward_mean` и `reward_std` пишутся каждую итерацию: награда картинок rollout в единицах обновления,
#   `reward_mean_raw` и `reward_std_raw` — в собственных единицах награды (логарифм вероятности класса, логит
#   дискриминатора или первая вариация MMD).
#
# Сгенерированные изображения перед кодировщиками округляются на uint8-сетку реальных данных, как в прежних
# прогонах. Все сгенерированные изображения каждой оценки сохраняются.


def run_method(method, seed, base, sampler, features, evaluator, discriminator, inception, references,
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
                # The reward of the rollout in its own units, next to the scaled one the update uses
                row.update({"reward_mean_raw": row["reward_mean"] * reward.scale,
                            "reward_std_raw": row["reward_std"] * reward.scale})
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
                evaluations.append(evaluate(net, base, sampler, evaluator, inception, data, cfg, references,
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
            evaluations.append(evaluate(net, base, sampler, evaluator, inception, data, cfg, references,
                                        sampling_microbatch, folder, completed, updates))
        atomic_torch(folder / "uvit.pt", net.state_dict())
        atomic_json(folder / "sampler_manifest.json", {
            "sampler": "DDPMSampler of this notebook on the continuous VP schedule of the U-ViT", "timesteps": sampler.times.tolist(),
            "clip_x0": sampler.clip_x0, "terminal_decoder": "frozen_source_UNet_t0",
            "source_checkpoint": cfg.checkpoint, "target_class": cfg.target_class,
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
# Сначала загружаются готовые сети, затем профиль sampler, baseline и
# подготовка reward buffers. Затем каждая ветка и seed запускаются независимо.
# Физический microbatch измеряется на полном шаге с backward и optimizer update.
# Для AM профиль включает полный проход lean adjoint по всем временам.
# Пробные обновления откатываются и учитываются только в затратах profiling.
#
# Начальный диапазон времени в Config — грубый пользовательский резерв,
# не измерение. После подготовки и первых итераций печатается
# уточнённый ETA в московском времени. Окончательный бюджет включает оценку.
# Не меняйте протокол внутри существующего experiment directory.
# Можно добавлять новые methods и seeds, остальные изменения требуют новой папки.

def plot_results(root, reports):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    keys = ["wallaby_fd", "wallaby_fid", "target_class_rate"]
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


def package_version(name):
    import importlib.metadata
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def run_suite(cfg):
    validate_config(cfg)
    if not torch.cuda.is_available():
        raise RuntimeError("Enable a GPU before running the experiment")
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
    features = Backbone(cfg.dinov2_repo, cfg.dinov2_weights, cfg.classifier, cfg.feature_microbatch).to(device)
    evaluator = Backbone(cfg.dinov2_repo, cfg.dinov2_weights, cfg.evaluator_classifier,
                         cfg.feature_microbatch).to(device)
    inception = freeze(frozen_networks.InceptionFeatures()).to(device)
    references = References(cfg, data, evaluator, inception, device)
    print(json.dumps({"floors": references.floors, "diversity_real": references.diversity_real}))
    with torch.no_grad():
        # The width of the kernel of MMD: the median distance between two real train images of the class
        if not cfg.mmd_bandwidths:
            cfg.mmd_bandwidths = (frozen_networks.median_bandwidth({cfg.target_class: features(data["target_x"])}),)
        networks = {
            "features": {"encoder": "CLS token of DINOv2 ViT-B/14, bicubic 224, unit vectors",
                         "dimension": features.feature_dim, "mmd_bandwidths": list(cfg.mmd_bandwidths)},
            "reward_classifier": frozen_report(features, cfg.target_class, data),
            "independent_evaluator": frozen_report(evaluator, cfg.target_class, data),
        }
    print(json.dumps(networks, ensure_ascii=False))
    environment = {
        "torch": torch.__version__, "numpy": np.__version__, "timm": package_version("timm"),
        "gpu": torch.cuda.get_device_name(device),
        "precision": "float32 policy, bfloat16 autocast inside the frozen encoders",
        "implementation": "imagenet64_distributional_rl_v1_2026_12_11"
    }
    check_manifest(root / "manifest.json", {"config": objective_config(cfg), "provenance": provenance,
                                           "scheduler": scheduler_config, "environment": environment,
                                           "frozen_networks": networks, "floors": references.floors,
                                           "diversity_real": references.diversity_real})
    atomic_json(root / "suite_status.json", {"complete": False, "status": "preparing",
                                             "selected_methods": cfg.runs, "seeds": cfg.seeds})
    aux = root / "auxiliary"
    aux.mkdir(exist_ok=True)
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
        baseline = evaluate(base, base, sampler, evaluator, inception, data, cfg, references,
                            sampling_microbatch, root / "base", 0, 0)
    discriminator, discriminator_report = None, None
    if {"grpo_disc", "am_disc"} & set(cfg.runs):
        discriminator, discriminator_report = load_discriminator(cfg, features, device)
        fresh_fake = sample_cached(aux / "discriminator_holdout_fake.pt", sampler, base,
                                   cfg.stats_size, sampling_microbatch, 71004, cfg)
        discriminator_report["validation"] = validate_discriminator(
            discriminator, data["target_holdout_x"], fresh_fake, cfg.target_class)
        atomic_json(aux / "discriminator_report.json", discriminator_report)
        del fresh_fake
    preparation = {
        "current_invocation_seconds": time.perf_counter() - started,
        "frozen_networks": networks, "floors": references.floors, "discriminator": discriminator_report,
        "sampling_profile": sampling_profile,
        "source_pretraining": {"checkpoint": Path(cfg.checkpoint).name,
                               "sha256": provenance["source_checkpoint_sha256"],
                               "source": "the official U-ViT-M/4 checkpoint of ImageNet64, not retrained here"},
        "note": "Cached auxiliary reports retain their original duration. Current invocation time includes cache reads."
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
            report = run_method(method, seed, base, sampler, features, evaluator, discriminator, inception,
                                references, data, cfg, root, base_statistics, calibration, sampling_microbatch)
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
        "floors": references.floors,
        "preparation_report": str(aux / f"preparation_{stamp}.json"),
        "current_invocation_seconds": time.perf_counter() - started,
        "comparability": {
            "shared": ["source checkpoint", "target real data and its split", "sampler and frozen terminal decoder",
                       "evaluation encoders and random inputs", "float32 policy", "constant learning rate"],
            "different": ["objective and optimizer update count", "reward and advantage normalization",
                          "reference regularization mechanism", "number of generated samples",
                          "physical training microbatch", "total compute and preparation requirements"],
            "controlled_equal_compute_ablation": False,
            "extra_label_access": "The class reward and the evaluator are ready ImageNet classifiers, "
                                  "the discriminator head was trained with the real train images of every class"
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
# Три руки AM на wallaby: MMD, дискриминатор и класс. Гиперпараметры — настройки тетрадки на MNIST,
# не найденный оптимум. `iterations` — бюджет прогона, остановка раньше оставляет неполный протокол со
# своим статусом. Не меняйте протокол внутри существующего experiment directory: новые methods и seeds
# добавлять можно, остальные изменения требуют новой папки.

# %%
if __name__ == "__main__":
    cfg = Config(
        experiment="wallaby_am_v1",
        runs=("am_mmd", "am_disc", "am_class"),
        seeds=(0,),
        sampler_steps=100,
        iterations=500,
        stats_refresh_every=5,
        reference_strength=0.1
    )
    print(json.dumps(asdict(cfg), indent=2, ensure_ascii=False))

# %%
if __name__ == "__main__":
    summary = run_suite(cfg)


# %% [markdown]
# ## Что именно реализовано и как читать результат
#
# 1. `am_class`: r(x)=log C(wallaby|x), классификатор EVA-02-Base. Проверяет управление классом.
# 2. `am_mmd`: MMD к реальным train-изображениям класса в единичных признаках DINOv2, распределительный
#    терминальный reward, без Gaussian approximation.
# 3. `am_disc`: замороженный логит D(x, wallaby) готовой головы этапа 1. При оптимальном balanced
#    discriminator это log q_real - log p_base. Он не является текущим log q_real - log p_theta.
# 4. `am_gkl`, `grpo_*` и `sft` перенесены из тетрадки MNIST и доступны в `runs`, здесь не запускаются.
#
# MMD и Gaussian feature KL на фиксированных признаках не исключают reward hacking. MMD U-statistic на
# конечной выборке может быть немного отрицательной. Только рост доли класса не показывает улучшения
# распределительного качества. Оценка MMD и расстояний идёт в тех же признаках DINOv2, что и награда
# руки `am_mmd`.
#
# Для генерации после восстановления нужны и fine-tuned U-ViT, и исходный замороженный U-ViT:
# загрузите оба, создайте `DDPMSampler` с теми же `sampler_steps` и вызовите
# `sampler.sample(tuned, base, count, microbatch, labels=...)`.
#
# ## Основание и границы переноса
#
# Проверены цели и методы первоисточников. Ниже указаны проверенные venue и статус.
# Число цитирований недоступно через Semantic Scholar, это не означает ноль.
# Наши адаптации: U-ViT-M/4 на одном классе, fixed terminal decoder, готовые сети наград
# прежних прогонов проекта, Gaussian feature KL и конечная сетка AM.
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
