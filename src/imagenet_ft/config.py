"""Map an explicit ImageNet recipe to its training parameters."""

from dataclasses import asdict, dataclass


@dataclass
class Config:
    # The class set of the repository (scripts/wallaby). Its train images are divided by `split_file`
    data_root: str
    split_file: str
    architecture: dict
    schedule: dict
    checkpoint: str
    # The frozen networks of the rewards, the repository of dinov2 holds `dinov2/hub/backbones.py`
    dinov2_repo: str
    dinov2_weights: str
    discriminator_head: str
    classifier: str
    evaluator_classifier: str
    output_root: str
    experiment: str
    target_class: int
    runs: tuple
    seeds: tuple
    # The rest is the configuration of the notebook on MNIST. An empty `mmd_bandwidths` takes the
    # median distance between two real train images of the class
    feature_microbatch: int
    sampler_steps: int
    clip_x0: bool
    iterations: int
    rollout_size: int
    group_size: int | None
    training_times: int | None
    ppo_epochs: int | None
    learning_rate: float
    clip_ratio: float | None
    advantage_normalization: str | None
    reference_strength: float | None
    max_grad_norm: float
    stats_size: int
    stats_refresh_every: int
    covariance_ridge: float
    category_smoothing: float
    mmd_bandwidths: tuple
    eval_size: int
    eval_every: int
    eval_seed: int
    save_every: int
    max_microbatch: int
    memory_fraction: float
    encoder_architecture: str
    encoder_size: int
    task_weight: float
    distribution_weight: float
    distribution: str
    weight_decay: float
    calibration_floor: float
    calibration_size: int
    calibration_seed: int
    statistics_seed: int
    sampling_profile_seed: int
    training_profile_seed: int
    discriminator_validation_seed: int
    mmd_reference_seed: int
    bandwidth_reference_limit: int
    nearest_distance_microbatch: int
    mmd_reference_limit: int


ALLOWED_RUNS = {
    "sft",
    "grpo_class",
    "grpo_catkl",
    "grpo_gkl",
    "grpo_mmd",
    "grpo_disc",
    "am_gkl",
    "am_mmd",
    "am_disc",
    "am_class",
    "am_class_mmd",
    "am_class_gkl",
    "am_class_disc",
    "grpo_class_mmd",
    "grpo_class_gkl",
    "grpo_class_disc",
}


def validate_config(cfg):
    if not cfg.runs or set(cfg.runs) - ALLOWED_RUNS:
        raise ValueError(f"Choose runs from {sorted(ALLOWED_RUNS)}")
    if len(set(cfg.runs)) != len(cfg.runs) or len(set(cfg.seeds)) != len(cfg.seeds):
        raise ValueError("Duplicate methods or seeds")
    if cfg.target_class not in range(1000):
        raise ValueError("target_class must be an integer from 0 to 999")
    if cfg.group_size is not None and (cfg.group_size < 2 or cfg.rollout_size % cfg.group_size):
        raise ValueError("rollout_size must be divisible by group_size >= 2")
    positive = [
        cfg.iterations,
        cfg.training_times,
        cfg.ppo_epochs,
        cfg.learning_rate,
        cfg.reference_strength,
        cfg.stats_refresh_every,
        cfg.eval_every,
        cfg.save_every,
        cfg.feature_microbatch,
        cfg.nearest_distance_microbatch,
        cfg.rollout_size,
        cfg.calibration_floor,
        cfg.max_grad_norm,
    ]
    if (
        min(n for n in positive if n is not None) <= 0
        or min(
            cfg.stats_size,
            cfg.eval_size,
            cfg.calibration_size,
            cfg.mmd_reference_limit,
            cfg.bandwidth_reference_limit,
        )
        < 2
    ):
        raise ValueError("Positive training budgets and at least two evaluation samples required")
    if not 2 <= cfg.sampler_steps <= 1000 or cfg.schedule["num_train_timesteps"] % cfg.sampler_steps:
        raise ValueError("sampler_steps must divide the training time grid and lie between 2 and 1000")
    if not 0 < cfg.category_smoothing < 1:
        raise ValueError("category_smoothing must be in (0,1)")
    if cfg.covariance_ridge <= 0 or (cfg.mmd_bandwidths and min(cfg.mmd_bandwidths) <= 0):
        raise ValueError("Positive covariance ridge and kernel bandwidths required")
    if (cfg.clip_ratio is not None and not 0 < cfg.clip_ratio < 1) or not 0 < cfg.memory_fraction < 1:
        raise ValueError("Invalid clip_ratio or memory_fraction")
    if cfg.max_microbatch < 4 or cfg.advantage_normalization not in {None, "center", "group_std"}:
        raise ValueError("Invalid microbatch cap or advantage normalization")


def objective_config(cfg):
    result = asdict(cfg)
    for key in ["runs", "seeds"]:
        result.pop(key)
    return result


def build_config(recipe):
    data, backbone = recipe["data"], recipe["backbone"]
    method, objective = recipe["method"], recipe["objective"]
    training, sampler = recipe["training"], recipe["sampler"]
    if data["name"] != "imagenet" or backbone["name"] != "uvit_m4" or data["target_class"] != 104:
        raise ValueError("The Wallaby recipe requires ImageNet class 104 and the U-ViT-M/4 backbone")
    name = method["name"]
    task_weight, dist_weight = objective["task_weight"], objective["distribution_weight"]
    distribution = objective["distribution"]
    if not (task_weight >= 0 and dist_weight >= 0) or (distribution == "none") != (dist_weight == 0):
        raise ValueError("Distribution and reward weights disagree")
    if name == "sft":
        if task_weight or dist_weight:
            raise ValueError("SFT requires the supervised objective")
        objective_name, run = "sft", "sft"
    else:
        if not task_weight and not dist_weight:
            raise ValueError("An RL method requires a nonzero reward")
        objective_name = "_".join(
            part for part in ("class" if task_weight else "", distribution if dist_weight else "") if part
        )
        run = f"{name}_{objective_name}"
    if objective["name"] != objective_name:
        raise ValueError("Objective name and component weights disagree")
    config = Config(
        data_root=data["path"],
        split_file=data["split_file"],
        target_class=data["target_class"],
        architecture=backbone["architecture"],
        checkpoint=backbone["checkpoint"],
        output_root=recipe["run"]["output"],
        experiment=run,
        runs=(run,),
        seeds=(recipe["run"]["seed"],),
        iterations=training["iterations"],
        rollout_size=training["rollout_size"],
        learning_rate=training["learning_rate"],
        weight_decay=training["weight_decay"],
        max_grad_norm=training["max_grad_norm"],
        save_every=training["save_every"],
        sampler_steps=sampler["steps"],
        clip_x0=sampler["clip_x0"],
        schedule={
            key: sampler[key]
            for key in (
                "schedule",
                "beta_min",
                "beta_max",
                "num_train_timesteps",
                "prediction_type",
                "timestep_spacing",
                "image_shape",
            )
        },
        training_times=method["training_times"] if name != "sft" else None,
        reference_strength=method["reference_strength"] if name != "sft" else None,
        group_size=method["group_size"] if name == "grpo" else None,
        ppo_epochs=method["ppo_epochs"] if name == "grpo" else None,
        clip_ratio=method["clip_ratio"] if name == "grpo" else None,
        advantage_normalization=method["advantage_normalization"] if name == "grpo" else None,
        task_weight=task_weight,
        distribution_weight=dist_weight,
        distribution=distribution,
        **recipe["features"],
        **recipe["statistics"],
        **recipe["evaluation"],
        **recipe["hardware"],
    )
    if (
        config.schedule["schedule"] != "vp"
        or config.schedule["timestep_spacing"] != "trailing"
        or config.schedule["prediction_type"] != "epsilon"
    ):
        raise ValueError("U-ViT requires the trailing VP epsilon sampler")
    if config.schedule["image_shape"] != [
        config.architecture["in_chans"],
        config.architecture["img_size"],
        config.architecture["img_size"],
    ]:
        raise ValueError("Sampler image shape and backbone dimensions disagree")
    validate_config(config)
    return config


def validate(recipe):
    build_config(recipe)
