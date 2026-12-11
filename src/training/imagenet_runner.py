"""Public entry points for ImageNet64 training and matched-noise evaluation."""

import copy
import fcntl
import json
from contextlib import contextmanager
from pathlib import Path

import torch

from distributional_rl.config.imagenet import build_config
from distributional_rl.data.wallaby import load_inputs
from distributional_rl.evaluation.imagenet import evaluate as evaluate_policy
from distributional_rl.runtime.imagenet import model_hash, seed_all
from distributional_rl.samplers.imagenet import DDPMSampler
from distributional_rl.training.imagenet import build_backbone, build_encoder, resolve_bandwidth, run_suite


@contextmanager
def _experiment(root):
    root.mkdir(exist_ok=True, parents=True)
    with (root / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another process is using {root}") from exc
        yield


def train(recipe):
    cfg = build_config(recipe)
    with _experiment(Path(cfg.output_root) / cfg.experiment):
        return run_suite(cfg)


def evaluate(recipe):
    """Regenerate baseline and available tuned samples at the configured evaluation seed."""
    cfg = build_config(recipe)
    if not torch.cuda.is_available():
        raise RuntimeError("ImageNet evaluation requires a CUDA device")
    root = Path(cfg.output_root) / cfg.experiment
    with _experiment(root):
        device = torch.device("cuda")
        seed_all(0)
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        base, schedule, data, provenance = load_inputs(cfg, device)
        evaluator = build_backbone(
            encoder=build_encoder(cfg, device),
            classifier_name=cfg.evaluator_classifier,
            microbatch=cfg.feature_microbatch,
            device=device,
        )
        resolve_bandwidth(cfg, evaluator, data)
        sampler = DDPMSampler(**schedule, steps=cfg.sampler_steps, device=device, clip_x0=cfg.clip_x0)
        profile = root / "auxiliary/sampling_profile.json"
        microbatch = (
            json.loads(profile.read_text())["selected"]["microbatch"]
            if profile.exists()
            else min(cfg.feature_microbatch, cfg.max_microbatch)
        )
        folder = root / f"{cfg.runs[0]}_seed{cfg.seeds[0]}"
        weights = folder / "uvit.pt"
        if folder.exists() and not weights.exists():
            raise FileNotFoundError(f"Training has not exported the final weights at {weights}")
        if weights.exists():
            manifest = json.loads((root / "manifest.json").read_text())
            content_keys = (
                "source_model_sha256",
                "train_manifest_sha256",
                "val_manifest_sha256",
                "split_file_sha256",
            )
            if (
                any(manifest["provenance"][key] != provenance[key] for key in content_keys)
                or manifest["scheduler"] != schedule
            ):
                raise ValueError(f"Data or pretrained model differ from {root / 'manifest.json'}")
            networks = manifest["frozen_networks"]
            if (
                model_hash(evaluator.encoder) != networks["features"]["model_sha256"]
                or model_hash(evaluator.net) != networks["independent_evaluator"]["model_sha256"]
            ):
                raise ValueError("Selected feature encoder or evaluator differs from the training run")
            report = json.loads((folder / "report.json").read_text())
            if not report["complete"]:
                raise RuntimeError(f"Training has not completed at {folder}")
            identity_fields = (
                "sampler_steps",
                "clip_x0",
                "distribution",
                "task_weight",
                "distribution_weight",
            )
            if any(manifest["config"][key] != getattr(cfg, key) for key in identity_fields):
                raise ValueError("Selected sampler or objective differs from the training run")
        results = {
            "pretrained": evaluate_policy(
                base,
                base,
                sampler,
                evaluator,
                data,
                cfg,
                microbatch,
                folder.parent / "evaluation" / folder.name / "pretrained",
                0,
                0,
            )
        }
        if weights.exists():
            net = copy.deepcopy(base)
            net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
            results[cfg.runs[0]] = evaluate_policy(
                net,
                base,
                sampler,
                evaluator,
                data,
                cfg,
                microbatch,
                root / "evaluation" / folder.name / "tuned",
                report["iterations"],
                report["optimizer_updates"],
            )
        return results
