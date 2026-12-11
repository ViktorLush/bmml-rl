"""Adaptive physical microbatches; profiling restores model weights and RNG state."""

import gc
import json
import time

import torch

from distributional_rl.runtime.mnist import restore_rng, rng_state, synchronize


def profile_microbatch(model, step_fn, cfg, device, label, work_items=None):
    if device.type != "cuda":
        return 4, {"label": label, "microbatch": 4, "device": "cpu"}
    state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    random_state = rng_state()
    records = []
    size = min(4, cfg.max_microbatch)
    try:
        while size <= cfg.max_microbatch:
            model.load_state_dict(state)
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
            )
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
                    if not records and size > 1:
                        size = max(1, size // 2)
                        continue
                    break
                records.append(
                    {
                        "microbatch": size,
                        "seconds": elapsed,
                        "examples_per_second": (size if work_items is None else work_items) / elapsed,
                        "peak_bytes": peak,
                    }
                )
                size *= 2
            except torch.cuda.OutOfMemoryError:
                model.zero_grad(set_to_none=True)
                if not records and size > 1:
                    size = max(1, size // 2)
                    continue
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
    best = max(
        (row for row in records if row["examples_per_second"] >= 0.90 * best_rate),
        key=lambda row: row["microbatch"],
    )
    report = {"label": label, "selected": best, "trials": records}
    print(json.dumps(report, ensure_ascii=False))
    return best["microbatch"], report


def optimizer_config(c, spec):
    from types import SimpleNamespace

    return SimpleNamespace(**c.training, **c.methods[spec["id"]])


def profile_policy(c, spec, net, shared, reward):
    from types import SimpleNamespace

    from distributional_rl.methods.adjoint_matching import am_update
    from distributional_rl.methods.grpo import grpo_update
    from distributional_rl.methods.sft import sft_update
    from distributional_rl.runtime.mnist import isolated_rng
    from distributional_rl.samplers.mnist import rollout_labels

    if shared.sampler.device.type == "cpu":
        return c.hardware["cpu_microbatch"], {
            "device": "cpu",
            "physical_microbatch": c.hardware["cpu_microbatch"],
            "cuda_profiled": False,
        }
    cfg = optimizer_config(c, spec)
    work = c.training["rollout_size"] * (
        1 if spec["optimizer"] == "sft" else min(cfg.training_times, shared.sampler.num_actions)
    )
    with isolated_rng(c.hardware["training_profile_seed"]):
        labels = rollout_labels(c, 1, shared.sampler.device)
        rollout = (
            shared.sampler.sample(net, shared.base, len(labels), shared.microbatch, True, labels=labels)
            if spec["optimizer"] != "sft"
            else None
        )

        def probe(size, opt):
            if spec["optimizer"] == "sft":
                sft_update(
                    net,
                    shared.sampler,
                    shared.training_data["target_x"],
                    opt,
                    len(labels),
                    size,
                    cfg.max_grad_norm,
                    shared.training_data["target_y"],
                )
            else:
                update = grpo_update if spec["optimizer"] == "grpo" else am_update
                update(net, shared.base, shared.sampler, rollout, reward, opt, cfg, size)

        profile_cfg = SimpleNamespace(
            max_microbatch=min(c.hardware["max_microbatch"], work),
            memory_fraction=c.hardware["memory_fraction"],
            learning_rate=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
        )
        return profile_microbatch(net, probe, profile_cfg, shared.sampler.device, spec["id"], work_items=work)


class ComputeMeter:
    """Top-level UNet calls and image/time pairs; VJP/backward calls are logged by optimizers."""

    def __init__(self, policy, reference):
        self.phase = "other"
        self.counts = {}
        self.handles = []
        for name, model in [("policy", policy), ("reference", reference)]:
            self.handles.append(model.register_forward_hook(self._hook(name)))

    def _hook(self, name):
        def record(module, args, output):
            row = self.counts.setdefault(self.phase, {})
            row[name + "_forward_calls"] = row.get(name + "_forward_calls", 0) + 1
            row[name + "_image_evaluations"] = row.get(name + "_image_evaluations", 0) + len(args[0])

        return record

    def totals(self):
        result = {}
        for row in self.counts.values():
            for k, v in row.items():
                result[k] = result.get(k, 0) + v
        return result

    def close(self):
        for handle in self.handles:
            handle.remove()
