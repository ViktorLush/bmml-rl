"""Immediate atomic CSV snapshots plus flushed JSONL and human-readable logs."""

import json
from pathlib import Path

from distributional_rl.runtime.mnist import json_safe, save_history


class RunLogger:
    def __init__(self, folder):
        self.root = Path(folder) / "logs"
        self.root.mkdir(parents=True, exist_ok=True)
        self.histories = {k: [] for k in ("training", "reward_samples", "compute", "evaluation")}

    def event(self, message, **fields):
        row = {"message": message, **json_safe(fields)}
        with (self.root / "events.jsonl").open("a") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")
            f.flush()
        with (self.root / "training.log").open("a") as f:
            f.write(message + " " + json.dumps(json_safe(fields), allow_nan=False) + "\n")
            f.flush()
        print(message, fields, flush=True)

    def append(self, stream, rows):
        if isinstance(rows, dict):
            rows = [rows]
        self.histories[stream].extend(rows)
        save_history(
            self.histories[stream],
            self.root / f"{stream}_history.csv"
            if stream != "reward_samples"
            else self.root / "reward_samples.csv",
        )
        with (self.root / f"{stream}.jsonl").open("a") as f:
            for row in rows:
                f.write(json.dumps(json_safe(row), allow_nan=False) + "\n")
            f.flush()

    def restore(self, state):
        self.histories = state
        for key, rows in state.items():
            if rows:
                save_history(
                    rows,
                    self.root / f"{key}_history.csv"
                    if key != "reward_samples"
                    else self.root / "reward_samples.csv",
                )
            (self.root / f"{key}.jsonl").write_text(
                "".join(json.dumps(json_safe(r), allow_nan=False) + "\n" for r in rows)
            )


def scalar_stats(values, prefix):
    if values is None:
        return {f"{prefix}_{k}": None for k in ("mean", "std", "min", "max")}
    values = values.detach().float()
    return {
        f"{prefix}_mean": float(values.mean()),
        f"{prefix}_std": float(values.std(unbiased=False)),
        f"{prefix}_min": float(values.min()),
        f"{prefix}_max": float(values.max()),
    }
