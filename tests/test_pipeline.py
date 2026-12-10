"""Small CPU integration: both condition modes, every stage, exact resume, evaluation artifacts."""

import copy
import json
from pathlib import Path
import shutil
import pytest
import torch
from mnist_ft import pretrain, classifiers, trainer, evaluation
from mnist_ft.utils import setup, load_checkpoint


@pytest.mark.parametrize("conditional", [True, False])
def test_end_to_end_and_rl_resume(config, conditional):
    config["model"]["conditional"] = conditional
    root = Path(config["output"])
    setup(config)
    pretrain.run(config, torch.device("cpu"))
    classifiers.run(config, torch.device("cpu"))
    # Compare resumed run with uninterrupted run from identical shared artifacts.
    second = root.parent / "resumed"
    shutil.copytree(root, second)
    for method in ("baseline", "discriminator"):
        setup(config)
        trainer.run(config, torch.device("cpu"), method)
        resumed = copy.deepcopy(config)
        resumed["output"] = str(second)
        setup(resumed)
        trainer.run(resumed, torch.device("cpu"), method, stop_after=1)
        setup(resumed)
        trainer.run(resumed, torch.device("cpu"), method, resume=True)
        a, b = [load_checkpoint(p / method / "checkpoints/latest.pt") for p in (root, second)]
        for key in a["policy"]:
            assert torch.equal(a["policy"][key], b["policy"][key]), key
        if method == "discriminator":
            for key in a["discriminator"]:
                assert torch.equal(a["discriminator"][key], b["discriminator"][key]), key
        assert a["rewards_history"] == b["rewards_history"]
        assert (root / method / "history.csv").is_file()
    common = [
        json.loads((root / m / "manifest.json").read_text())["contract"]["common"]
        for m in ("baseline", "discriminator")
    ]
    assert common[0] == common[1]
    for method in ("pretrained", "baseline", "discriminator"):
        result = evaluation.run(config, torch.device("cpu"), method)
        assert result["n"] == config["evaluation"]["samples"]
        assert (root / "evaluation" / method / "generated_grid.png").is_file()
    table = evaluation.compare(config)
    assert len(table) == 3
    assert (root / "comparison/paired_samples.png").is_file()
    result = evaluation.run(
        config, torch.device("cpu"), "baseline", root / "baseline/checkpoints/iteration_00001.pt"
    )
    assert (root / "evaluation/baseline/iteration_00001/metrics.json").exists()
    # Classifier mutation must be detected before another run starts.
    with (root / "classifiers/reward.pt").open("ab") as handle:
        handle.write(b"modified")
    with pytest.raises(ValueError, match="Incompatible"):
        trainer.run(config, torch.device("cpu"), "baseline", resume=True)


def test_pretrain_resume_exact(config):
    config["pretrain"]["epochs"] = 2
    root = Path(config["output"])
    setup(config)
    pretrain.run(config, torch.device("cpu"))
    resumed = copy.deepcopy(config)
    resumed["output"] = str(root.parent / "resumed")
    setup(resumed)
    pretrain.run(resumed, torch.device("cpu"), stop_after=1)
    setup(resumed)
    pretrain.run(resumed, torch.device("cpu"), resume=True)
    a, b = [load_checkpoint(Path(c["output"]) / "pretrain/latest.pt") for c in (config, resumed)]
    for key in a["model"]:
        assert torch.equal(a["model"][key], b["model"][key]), key
    assert a["history"] == b["history"]


def test_import_does_not_convert_conditioning(config):
    config["model"]["conditional"] = False
    pretrain.run(config, torch.device("cpu"))
    root = Path(config["output"])
    imported = copy.deepcopy(config)
    imported["pretrain"]["pretrained_path"] = str(root / "pretrain/pipeline")
    imported["output"] = str(root.parent / "imported")
    pretrain.run(imported, torch.device("cpu"))
    imported["model"]["conditional"] = True
    imported["output"] = str(root.parent / "wrong")
    with pytest.raises(ValueError, match="conditioning"):
        pretrain.run(imported, torch.device("cpu"))


def test_classifiers_resume_exact(config):
    config["classifiers"]["epochs"] = 2
    root = Path(config["output"])
    setup(config)
    classifiers.run(config, torch.device("cpu"))
    resumed = copy.deepcopy(config)
    resumed["output"] = str(root.parent / "resumed")
    setup(resumed)
    classifiers.run(resumed, torch.device("cpu"), stop_after=1)
    setup(resumed)
    classifiers.run(resumed, torch.device("cpu"), resume=True)
    for name in ("reward", "evaluation"):
        a, b = [
            load_checkpoint(Path(c["output"]) / f"classifiers/{name}_latest.pt") for c in (config, resumed)
        ]
        for key in a["model"]:
            assert torch.equal(a["model"][key], b["model"][key]), key
        assert a["history"] == b["history"]
