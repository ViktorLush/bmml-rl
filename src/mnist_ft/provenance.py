"""Compare the active numerical protocol to the one stored in a shared MNIST bundle."""

from copy import deepcopy
from functools import lru_cache
from importlib.resources import files
import json

from .utils import science_hash, scientific_config


@lru_cache(maxsize=1)
def _migration():
    return json.loads(files(__package__).joinpath("v02_compatibility.json").read_text())


def verify_protocol(config, manifest):
    installed = science_hash()
    saved = manifest["implementation_sha256"]
    expected = manifest["scientific_config"]
    if installed != saved:
        migration = _migration()
        if installed != migration["refactored_hash"] or saved != migration["source_hash"]:
            raise ValueError("Scientific implementation changed; use a fresh results directory")
        # These values were fixed constants of the original implementation.
        # The checkpoint's signature still authenticates the original manifest.
        expected = deepcopy(expected)
        methods = {"grpo": expected.pop("grpo"), "am": expected.pop("am"), "sft": {}}
        for key in ("groups", "group_size"):
            expected["training"][key] = methods["grpo"].pop(key)
        for method in config.methods.values():
            if method != {"name": method["name"], **methods[method["name"]]}:
                raise ValueError("Shared legacy optimizer configuration changed")
        for group, fields in migration["implicit_fields"].items():
            expected[group].update(fields)
        for group in ("model", "discriminator"):
            if expected[group].pop("conditional") is not True:
                raise ValueError("Unsupported unconditional MNIST protocol")
        for key, value in migration["hardware_seeds"].items():
            if config.hardware[key] != value:
                raise ValueError("Shared profiling seed changed")
    if expected != scientific_config(config):
        raise ValueError("Shared scientific configuration changed")
