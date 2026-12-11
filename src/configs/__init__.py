"""Compose installed training recipes into plain, fully resolved dictionaries."""

import ast
import operator
import re
from importlib.resources import files

import yaml
from hydra import compose, initialize_config_module
from hydra.errors import HydraException
from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException


class _ConfigDumper(yaml.SafeDumper):
    """Keep the same boolean spelling in recipes and generated YAML snapshots."""

    def represent_bool(self, value):
        return self.represent_scalar("tag:yaml.org,2002:bool", str(value))


_ConfigDumper.add_representer(bool, _ConfigDumper.represent_bool)


def dump_config(values: dict) -> str:
    return yaml.dump(values, Dumper=_ConfigDumper, sort_keys=False)


_OPERATIONS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Div: operator.truediv,
    ast.Mult: operator.mul,
    ast.Pow: operator.pow,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}


def _calculate(expression):
    """Evaluate numeric YAML arithmetic with Python precedence and parentheses."""

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.UAdd):
                return +visit(node.operand)
            if isinstance(node.op, ast.USub):
                return -visit(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPERATIONS:
            return _OPERATIONS[type(node.op)](visit(node.left), visit(node.right))
        raise ValueError(f"Expected a numeric arithmetic expression, got {expression!r}")

    return visit(ast.parse(str(expression), mode="eval").body)


def recipe_names(*, include_fixtures: bool = False) -> list[str]:
    prefixes = ("train_midtrain_", "smoke_") if include_fixtures else ("train_midtrain_",)
    return sorted(
        path.name.removesuffix(".yaml")
        for path in files(__package__).iterdir()
        if path.name.startswith(prefixes) and path.name.endswith(".yaml")
    )


def compose_recipe(name: str, overrides=()) -> dict:
    """Load one named recipe. CLI assignments may update existing component fields."""
    name = name.removesuffix(".yaml")
    if name not in recipe_names(include_fixtures=True):
        raise ValueError(f"Unknown training recipe: {name!r}")
    overrides = list(overrides)
    for assignment in overrides:
        key, equals, _ = assignment.partition("=")
        if not equals or key.startswith("hydra.") or not re.fullmatch(r"\w+(?:\.\w+)+", key):
            raise ValueError(f"Expected an assignment to an existing component field, got {assignment!r}")
    if not OmegaConf.has_resolver("arithmetic"):
        OmegaConf.register_new_resolver("arithmetic", _calculate)
    try:
        with initialize_config_module(config_module=__package__, version_base="1.3"):
            recipe = compose(config_name=name, overrides=overrides)
        return OmegaConf.to_container(recipe, resolve=True, throw_on_missing=True)
    except (HydraException, OmegaConfBaseException) as exc:
        raise ValueError(f"Invalid configuration for {name}: {exc}") from exc
