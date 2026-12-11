"""ImageNet adapters for the historical single-argument unlabelled reward API."""

from functools import partial

from distributional_rl.methods.adjoint_matching import am_update as _am_update
from distributional_rl.methods.adjoint_matching import lean_adjoints as _lean_adjoints
from distributional_rl.methods.grpo import grpo_update as _grpo_update
from distributional_rl.rewards.imagenet import reward_values

grpo_update = partial(_grpo_update, score=reward_values)
am_update = partial(_am_update, score=reward_values)
lean_adjoints = partial(_lean_adjoints, score=reward_values)
