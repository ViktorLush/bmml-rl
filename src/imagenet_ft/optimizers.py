"""Dataset-facing exports for the shared diffusion policy updates."""

from functools import partial

from distributional_rl.diffusion import (
    batch_means as batch_means,
    normal_log_prob as normal_log_prob,
    transition_kl as transition_kl,
)
from distributional_rl.optimizers import (
    am_update as _am_update,
    grpo_update as _grpo_update,
    group_advantages as group_advantages,
    lean_adjoints as _lean_adjoints,
    select_transitions as select_transitions,
    sft_update as sft_update,
)
from .diffusion import epsilon_prediction as epsilon_prediction
from .rewards import reward_values

# The original Wallaby rewards also accept a single image batch for unlabelled rollouts.
grpo_update = partial(_grpo_update, score=reward_values)
am_update = partial(_am_update, score=reward_values)
lean_adjoints = partial(_lean_adjoints, score=reward_values)
