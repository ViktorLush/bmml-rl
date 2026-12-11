"""Dataset-facing exports for the shared diffusion policy updates."""

from distributional_rl.diffusion import (
    batch_means as batch_means,
    normal_log_prob as normal_log_prob,
    transition_kl as transition_kl,
)
from distributional_rl.optimizers import (
    am_update as am_update,
    grpo_update as grpo_update,
    group_advantages as group_advantages,
    lean_adjoints as lean_adjoints,
    select_transitions as select_transitions,
    sft_update as sft_update,
    reward_values as reward_values,
)
from .diffusion import epsilon_prediction as epsilon_prediction
