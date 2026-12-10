> Historical saved notebook output; not produced by this repository.

# Experimental report

Scope: single root seed 42; descriptive, not inferential.

- Baseline collapse diagnostics: target-class entropy decreased, target intra-class diversity ratio < 0.75, one class exceeds 50%.
- Baseline reward hacking: reward/evaluation success gap=0.0204; disagreement=0.0288.
- Best alignment to all-class p_data by feature FID: pretrained.
- Best target-conditional feature FID: pretrained.
- Best target intra-class diversity ratio: pretrained.
- Discriminator signal after task saturation: {"grpo_baseline": {"iterations": 79, "distributional_reward_std": 0.0, "combined_active_groups": 0.12974683544303797}, "grpo_discriminator": {"iterations": 50, "distributional_reward_std": 0.3900218203663826, "combined_active_groups": 1.0}}
- Measured overhead vs baseline: {"grpo_baseline": 0.0, "grpo_discriminator": 0.05455181572172378}

These rankings do not imply statistical significance or that the discriminator must be preferred under every trade-off.