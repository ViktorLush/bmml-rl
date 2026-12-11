# Checkpoints and source weights

Canonical runs receive a conditional Diffusers checkpoint through Kaggle Inputs.
No generative pretraining occurs in the suite. Shared preparation copies the exact
reference into `results/shared/reference_model`; every exported model must use that
reference for the terminal decoder. `mnist_ft.diffusion.infer_export` verifies it.

Run resume states live in `results/runs/<id>/checkpoints/latest.pt`, atomically saved
every five iterations. They contain policy, optimizer, RNG, statistics buffers,
calibration, counters, histories, resolved configuration and shared/sampler hashes.
`previous.pt` retains the previous complete state. Missing/unreadable latest files
can be recovered from it; corrupt files are preserved under `recovery/`.
Policy snapshots retain inference/evaluation metadata and distributional buffers,
without duplicating frozen auxiliary weights. GRPO resumes with two optimizer
updates per iteration and AM with one. `final_model` includes UNet weights and the
required sampler/reference manifest; it is not standard DDPMPipeline inference.

The previously committed conditional source is retained in Git history at
`b1fcb0bfb685a65ece66840046bafdfb374c1c80`; local existing files are preserved, but
weights are no longer tracked by the active branch. Upload the needed source to
Kaggle Inputs. Generated datasets, models, optimizer states and results are ignored.

**Legacy data leakage:** these historical conditional weights were pretrained on
the 70,000-image official train+test union. Their model hash is pinned in
`src/distributional_rl/runtime/known_reference.json`. The input audit reports known test exposure;
they must not be described as a leakage-free source. `require_train_only` refuses
them before fitting auxiliaries. The suite does not retrain or modify input weights.
