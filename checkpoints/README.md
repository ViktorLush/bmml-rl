# Checkpoints and source weights

Canonical runs receive a conditional Diffusers checkpoint through Kaggle Inputs.
No generative pretraining occurs in the suite. Shared preparation copies the exact
reference into `results/shared/reference_model`; every exported model must use that
reference for the terminal decoder. `mnist_ft.diffusion.infer_export` verifies it.

Run resume states live in `results/runs/<id>/checkpoints/latest.pt`, atomically saved
every five iterations. They contain policy, optimizer, RNG, statistics buffers,
calibration, counters, histories, resolved configuration and shared/sampler hashes.
Policy snapshots retain inference/evaluation metadata and distributional buffers,
without duplicating frozen auxiliary weights. GRPO resumes with two optimizer
updates per iteration and AM with one. `final_model` includes UNet weights and the
required sampler/reference manifest; it is not standard DDPMPipeline inference.

The previously committed conditional source is retained in Git history at
`b1fcb0bfb685a65ece66840046bafdfb374c1c80`; local existing files are preserved, but
weights are no longer tracked by the active branch. Upload the needed source to
Kaggle Inputs. Generated datasets, models, optimizer states and results are ignored.
