# Checkpoints

Weights and optimizer states are generated artifacts and are excluded from Git.

* `artifacts/pretrain/latest.pt`: model, AdamW, LR scheduler, AMP scaler, epoch,
  RNG state, history, input/config signature; resume at an epoch boundary.
* `artifacts/pretrain/pipeline/{unet,scheduler}`: common frozen starting point.
* `artifacts/classifiers/{reward,evaluation}_latest.pt`: full epoch resume state.
* `artifacts/classifiers/{reward,evaluation}.pt`: shared frozen classifier weights.
* `artifacts/<baseline|discriminator>/checkpoints/latest.pt`: policy, optimizer,
  AMP scaler, discriminator and its optimizer where applicable, completed iteration,
  RNG state, warmup status, histories, common-input hashes and config signature.
* `iteration_NNNNN.pt`: policy-only evaluation snapshots with provenance.
* `artifacts/<method>/final_pipeline`: final Diffusers components.


`--resume` restores full state; snapshots and external pipelines initialize/evaluate
weights only. A partial iteration/epoch is rerun from the latest committed checkpoint.
Changing scientific settings or inputs requires a new output directory. Moving the
whole artifacts folder between Kaggle sessions is supported. Importing an old
Accelerate `checkpoint_latest` is not a full-state resume of this trainer: use its
exported `pipeline` as an external starting point.

Only load trusted full-state `.pt` files: optimizer/RNG serialization uses pickle.
Use `scripts/export_artifacts.py` for a SHA256-indexed portable ZIP. Existing
pretrained weights are loaded locally or from the Kaggle Dataset; they are not
silently downloaded or relabeled as newly trained.
