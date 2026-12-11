# Kaggle T4 × 2: supplied inputs, Run All

The main notebook does not create data or pretrain a DDPM. It audits the supplied
artifacts, fits shared auxiliary models once, runs ten RL configurations and exports
results. No full scientific run or CUDA benchmark was performed locally.

## 1. Attach the two inputs

Attach the MNIST NPZ and conditional Diffusers directory as Kaggle Inputs. The NPZ
must include `clean`, `observed`, `labels`, `is_corrupted`, `source_is_test`, and
`metadata_json`. Expected counts: 60,000 official train and 10,000 official test;
80% corrupted overall, sigma .35 in [0,1]. Preserve the provided mask and observations.
Optional `source_index` gives each image's split-local official index. Without it,
canonical order within each partition is inferred and checked against pinned official
MNIST pixels/labels. Arbitrarily reordered data must include correct indices.

The checkpoint path ends at the directory containing `unet/` and `scheduler/`.
Include any `provenance.json`/`dataset_metadata.json` beside it, or
`pretraining_provenance.json` inside it. The known f919bbf checkpoint is detected by
its model hash even when its metadata was not attached.

**Important:** the supplied historical conditional checkpoint used official train
and test. Its evaluations are independent of RL/auxiliary fitting, but contaminated
by DDPM pretraining. This suite cannot remove that exposure from existing weights.
Unknown provenance is explicitly reported as unverified, never as leakage-free.
The default `model.provenance_policy: report` allows the requested automatic run
with this limitation displayed before fitting and in every scientific report.
For a study requiring test independence, use `require_train_only` in YAML: preparation
then refuses known test exposure or unverified provenance before auxiliary training.
A YAML declaration `pretraining_exposure: train_only` is not accepted as proof.

Verified train-only evidence must bind `model_sha256`, UNet/scheduler tree hashes,
`complete: true`, `pretraining_exposure: train_only`, `official_test_used: false`,
the pinned `train_payload_sha256`, and a checksum-bound
`pretraining_source_indices.npy` containing exactly official train UIDs 0..59999.
This verifies the supplied provenance record and artifact identity; it is not an
independent observation of an external training run.

## 2. Run the six-cell notebook

1. Select **GPU T4 × 2**, enable Internet for clone/dependency installation.
2. Open `notebooks/run_experiments.ipynb`. Cell 1 installs pinned dependencies with
   pip's download cache disabled. Use a fresh kernel to avoid preloaded-package conflicts.
3. Set `DATASET_PATH`, `PRETRAINED_PATH`, `OUTPUT_DIR` and `REPO_PATH` in cell 2.
   Leave `RESUME=True`. Leave the ten experiment IDs for the full symmetric matrix.
   All scientific settings come from YAML; no per-notebook formulas or training loops.
4. Run All. Cell 3 audits inputs, fits both DigitNets, normalization and one frozen D,
   calibrates components, and evaluates the pretrained baseline. Cell 4 launches
   two independent masked CUDA worker queues. Cell 5 evaluates/reports/plots.
   Cell 6 attempts compact and full archives independently.

The matrix pairs GRPO/AM for classifier, D-only, classifier+.03D,
classifier+.1D, and conditional MMD. To run a subset, edit only `EXPERIMENTS`.
SFT/Gaussian-KL/other combined modes remain explicit optional registry entries.

CUDA availability and two visible devices are checked. Driver/CUDA binary
compatibility is checked by actual model execution, not assumed from CPU tests.
Dependencies need to install successfully in the selected Kaggle image; a driver
or wheel mismatch must be resolved in setup before starting preparation.

## 3. Monitor the run

* `results/shared/input_audit.json`: shapes, conditioning probe, source identities,
  scheduler, hashes and explicit provenance verdict.
* `results/storage_plan.json`: live free space and an uncompressed planning estimate,
  including both archives. This is not a guaranteed space prediction.
* `results/suite_status.json`: GPU assignments and final worker outcomes.
* `results/runs/<id>/status.json`: last committed iteration, failure/finished state.
* `results/runs/<id>/logs/worker.log`: immediate flushed worker output and measured ETA.
* `logs/*_history.csv`, JSONL, `worker_attempts.json`: rewards, losses, cost and retries.

GPU masks respect a parent `CUDA_VISIBLE_DEVICES` mapping. Global physical-device
locks prevent conflicting suite launches. Each worker exits after its experiment,
releasing its CUDA context. No DDP, AMP, changed rollout budget or extra RL seed.

Physical microbatches are profiled inside the .8 memory fraction. On a CUDA OOM,
the worker records the last committed iteration and exits with a dedicated code. Up to
two fresh-process retries halve the physical cap, preserving effective batches,
training times, rewards, iterations and optimizer-update counts. Retry details are
saved; cross-device bitwise equivalence is not asserted.

## 4. Failure, disk space and partial outputs

A failed experiment does not prevent the other queue/jobs from running. The suite
prints **PARTIAL SUITE**, stores failed outcomes, and returns so cells 5 and 6 can
report/export completed models and valid partial evaluation checkpoints. Missing
runs are listed explicitly; their final results are never filled in. Use
`runner.continue_on_error: false` to raise after queue completion instead.

Every checkpoint checks live free space and keeps a configurable 1-GiB reserve.
Writes use `.pending` and atomic replacement. `previous.pt` preserves the previous
complete optimizer/RNG/reward-buffer state. An unreadable latest state falls back
to it, retains the bad file under `recovery/`, reconciles logs, and replays work.
No partial iteration is marked committed. Evaluation caches require completion
manifests. Completed run signatures and final exports are verified before skipping.

The exporter checks space for each uncompressed archive, writes atomically, and
keeps any earlier archive if an export fails. Compact export is attempted first;
a full archive includes `latest.pt`/`previous.pt` and snapshots. Raw input NPZ is not
bundled. Metrics, logs and final models remain in the results directory even when
an archive cannot fit. No automatic deletion/pruning changes the agreed checkpoint
protocol. Free space can still be consumed externally between checks.

Kaggle session termination can stop Python before cleanup/export; no program can
guarantee an archive after forcible runtime destruction. Preserve notebook output
versions or download/copy the existing results while the session is alive. Committed
checkpoints bound replay to the last saved five-iteration state. GPU quota/runtime
limits are external; ETA is measured, not a promise that all jobs fit one session.

## 5. Resume

For the same live session, rerun with the same paths and `RESUME=True`. Shared
models are reused; completed experiments are skipped. Other experiment selections
and input locations may change; scientific contents/settings may not.

For a new session, attach the full ZIP or extracted results as a third, **resume-only**
input, restore `results/` into `/kaggle/working/`, and point `OUTPUT_DIR` there. Keep
both original input artifacts attached. Use the same repository commit/scientific
implementation that produced the checkpoints; the package refuses incompatible
resume. The compact ZIP intentionally lacks optimizer states and cannot resume RL.

## CLI equivalents

```bash
uv sync --frozen --extra dev --python 3.11
uv run mnist-ft audit --config inputs.yaml --all
uv run mnist-ft prepare --config inputs.yaml --all
uv run mnist-ft train --config inputs.yaml --all --resume
uv run mnist-ft evaluate --config inputs.yaml --all
uv run mnist-ft report --config inputs.yaml --all
uv run mnist-ft export --config inputs.yaml --all --compact
uv run mnist-ft export --config inputs.yaml --all
```

`inputs.yaml` contains only `data.path`, `model.pretrained_path`, and `output`.
Defaults already target two CUDA GPUs. Evaluation-only does not fit auxiliaries;
report-only regenerates from numeric artifacts without sampler calls. For offline
plot regeneration after moving results, set both input paths to null and use the
verified shared copies. See README for the full output tree and metric definitions.
