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
The default `backbone.provenance_policy: report` allows the requested automatic run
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

## 2. Clone and run the CLI

The [Kaggle instructions in the README](../README.md#запуск-в-kaggle-из-ячейки) provide complete Bash cells for clone/install, single-run training and the two-GPU MNIST suite. Replace the example Input paths and run them in an ordinary Kaggle notebook. [The example notebook](../notebooks/run_experiments.ipynb) invokes the same commands.

The default matrix pairs GRPO/AM for class, discriminator, class plus discriminator at 0.03 and 0.1, and conditional MMD. To select a subset, pass `--all --set 'run.experiments=[grpo_class,am_class]'`. Every worker reads the resolved configuration for its selected recipe.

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
prints **PARTIAL SUITE**, stores failed outcomes, and returns so the evaluation and export stages can
report/export completed models and valid partial evaluation checkpoints. Missing
runs are listed explicitly; their final results are never filled in. Use
`runner.continue_on_error=False` to raise after queue completion instead.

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

For the same live session, rerun with the same paths and `runner.resume=True`. Shared
models are reused; completed experiments are skipped. Other experiment selections
and input locations may change; scientific contents/settings may not.

For a new session, attach the full ZIP or extracted results as a third, **resume-only**
input, restore `results/` into `/kaggle/working/`, and set `run.output` to that directory. Keep
both original input artifacts attached. Use the same repository commit/scientific
implementation that produced the checkpoints; the package refuses incompatible
resume. The compact ZIP intentionally lacks optimizer states and cannot resume RL.

To regenerate only the plots after moving a complete results directory, use `mnist-ft report` with the original recipe, `--all`, `--set run.output=/kaggle/working/results`, `--set data.path=null` and `--set backbone.pretrained_path=null`. The stage reads the verified artifacts.
