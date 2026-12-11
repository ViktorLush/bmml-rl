# Canonical inputs

Provide a saved MNIST NPZ and a conditional Diffusers directory through Kaggle
Inputs. The active suite does not download MNIST, manufacture corruption, initialize
random class embeddings, or pretrain a generator.

Required NPZ fields: clean/observed uint8 [N,28,28], integer labels [N], binary
is_corrupted/source_is_test [N], scalar metadata_json with corruption_fraction=.8,
corruption_sigma=.35. Production validates 70k sources/10k test and exact global
corruption count. Uncorrupted observations must equal originals. All split IDs and
class counts are saved. The original clean versions of corrupted train sources
are excluded from auxiliary training and reward/normalization preparation.

The source directory contains unet/config.json, weights, scheduler/scheduler_config.json.
An actual `nn.Embedding(10,...)` and compatible epsilon/fixed_small schedule are
required. The canonical linspace grid/frozen terminal decoder is defined in the
package, irrespective of the source scheduler's historical inference grid.

Source identity auditing compares clean official train/test payloads with pinned
MNIST IDX digests. `source_index`, if present, must provide unique split-local
indices; otherwise canonical within-partition order is verified. Full row indices,
official UIDs, original masks and per-class counts are saved. The supplied NPZ is
never rewritten or re-corrupted.

Source metadata is checked for model/dataset/component hashes when available.
Known source hash matching detects the train+test conditional weights introduced
in f919bbf. Unknown records or a YAML train-only claim do not establish independence.
`backbone.provenance_policy: report` runs with a visible DATA LEAKAGE/UNVERIFIED banner;
`require_train_only` stops before fitting. Only complete, artifact-bound train-only
source-index evidence earns `verified_train_only`. See KAGGLE_RUNBOOK.md for the
schema. Input audit is available without training through `mnist-ft audit`.

The earlier Google Drive/source-layout fallbacks are archived, not active. Classifier
imports require canonical source/split manifests. A full exported results directory
contains verified shared weights/statistics and can support inference/evaluation
without retraining auxiliaries; raw NPZ itself is not included in ZIP exports.
