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

Source metadata, if provided beside `pipeline`, is copied into pretrained_manifest
and checked for a claimed dataset hash. Known source hash matching detects the
conditional weights introduced in `f919bbf` and records train+test exposure. Unknown
sources remain explicitly unknown unless metadata or configuration declares exposure.

The earlier Google Drive/source-layout fallbacks are archived, not active. Classifier
imports require canonical source/split manifests. A full exported results directory
contains verified shared weights/statistics and can support inference/evaluation
without retraining auxiliaries; raw NPZ itself is not included in ZIP exports.
