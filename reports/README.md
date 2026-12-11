# Verification and historical evidence

* `source_audit.json`: read-only audit of the actual source, source checkpoint and
  dataset permissions/splits. No new scientific training.
* `input_read_only_audit.json`: current input-audit implementation applied to the
  supplied local NPZ/checkpoint, including pinned official source identities,
  conditional forward and the **known_test_exposure** verdict. No fitting.
* `validation.json`, `pytest.xml`, `pytest-py313.xml`: actual local engineering verification.
* `configuration_examples.json`: resolved GRPO/AM classifier+D examples with
  placeholder input paths, generated from the canonical YAMLs; no run results.
* `historical/`: saved original notebook outputs, not the new protocol's results.

New measured scientific runs are written only under the configured ignored results
directory, together with the exact shared artifacts/manifests that produced them.
Earlier engineering reports are retained in `archive/legacy_grpo/reports`.
