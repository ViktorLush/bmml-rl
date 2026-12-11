# Verification and historical evidence

* `source_audit.json`: read-only audit of the actual source, source checkpoint and
  dataset permissions/splits. No new scientific training.
* `input_read_only_audit.json`: current input-audit implementation applied to the
  supplied local NPZ/checkpoint, including pinned official source identities,
  conditional forward and the **known_test_exposure** verdict. No fitting.
* `validation.json`, `pytest.xml` and `pytest-py313.xml` record the original MNIST checks. The current package and GPU runs are documented in [the server validation record](../docs/VALIDATION.md).
* `configuration_examples.json` contains saved GRPO/AM classifier+D configurations from the previous MNIST protocol. Compatibility tests use them to verify existing checkpoints. Use `bmml-train -cn RECIPE --print-config` to see current settings.
* `historical/`: saved original notebook outputs, not the new protocol's results.

New measured scientific runs are written only under the configured ignored results
directory, together with the exact shared artifacts/manifests that produced them.
Earlier engineering reports are retained in `archive/legacy_grpo/reports`.
