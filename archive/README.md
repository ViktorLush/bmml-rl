# Archived implementations — not active experiment entry points

* `legacy_grpo/`: first notebook-derived package, configurations, tests, stage
  notebooks and documentation, originally introduced at `5742616` / `3dedab4`.
  It uses a different seed, binary 5–9 reward, earlier networks and online D.
* `am_poc/`: exact source `mnist_distributional_rl.py`, original notebook,
  conditional configuration and original tests from scientific baseline commit
  `b1fcb0bfb685a65ece66840046bafdfb374c1c80`. Its successor `cda7dd5` only changes
  checkpoints/README, not the algorithm. Source SHA256 is recorded in the audit.

These are provenance artifacts, not maintained competing implementations. Production
imports, CLI and the active notebook use only `src/mnist_ft`. Pytest discovers only
`tests/`; archived source is loaded by numerical regression tests only. Pooled
categorical KL is intentionally archived because a strict per-requested-condition
interpretation has not been specified. Historical saved results remain in
`reports/historical` and archived notebooks. Do not mix them with the new protocol.
