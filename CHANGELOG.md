# Changelog

All notable changes to PII Detector (model weights, evaluation code and documentation) are listed here. Versions follow [Semantic Versioning](https://semver.org/).

## 1.0.0 documentation update — 2026-12-13 (weights unchanged)

### Added
- Precision and recall in `evaluate.py` output and in the README benchmark tables (numbers already in `results.json`).
- Benchmarks split by training overlap: outside the training data (ai4privacy), shared training data (Nemotron-PII), in-domain for this model (Gretel sets, held-out business test).
- `examples/redact_csv.py` (run the model over your own CSV) and `examples/hybrid_redact.py` (model + checksum patterns for cards and IBANs).
- Data and licenses table, requirements with the SHA-256 of the weights, issue forms for missed PII and false positives.

## [1.0.0] — 2026-12-13

### Added
- First public release: DeBERTa-v3-xsmall token-classification model (70.7M parameters), 17 PII types, MIT license for code and weights.
- `evaluate.py` and `results.json` with scores of this model, Piiranha-v1 and OpenMed PII Small / Large on five test sets.
- Weights SHA-256: `4cf73959ced9f8a983202271a22cd7c8d1b77954fc90986082771d9ff8bf4491`.
- Zenodo DOI 10.5281/zenodo.25155040.
