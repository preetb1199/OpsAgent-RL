# Changelog — OpsAgent-RL

## v1.0.0 (2026-12) — Public Baseline Testbed Release
- Fixed 10 audited Task 1 defects (fail-closed `invalid_policy="zero"`, stateless fingerprinted `RandomPolicy`, disruption-onset timing, SHA-256 stage seeding, GRPO zero-variance KL retention, chunked hidden-state `token_logps`, summed IPO default, zero-diff-safe Wilcoxon, cross-fitted FQI/FQE).
- Added deterministic 300-DPI public figure suite (`scripts/regenerate_public_figures.py`), 1-page overview PDF, and GitHub Pages site.
- Verified `69/69` tests passing and `0` ruff lint errors.
