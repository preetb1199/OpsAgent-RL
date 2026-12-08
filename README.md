# OpsAgent-RL — Verifiable-Reward Post-Training Testbed for Tool-Using Agents

<p align="center">
  <strong>Pure-PyTorch LoRA SFT/RFT/DPO/IPO/GRPO testbed coupled to a Common Random Numbers fulfillment-center POMDP, 7 allow-listed JSON tools, continual-learning diagnostics, and off-policy evaluation.</strong>
</p>

<p align="center">
  <a href="https://github.com/preetb1199/OpsAgent-RL/actions"><img src="https://img.shields.io/badge/tests-69%20passing-167C80.svg" alt="Tests"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-3776AB.svg" alt="Python"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-167C80.svg" alt="MIT License"></a>
  <a href="https://www.preet-baxi.com/OpsAgent-RL/"><img src="https://img.shields.io/badge/release-v1.0.0-1B365D.svg" alt="v1.0.0"></a>
  <a href="https://www.preet-baxi.com/OpsAgent-RL/"><img src="https://img.shields.io/badge/project%20webpage-live-3B6EA5.svg" alt="Project Webpage"></a>
</p>

<p align="center">
  <a href="https://www.preet-baxi.com/OpsAgent-RL/">Project Webpage</a> &middot;
  <a href="docs/OPSAGENT_RESEARCH_OVERVIEW.pdf">1-Page Overview (PDF)</a> &middot;
  <a href="docs/MATHEMATICS.md">Mathematical Foundations</a> &middot;
  <a href="docs/ARCHITECTURE.md">Architecture</a> &middot;
  <a href="#offline-quick-start">Quick Start</a>
</p>

---

## Abstract

**OpsAgent-RL (`v1.0`)** is a self-contained, transparent, pure-PyTorch RL and post-training testbed engineered to verify preference optimization, verifiable-reward RL, and off-policy evaluation mechanics on tool-using agents without opaque black-box wrappers. All 10 verified Task 1 mathematical and reward-hacking defects have been patched and locked under `69/69` passing automated tests.

> **Release Scope Notice:** OpsAgent-RL `v1.0` is an audited open-source engineering and algorithmic testbed—**not** a peer-reviewed conference paper. It releases the deterministic fulfillment-center simulator, LoRA post-training trainers, and off-policy evaluation suite.

---

## Architecture & Audited Figures

All four figures below are deterministically regenerated offline (`$0.00` API) via `python3 scripts/regenerate_public_figures.py`:

### End-to-End Post-Training & POMDP Architecture
![OpsAgent-RL v1.0 Architecture](docs/figures/fig01_architecture_pipeline.png)
*([SVG](docs/figures/svg/fig01_architecture_pipeline.svg) · [PDF](docs/figures/pdf/fig01_architecture_pipeline.pdf))*

### Simulator Policy Headroom & Reward-Hacking Audit
![Simulator Headroom and Reward Audit](docs/figures/fig02_simulator_headroom_and_reward_audit.png)
*([SVG](docs/figures/svg/fig02_simulator_headroom_and_reward_audit.svg) · [PDF](docs/figures/pdf/fig02_simulator_headroom_and_reward_audit.pdf))*

### Additional Figures (Full Gallery on [Project Webpage](https://www.preet-baxi.com/OpsAgent-RL/))
- **Fig. 3 — `Qwen2.5-0.5B` Strict-vs-Lenient Diagnostic & Apple M3 MPS Memory Forensics:** [PNG](docs/figures/fig03_posttraining_stages_and_memory.png) · [SVG](docs/figures/svg/fig03_posttraining_stages_and_memory.svg) · [PDF](docs/figures/pdf/fig03_posttraining_stages_and_memory.pdf)
- **Fig. 4 — CRN Variance Reduction & 69-Test Audit Matrix:** [PNG](docs/figures/fig04_ope_and_continual_diagnostics.png) · [SVG](docs/figures/svg/fig04_ope_and_continual_diagnostics.svg) · [PDF](docs/figures/pdf/fig04_ope_and_continual_diagnostics.pdf)

---

## Offline Quick Start ($0.00)

```bash
git clone https://github.com/preetb1199/OpsAgent-RL.git
cd OpsAgent-RL
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

ruff check .
pytest -q                                     # 69/69 unit & math tests ($0.00)
python3 scripts/regenerate_public_figures.py  # Regenerate all 4 figures
```

## License

Released under the **MIT License** ([`LICENSE`](LICENSE)).
