# OpsAgent-RL v1.0 — System Architecture

1. **Fulfillment POMDP (`src/opsagent/`):** 5-queue hourly operations environment with exact Common Random Numbers (CRN) RNG streams and disruption-onset events (`normal`, `pack_outage`).
2. **Allow-Listed JSON Tool Layer:** 7 structured ReAct tools with fail-closed `invalid_policy="zero"` closing malformed-JSON reward hacking.
3. **Pure-PyTorch LoRA Trainers:** SFT (DART planner traces), RFT, DPO, summed IPO, and 1-step contextual-bandit GRPO with chunked hidden-state log-probabilities and active `k3` KL regularization on zero-variance groups.
4. **Statistical & Off-Policy Evaluation:** Clustered Wilson CIs, zero-diff-safe paired bootstrap/Wilcoxon, continual BWT/Forgetting, episode-level cross-fitted FQI/FQE, and IS/WIS/PDIS/WPDIS/DR/ESS estimators.
