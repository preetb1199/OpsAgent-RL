# OpsAgent-RL v1.0 — Mathematical Primitives

- **Exact GRPO (`k3` KL):** Preserves $\beta D_{\text{KL}}^{k_3}(\pi_\theta \| \pi_{\text{ref}})$ even when all $G$ rollouts in a group receive identical scalar rewards ($\mathrm{Var}(r) = 0$).
- **Common Random Numbers (CRN):** Couples paired policy evaluations $\pi_A, \pi_B$ on identical exogenous arrival/disruption streams $\omega_i$, reducing estimator variance $\mathrm{Var}(\hat{\Delta}) = \mathrm{Var}(R_A) + \mathrm{Var}(R_B) - 2\mathrm{Cov}(R_A, R_B)$.
- **Off-Policy Evaluation:** Implements exact step-wise and trajectory-wise IS, WIS, PDIS, WPDIS, Direct Method (DM), Doubly Robust (DR), and Effective Sample Size (ESS).
