"""Training objectives implemented directly in PyTorch (no trainer-library magic).

All objectives operate on assistant-token masks so multi-turn tool-use traces are trained
only on the agent's own tokens.

* SFT: masked token-level cross-entropy.
* DPO (Rafailov et al., 2023): -log sigmoid(beta * [(pi_c - ref_c) - (pi_r - ref_r)]).
* IPO (Azar et al., 2023): (h - 1/(2 beta))^2 with h = [(pi_c - ref_c) - (pi_r - ref_r)] where pi / ref are
  *sums* of token log-probabilities over the response (paper form, the default). A length-averaged
  variant exists behind ``length_averaged=True`` / ``TrainConfig.ipo_length_average``: it changes the
  scale of h (per-token instead of per-sequence), so the 1/(2 beta) target means something different.
* GRPO (Shao et al., 2024): group-normalised advantages, PPO-clipped token surrogate, and the k3 KL
  estimator to a frozen reference. NOTE: as used in this repo the "episode" is a single decision hour
  at a heuristically sampled state, so this is a one-step contextual bandit, not sequential RL.

``token_logps`` never materialises ``[B, T, V]`` float32 log-probabilities: it runs the transformer
backbone, gathers hidden states at the supervised positions only and applies the LM head + cross
entropy in chunks under activation checkpointing for bounded memory overhead.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def _backbone_and_head(model: Any) -> tuple[Any, Any] | None:
    """(transformer backbone, plain ``nn.Linear`` LM head) or ``None`` when the fast path is unsafe."""
    m = model.get_base_model() if hasattr(model, "get_base_model") else model  # PeftModel -> CausalLM (LoRA inside)
    prefix = getattr(m, "base_model_prefix", None)
    backbone = getattr(m, prefix, None) if prefix else None
    head = m.get_output_embeddings() if hasattr(m, "get_output_embeddings") else None
    if backbone is None or head is None or type(head) is not torch.nn.Linear:
        return None  # e.g. a LoRA-wrapped lm_head: its delta would be silently dropped
    if getattr(getattr(m, "config", None), "final_logit_softcapping", None):
        return None
    return backbone, head


def _ce_chunk(h: torch.Tensor, t: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    return -F.cross_entropy(F.linear(h, weight, bias).float(), t, reduction="none")


def chunked_token_logps(hidden: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor, chunk: int = 256,
                        bias: torch.Tensor | None = None) -> torch.Tensor:
    """hidden [N, H], targets [N] -> log p(target) [N] (float32); at most ``chunk x V`` logits alive."""
    outs = []
    use_ckpt = torch.is_grad_enabled() and (hidden.requires_grad or weight.requires_grad)
    for i in range(0, hidden.shape[0], chunk):
        h, t = hidden[i:i + chunk], targets[i:i + chunk]
        outs.append(checkpoint(_ce_chunk, h, t, weight, bias, use_reentrant=False) if use_ckpt
                    else _ce_chunk(h, t, weight, bias))
    return torch.cat(outs) if outs else hidden.new_zeros(0, dtype=torch.float32)


def token_logps_full(model: Any, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Reference implementation (full-vocab float32 log_softmax). Memory hungry; kept for tests / fallback."""
    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits[:, :-1, :].float()
    targets = input_ids[:, 1:]
    return torch.gather(F.log_softmax(logits, dim=-1), 2, targets.unsqueeze(-1)).squeeze(-1)


def token_logps(model: Any, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                loss_mask: torch.Tensor | None = None, chunk: int = 256) -> torch.Tensor:
    """Per-token log p(x_t | x_<t); returned tensor is aligned with ``input_ids[:, 1:]``.

    With ``loss_mask`` only supervised positions are computed (others are exactly 0 and must be masked
    by the caller, as every loss here does); without it all non-padding positions are computed.
    Falls back to the full-vocab reference path for models whose head cannot be applied separately.
    """
    parts = _backbone_and_head(model)
    if parts is None:
        return token_logps_full(model, input_ids, attention_mask)
    backbone, head = parts
    sel = attention_mask[:, 1:].bool()
    if loss_mask is not None:
        sel = sel & loss_mask[:, 1:].bool()
    h = backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state[:, :-1]
    lp = chunked_token_logps(h[sel], head.weight, input_ids[:, 1:][sel], chunk, head.bias)
    return torch.zeros(sel.shape, dtype=torch.float32, device=h.device).masked_scatter(sel, lp)


def sequence_logps(model: Any, input_ids: torch.Tensor, attention_mask: torch.Tensor, loss_mask: torch.Tensor,
                   average: bool = False) -> torch.Tensor:
    lp = token_logps(model, input_ids, attention_mask, loss_mask)
    m = loss_mask[:, 1:].to(lp.dtype)
    s = (lp * m).sum(-1)
    if average:
        s = s / m.sum(-1).clamp(min=1.0)
    return s


def sft_loss(model: Any, input_ids: torch.Tensor, attention_mask: torch.Tensor, loss_mask: torch.Tensor
             ) -> torch.Tensor:
    lp = token_logps(model, input_ids, attention_mask, loss_mask)
    m = loss_mask[:, 1:].to(lp.dtype)
    return -(lp * m).sum() / m.sum().clamp(min=1.0)


def dpo_loss(pi_c: torch.Tensor, pi_r: torch.Tensor, ref_c: torch.Tensor, ref_r: torch.Tensor, beta: float
             ) -> tuple[torch.Tensor, dict]:
    logits = (pi_c - ref_c) - (pi_r - ref_r)
    loss = -F.logsigmoid(beta * logits).mean()
    with torch.no_grad():
        stats = {"reward_acc": (logits > 0).float().mean().item(), "margin": (beta * logits).mean().item(),
                 "chosen_reward": (beta * (pi_c - ref_c)).mean().item(),
                 "rejected_reward": (beta * (pi_r - ref_r)).mean().item()}
    return loss, stats


def ipo_loss(pi_c: torch.Tensor, pi_r: torch.Tensor, ref_c: torch.Tensor, ref_r: torch.Tensor, beta: float
             ) -> tuple[torch.Tensor, dict]:
    """IPO: mean (h - 1/(2 beta))^2, h = (pi_c - ref_c) - (pi_r - ref_r).

    Inputs are log-probabilities of the whole response: SUMS over tokens for the paper form (what
    ``train_preference`` feeds by default); length-averaged inputs only with ``ipo_length_average``.
    The optimum margin is exactly 1/(2 beta) in whatever unit the inputs are in.
    """
    h = (pi_c - ref_c) - (pi_r - ref_r)
    loss = ((h - 1.0 / (2.0 * beta)) ** 2).mean()
    with torch.no_grad():
        stats = {"reward_acc": (h > 0).float().mean().item(), "margin": h.mean().item()}
    return loss, stats


def group_advantages(rewards: torch.Tensor, group_size: int, scale: bool = True, eps: float = 1e-4) -> torch.Tensor:
    """GRPO advantages. ``rewards`` is flat with consecutive groups of ``group_size``.

    ``scale=False`` gives mean-centred advantages without std normalisation (Dr. GRPO).
    """
    r = rewards.view(-1, group_size)
    a = r - r.mean(dim=1, keepdim=True)
    if scale:
        a = a / (r.std(dim=1, keepdim=True, unbiased=False) + eps)
    return a.reshape(-1)


def grpo_loss(logp: torch.Tensor, old_logp: torch.Tensor, ref_logp: torch.Tensor | None, advantages: torch.Tensor,
              mask: torch.Tensor, clip_eps: float = 0.2, beta: float = 0.04, agg: str = "sequence"
              ) -> tuple[torch.Tensor, dict]:
    """Clipped-surrogate GRPO objective on token log-probs of shape [B, T-1].

    ``agg='sequence'``: mean over tokens within each sequence, then over sequences (GRPO);
    ``agg='token'``: mean over all valid tokens in the batch (DAPO-style).

    Samples with zero advantage are NOT special-cased: their surrogate term is zero but the KL
    term (and its gradient, once the policy has moved from the reference) still applies.
    ``ratio = exp(logp - old_logp)`` is identically 1 when ``old_logp`` is the detached current
    ``logp`` (single inner epoch), in which case clipping is inert and ``clip_frac`` is 0.
    """
    m = mask.to(logp.dtype)
    ratio = torch.exp(logp - old_logp)
    adv = advantages.unsqueeze(-1)
    surr = torch.minimum(ratio * adv, torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * adv)
    per_tok = -surr
    kl = torch.zeros_like(logp)
    if ref_logp is not None and beta > 0:
        d = ref_logp - logp
        kl = torch.exp(d) - d - 1.0
        per_tok = per_tok + beta * kl
    if agg == "token":
        loss = (per_tok * m).sum() / m.sum().clamp(min=1.0)
    else:
        loss = ((per_tok * m).sum(-1) / m.sum(-1).clamp(min=1.0)).mean()
    with torch.no_grad():
        denom = m.sum().clamp(min=1.0)
        outside = ((ratio - 1).abs() > clip_eps).to(logp.dtype)
        # clipping only changes the gradient where it is *binding*: A>0 & ratio>1+eps, or A<0 & ratio<1-eps
        binding = (((adv > 0) & (ratio > 1 + clip_eps)) | ((adv < 0) & (ratio < 1 - clip_eps))).to(logp.dtype)
        stats = {"kl": ((kl * m).sum() / denom).item(),
                 "clip_frac": ((outside * m).sum() / denom).item(),
                 "clip_binding_frac": ((binding * m).sum() / denom).item(),
                 "ratio_mean": ((ratio * m).sum() / denom).item()}
    return loss, stats
