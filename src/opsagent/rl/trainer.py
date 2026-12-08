"""LoRA post-training loops: SFT, rejection-sampling fine-tuning (RFT), DPO/IPO and GRPO.

Adapter lineage
---------------
Stages are chained (SFT -> DPO, SFT -> GRPO, RFT rounds). A child stage merges its
parent adapter(s) into the base weights and trains a fresh LoRA on top, so the frozen
reference policy for DPO/IPO/GRPO is simply the model with the adapter disabled
(``model.disable_adapter()``) — no second model copy in memory. Each saved adapter
directory contains ``lineage.json`` listing the parent adapters to merge, and
``load_model`` reconstructs the exact policy from it. Parents are stored both as absolute
paths (``parents``, informational / fallback) and relative to the adapter directory
(``parents_rel``, preferred when it exists), so a whole run directory can be moved or copied.

What "GRPO" means here
----------------------
``train_grpo`` is a ONE-STEP CONTEXTUAL BANDIT: each sample is a single decision hour at a state
drawn by a noisy heuristic (off-policy states), scored by a Monte-Carlo return with a heuristic
continuation. It is not multi-turn / sequential RL; the policy's own state distribution is never
visited. ("Multi-turn" only refers to the tool-call dialogue inside one hour's decision.)
"""
from __future__ import annotations

import json
import logging
import math
import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from opsagent.rl.chat import encode_with_assistant_mask
from opsagent.rl.losses import dpo_loss, group_advantages, grpo_loss, ipo_loss, sequence_logps, sft_loss, token_logps
from opsagent.utils import stage_seed

log = logging.getLogger(__name__)


@dataclass
class TrainConfig:
    lr: float = 1e-4
    epochs: int = 2
    batch_size: int = 4
    grad_accum: int = 4
    max_length: int = 2048
    warmup_ratio: float = 0.05
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    target_modules: list[str] = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj",
                                                               "gate_proj", "up_proj", "down_proj"])
    gradient_checkpointing: bool = False
    log_every: int = 10
    seed: int = 0
    dtype: str = "auto"
    # preference optimisation
    beta: float = 0.1
    pref_loss: str = "dpo"  # dpo | ipo
    # IPO: paper form uses SUMMED response log-probs (default). True = legacy length-averaged variant.
    ipo_length_average: bool = False
    # GRPO
    iterations: int = 100
    states_per_iter: int = 8
    group_size: int = 8
    temperature: float = 1.0
    clip_eps: float = 0.2
    kl_beta: float = 0.04
    # >= 2 is required for PPO clipping to ever be active: with 1 inner epoch old_logp == logp (ratio == 1)
    inner_epochs: int = 2
    loss_agg: str = "sequence"
    scale_rewards: bool = True
    micro_batch: int = 8
    max_new_tokens: int = 160
    save_every: int = 25
    # RFT
    rounds: int = 2
    accept_margin: float = 0.0
    # off-policy teacher mixing during sampling (smoke test / ablation only; 0 = pure on-policy). The mixed
    # scripted turns carry no importance weights, so GRPO with exploration_mix > 0 is biased off-policy
    # learning; train_grpo refuses it unless allow_off_policy is set explicitly.
    exploration_mix: float = 0.0
    allow_off_policy: bool = False

    @classmethod
    def from_dict(cls, d: dict | None) -> TrainConfig:
        d = dict(d or {})
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


# =============================================================================== model I/O
def _device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _dtype(name: str, device: str) -> torch.dtype:
    if name == "auto":
        if device == "cuda":
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.float32
    return {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[name]


def read_lineage(adapter_dir: str | Path) -> list[str]:
    """Parent adapters to merge (absolute paths). Prefers the relative entry when it exists on disk."""
    p = Path(adapter_dir) / "lineage.json"
    if not p.exists():
        return []
    d = json.loads(p.read_text())
    rel = d.get("parents_rel") or []
    out = []
    for i, absolute in enumerate(d.get("parents", [])):
        cand = (Path(adapter_dir) / rel[i]).resolve() if i < len(rel) else None
        out.append(str(cand) if cand is not None and cand.exists() else absolute)
    return out


def load_model(base: str, adapter: str | None = None, *, trainable_lora: bool = False,
               continue_adapter: bool = False, cfg: TrainConfig | None = None, device: str | None = None
               ) -> tuple[Any, Any, list[str]]:
    """Load base (+ merged parent chain) (+ adapter or fresh LoRA).

    Returns ``(model, tokenizer, parents)`` where ``parents`` is the merged chain that a
    newly trained adapter must record in its lineage.
    """
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = cfg or TrainConfig()
    device = device or _device()
    tok = AutoTokenizer.from_pretrained(base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(base, dtype=_dtype(cfg.dtype, device))
    parents: list[str] = []
    if adapter:
        chain = read_lineage(adapter)
        for p in chain:
            model = PeftModel.from_pretrained(model, p).merge_and_unload()
        parents = list(chain)
        if continue_adapter:
            model = PeftModel.from_pretrained(model, adapter, is_trainable=True)
        elif trainable_lora:
            model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
            parents.append(str(Path(adapter).resolve()))
        else:
            model = PeftModel.from_pretrained(model, adapter)
    if trainable_lora and not continue_adapter:
        model = get_peft_model(model, LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha,
                                                 lora_dropout=cfg.lora_dropout, target_modules=cfg.target_modules,
                                                 task_type="CAUSAL_LM"))
    if (trainable_lora or continue_adapter) and cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    model.to(device)
    return model, tok, parents


def save_adapter(model: Any, tok: Any, out_dir: str | Path, parents: list[str], meta: dict | None = None) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    rel = [os.path.relpath(Path(q).resolve(), out.resolve()) for q in parents]
    (out / "lineage.json").write_text(json.dumps({"parents": parents, "parents_rel": rel, "meta": meta or {}},
                                                 indent=2))
    return out


# =============================================================================== utilities
def collate(batch: list[tuple[list[int], list[int]]], pad_id: int, device: str
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    L = max(len(ids) for ids, _ in batch)
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    attn = torch.zeros((len(batch), L), dtype=torch.long)
    lm = torch.zeros((len(batch), L), dtype=torch.float32)
    for i, (a, m) in enumerate(batch):
        ids[i, : len(a)] = torch.tensor(a, dtype=torch.long)
        attn[i, : len(a)] = 1
        lm[i, : len(a)] = torch.tensor(m, dtype=torch.float32)
    return ids.to(device), attn.to(device), lm.to(device)


def _optimizer(model: Any, cfg: TrainConfig, total_steps: int):
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise RuntimeError("no trainable parameters")
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    warm = max(1, int(cfg.warmup_ratio * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warm:
            return (step + 1) / warm
        prog = (step - warm) / max(1, total_steps - warm)
        return max(0.0, 0.5 * (1 + math.cos(math.pi * min(1.0, prog))))

    return opt, torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda), params


class JsonlLogger:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(self.path, "a")

    def log(self, **kw: Any) -> None:
        kw["time"] = time.time()
        self.f.write(json.dumps(kw) + "\n")
        self.f.flush()

    def close(self) -> None:
        self.f.close()


# =============================================================================== SFT
def train_sft(model: Any, tok: Any, data: list[tuple[list[int], list[int]]], cfg: TrainConfig,
              out_dir: str | Path, parents: list[str], meta: dict | None = None) -> dict:
    if not data:
        raise ValueError("empty SFT dataset")
    device = next(model.parameters()).device.type
    rng = random.Random(cfg.seed)
    steps_per_epoch = math.ceil(len(data) / (cfg.batch_size * cfg.grad_accum))
    opt, sched, params = _optimizer(model, cfg, steps_per_epoch * cfg.epochs)
    logger = JsonlLogger(Path(out_dir) / "train_log.jsonl")
    model.train()
    step, losses = 0, []
    for epoch in range(cfg.epochs):
        order = list(range(len(data)))
        rng.shuffle(order)
        batches = [order[i:i + cfg.batch_size] for i in range(0, len(order), cfg.batch_size)]
        for bi, b in enumerate(batches):
            ids, attn, lm = collate([data[i] for i in b], tok.pad_token_id, device)
            loss = sft_loss(model, ids, attn, lm) / cfg.grad_accum
            loss.backward()
            losses.append(loss.item() * cfg.grad_accum)
            if (bi + 1) % cfg.grad_accum == 0 or bi == len(batches) - 1:
                torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % cfg.log_every == 0 or step == 1:
                    logger.log(stage="sft", epoch=epoch, step=step, loss=float(np.mean(losses[-cfg.grad_accum * 5:])),
                               lr=sched.get_last_lr()[0])
    logger.close()
    save_adapter(model, tok, out_dir, parents, {"stage": "sft", **(meta or {})})
    return {"final_loss": float(np.mean(losses[-max(1, len(losses) // 10):])), "first_loss": float(losses[0]),
            "steps": step, "n_examples": len(data)}


# =============================================================================== DPO / IPO
def _pair_tensors(tok: Any, pairs: list[dict], max_length: int):
    out = []
    for p in pairs:
        c = encode_with_assistant_mask(tok, p["chosen"], max_length)
        r = encode_with_assistant_mask(tok, p["rejected"], max_length)
        if sum(c[1]) and sum(r[1]):
            out.append((c, r))
    return out


def pref_uses_length_average(cfg: TrainConfig) -> bool:
    """Only the explicit legacy IPO variant uses length-averaged log-probs; DPO and paper-form IPO use sums."""
    return cfg.pref_loss == "ipo" and bool(cfg.ipo_length_average)


def train_preference(model: Any, tok: Any, pairs: list[dict], cfg: TrainConfig, out_dir: str | Path,
                     parents: list[str], meta: dict | None = None) -> dict:
    data = _pair_tensors(tok, pairs, cfg.max_length)
    if not data:
        raise ValueError("no usable preference pairs")
    device = next(model.parameters()).device.type
    avg = pref_uses_length_average(cfg)
    # reference log-probs (frozen policy = adapter disabled), computed once in eval mode
    model.eval()
    ref = []
    with torch.no_grad(), model.disable_adapter():
        for i in range(0, len(data), cfg.batch_size):
            chunk = data[i:i + cfg.batch_size]
            ic, ac, lc = collate([c for c, _ in chunk], tok.pad_token_id, device)
            ir, ar, lr_ = collate([r for _, r in chunk], tok.pad_token_id, device)
            ref += list(zip(sequence_logps(model, ic, ac, lc, avg).tolist(),
                            sequence_logps(model, ir, ar, lr_, avg).tolist()))
    rng = random.Random(cfg.seed)
    steps_per_epoch = math.ceil(len(data) / (cfg.batch_size * cfg.grad_accum))
    opt, sched, params = _optimizer(model, cfg, steps_per_epoch * cfg.epochs)
    logger = JsonlLogger(Path(out_dir) / "train_log.jsonl")
    loss_fn = ipo_loss if cfg.pref_loss == "ipo" else dpo_loss
    model.train()
    step, hist = 0, []
    for epoch in range(cfg.epochs):
        order = list(range(len(data)))
        rng.shuffle(order)
        batches = [order[i:i + cfg.batch_size] for i in range(0, len(order), cfg.batch_size)]
        for bi, b in enumerate(batches):
            ic, ac, lc = collate([data[i][0] for i in b], tok.pad_token_id, device)
            ir, ar, lr_ = collate([data[i][1] for i in b], tok.pad_token_id, device)
            pc = sequence_logps(model, ic, ac, lc, avg)
            pr = sequence_logps(model, ir, ar, lr_, avg)
            rc = torch.tensor([ref[i][0] for i in b], device=device, dtype=pc.dtype)
            rr = torch.tensor([ref[i][1] for i in b], device=device, dtype=pc.dtype)
            loss, st = loss_fn(pc, pr, rc, rr, cfg.beta)
            (loss / cfg.grad_accum).backward()
            hist.append({"loss": loss.item(), **st})
            if (bi + 1) % cfg.grad_accum == 0 or bi == len(batches) - 1:
                torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % cfg.log_every == 0 or step == 1:
                    recent = hist[-cfg.grad_accum * 5:]
                    logger.log(stage=cfg.pref_loss, epoch=epoch, step=step,
                               **{k: float(np.mean([h[k] for h in recent])) for k in recent[0]})
    logger.close()
    save_adapter(model, tok, out_dir, parents, {"stage": cfg.pref_loss, "beta": cfg.beta, **(meta or {})})
    tail = hist[-max(1, len(hist) // 10):]
    return {"n_pairs": len(data), "steps": step, **{f"final_{k}": float(np.mean([h[k] for h in tail]))
                                                   for k in tail[0]}}


# =============================================================================== GRPO
def grpo_update(model: Any, tok: Any, samples: list[tuple[tuple[list[int], list[int]], float]], cfg: TrainConfig,
                opt: Any, sched: Any, params: list, device: str) -> dict[str, list[float]]:
    """``cfg.inner_epochs`` full-batch clipped-surrogate steps on ``samples = [((ids, mask), advantage), ...]``.

    * Every sample is used, including zero-advantage ones (their KL gradient is real); the loss of a
      micro-batch is weighted by ``len(mb) / len(samples)`` so the total is the sample mean.
    * ``old_logp`` is frozen before the first step when ``inner_epochs > 1`` (otherwise ratio == 1 and
      clipping is inert); reference log-probs (adapter disabled) never change and are computed once.
    """
    stats: dict[str, list[float]] = {"loss": [], "kl": [], "clip_frac": [], "clip_binding_frac": [], "ratio_mean": []}
    if not samples:
        return stats
    mbs = [samples[i:i + cfg.micro_batch] for i in range(0, len(samples), cfg.micro_batch)]
    batches = [collate([x[0] for x in mb], tok.pad_token_id, device) for mb in mbs]
    advs = [torch.tensor([x[1] for x in mb], device=device, dtype=torch.float32) for mb in mbs]
    old: list[torch.Tensor | None] = [None] * len(mbs)
    ref: list[torch.Tensor | None] = [None] * len(mbs)
    model.eval()  # frozen quantities without dropout noise
    with torch.no_grad():
        if cfg.inner_epochs > 1:
            old = [token_logps(model, ids, attn, lm) for ids, attn, lm in batches]
        if cfg.kl_beta > 0:
            with model.disable_adapter():
                ref = [token_logps(model, ids, attn, lm) for ids, attn, lm in batches]
    model.train()
    for _ in range(cfg.inner_epochs):
        opt.zero_grad(set_to_none=True)
        for j, (ids, attn, lm) in enumerate(batches):
            lp = token_logps(model, ids, attn, lm)
            old_lp = old[j] if old[j] is not None else lp.detach()
            loss, st = grpo_loss(lp, old_lp, ref[j], advs[j], lm[:, 1:], cfg.clip_eps, cfg.kl_beta, cfg.loss_agg)
            (loss * len(mbs[j]) / len(samples)).backward()
            stats["loss"].append(loss.item())
            for k in ("kl", "clip_frac", "clip_binding_frac", "ratio_mean"):
                stats[k].append(st[k])
        torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
        opt.step()
        sched.step()
    return stats


def train_grpo(model: Any, tok: Any, cfg: TrainConfig, agent_cfg_dict: dict, scoring_dict: dict, regimes: list[str],
               horizon: int, out_dir: str | Path, parents: list[str], semantic: Any = None,
               meta: dict | None = None) -> dict:
    """GRPO on simulator-verified rewards -- a ONE-STEP CONTEXTUAL BANDIT, not multi-turn RL.

    Each iteration draws decision states from a noisy deadline-greedy heuristic (off-policy states),
    samples ``group_size`` tool-use dialogues per state from the current policy, scores each committed
    allocation with a CRN Monte-Carlo return (heuristic continuation), and applies group-normalised
    advantages with a PPO-clipped token surrogate and a k3 KL to the adapter-disabled reference.
    Later hours of an episode are never rolled out under the LLM policy, so no sequential credit
    assignment is learned. ``exploration_mix > 0`` splices scripted turns into the samples without
    importance weights (biased, off-policy) and therefore requires ``cfg.allow_off_policy``.
    """
    from opsagent.policies.agent import AgentConfig, AgentPolicy
    from opsagent.policies.llm_backends import HFBackend, maybe_mix
    from opsagent.rl.rollouts import ScoringConfig, group_stats, sample_groups, sample_states

    off_policy = cfg.exploration_mix > 0
    if off_policy and not cfg.allow_off_policy:
        raise ValueError("GRPO with exploration_mix > 0 injects scripted turns WITHOUT importance weights (biased "
                         "off-policy learning). Set train.grpo.allow_off_policy: true to enable it explicitly "
                         "(smoke tests / ablations only).")
    if off_policy:
        log.warning("GRPO exploration_mix=%.2f: samples are partly OFF-POLICY (no importance weights)",
                    cfg.exploration_mix)
    if cfg.inner_epochs < 2:
        log.warning("GRPO inner_epochs=%d: old_logp == logp, the PPO ratio is identically 1 and clipping is inert",
                    cfg.inner_epochs)

    device = next(model.parameters()).device.type
    backend = maybe_mix(HFBackend(model=model, tokenizer=tok, name="grpo_policy", batch_size=max(cfg.micro_batch, 8)),
                        cfg.exploration_mix, stage_seed(cfg.seed, "grpo_mix"))
    agent = AgentPolicy(backend, AgentConfig.from_dict(agent_cfg_dict), semantic=semantic)
    scoring = ScoringConfig.from_dict(scoring_dict)
    opt, sched, params = _optimizer(model, cfg, cfg.iterations * cfg.inner_epochs)
    logger = JsonlLogger(Path(out_dir) / "train_log.jsonl")
    history = []
    for it in range(cfg.iterations):
        t0 = time.time()
        states = sample_states(regimes, cfg.states_per_iter, horizon, base_seed=stage_seed(cfg.seed, "grpo", it))
        groups = sample_groups(agent, states, cfg.group_size, cfg.temperature, scoring, cfg.max_new_tokens,
                               state_offset=it * cfg.states_per_iter)
        rewards = torch.tensor(np.concatenate([g.rewards for g in groups]), dtype=torch.float32)
        adv = group_advantages(rewards, cfg.group_size, scale=cfg.scale_rewards)
        samples = []
        flat = [d for g in groups for d in g.decisions]
        for d, a in zip(flat, adv.tolist()):
            ids, m = encode_with_assistant_mask(tok, d.messages, cfg.max_length)
            if sum(m):  # a sample with no assistant tokens carries neither policy-gradient nor KL signal
                samples.append(((ids, m), a))  # zero-advantage samples are kept: their KL term still has a gradient
        st = group_stats(groups)
        step_stats = grpo_update(model, tok, samples, cfg, opt, sched, params, device)
        rec = {"stage": "grpo", "iteration": it, "n_train_samples": len(samples),
               "n_zero_adv_samples": int(sum(1 for x in samples if abs(x[1]) < 1e-6)), "inner_epochs": cfg.inner_epochs,
               "clip_active": cfg.inner_epochs > 1, "off_policy": off_policy, "seconds": time.time() - t0,
               **st, **{k: float(np.mean(v)) if v else 0.0 for k, v in step_stats.items()}}
        history.append(rec)
        logger.log(**rec)
        if it % cfg.log_every == 0:
            log.info("GRPO it=%d reward=%.3f valid=%.2f adv_vs_base=%.1f kl=%.4f clip=%.3f", it, st["reward_mean"],
                     st["valid_rate"], st["adv_over_base_mean"], rec["kl"], rec["clip_frac"])
        if cfg.save_every and (it + 1) % cfg.save_every == 0 and it + 1 < cfg.iterations:
            save_adapter(model, tok, Path(out_dir) / f"checkpoint-{it + 1}", parents, {"stage": "grpo", "iter": it + 1})
    logger.close()
    save_adapter(model, tok, out_dir, parents, {"stage": "grpo", "formulation": "one_step_contextual_bandit",
                                                "off_policy": off_policy, **(meta or {})})
    first = history[: max(1, len(history) // 5)]
    last = history[-max(1, len(history) // 5):]
    return {"iterations": cfg.iterations, "formulation": "one_step_contextual_bandit", "off_policy": off_policy,
            "clip_frac_mean": float(np.mean([h["clip_frac"] for h in history])) if history else 0.0,
            "reward_first": float(np.mean([h["reward_mean"] for h in first])),
            "reward_last": float(np.mean([h["reward_mean"] for h in last])),
            "valid_first": float(np.mean([h["valid_rate"] for h in first])),
            "valid_last": float(np.mean([h["valid_rate"] for h in last]))}


# =============================================================================== RFT
def train_rft(base: str, init_adapter: str | None, cfg: TrainConfig, agent_cfg_dict: dict, scoring_dict: dict,
              regimes: list[str], horizon: int, out_dir: str | Path, n_states: int, semantic: Any = None) -> dict:
    """Iterated rejection-sampling fine-tuning (expert iteration) with simulator-verified acceptance."""
    from opsagent.policies.agent import AgentConfig, AgentPolicy
    from opsagent.policies.llm_backends import HFBackend
    from opsagent.rl.data import rejection_sample, tokenize_sft
    from opsagent.rl.rollouts import ScoringConfig, sample_states
    from opsagent.utils import write_jsonl

    current = init_adapter
    accepted: list[dict] = []
    summary = []
    for rnd in range(cfg.rounds):
        model, tok, _ = load_model(base, current, cfg=cfg)
        from opsagent.policies.llm_backends import maybe_mix

        agent = AgentPolicy(maybe_mix(HFBackend(model=model, tokenizer=tok, name=f"rft_round{rnd}"),
                                      cfg.exploration_mix, stage_seed(cfg.seed, "rft_mix", rnd)),
                            AgentConfig.from_dict(agent_cfg_dict), semantic=semantic)
        states = sample_states(regimes, n_states, horizon, base_seed=stage_seed(cfg.seed, "rft", rnd))
        kept, _, stats = rejection_sample(agent, states, cfg.group_size, cfg.temperature,
                                          ScoringConfig.from_dict(scoring_dict), cfg.accept_margin, cfg.max_new_tokens)
        accepted += kept
        write_jsonl(Path(out_dir) / f"round{rnd}_accepted.jsonl", kept)
        del model, agent
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        log.info("RFT round %d: accepted %d/%d", rnd, stats["accepted"], stats["states"])
        if not kept:
            summary.append({"round": rnd, **stats, "trained": False})
            continue
        model, tok, parents = load_model(base, current, trainable_lora=True, cfg=cfg)
        data = tokenize_sft(tok, kept, cfg.max_length)
        rdir = Path(out_dir) / f"round{rnd}"
        res = train_sft(model, tok, data, cfg, rdir, parents, {"stage": "rft", "round": rnd})
        current = str(rdir.resolve())
        summary.append({"round": rnd, **stats, **res, "trained": True})
        del model
    final = Path(out_dir) / "final_adapter.txt"
    cur = Path(current).resolve() if current else None
    inside = cur is not None and Path(out_dir).resolve() in cur.parents
    final.write_text("" if cur is None else (cur.relative_to(Path(out_dir).resolve()).as_posix() if inside else str(cur)))
    return {"rounds": summary, "final_adapter": current, "total_accepted": len(accepted)}
