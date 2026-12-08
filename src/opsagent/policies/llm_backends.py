"""Chat backends used by the agent.

* ``ScriptedBackend`` – programmatic teacher that emits protocol-conformant tool calls and
  reasoning text, and commits the action of a reference policy (rollout planner or a
  heuristic). Used to synthesise SFT trajectories and to run the pipeline without a GPU.
* ``HFBackend`` – local Hugging Face causal LM (+ optional LoRA adapter) with batched,
  left-padded generation and sequence log-likelihood scoring.
* ``OpenAIBackend`` – any OpenAI-compatible endpoint (OpenAI API or a vLLM server).
* ``build_tiny_model`` – random tiny Qwen2-architecture model + locally trained byte-level
  BPE tokenizer, so the full training stack can be smoke-tested offline on CPU.
"""
from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from opsagent.sim.actions import candidate_plans, deadline_greedy_plan
from opsagent.sim.fulfillment import OUTBOUND, PROCESSES, FulfillmentEnv

log = logging.getLogger(__name__)


class ChatBackend(Protocol):
    name: str

    def generate_batch(self, convs: list[list[dict]], *, temperature: float, max_new_tokens: int,
                       contexts: list[dict] | None = None) -> list[str]: ...


# =========================================================================== scripted teacher
class ScriptedBackend:
    """Deterministic-given-seed teacher that writes ReAct-style JSON turns.

    The action comes from ``action_fn(env)`` (e.g. rollout planner); with probability
    ``noise`` a random library candidate is committed instead (behaviour diversity).
    """

    def __init__(self, action_fn: Callable[[FulfillmentEnv], dict[str, int]] | None = None, noise: float = 0.0,
                 tool_prob: float = 0.9, seed: int = 0, name: str = "scripted"):
        self.action_fn = action_fn or deadline_greedy_plan
        self.noise = noise
        self.tool_prob = tool_prob
        self.rng = np.random.default_rng(seed)
        self.name = name

    @staticmethod
    def _n_assistant_turns(conv: list[dict]) -> int:
        return sum(1 for m in conv if m["role"] == "assistant")

    def _thought(self, env: FulfillmentEnv, alloc: dict[str, int]) -> str:
        status = env.cpt_status()
        parts = []
        if status:
            c = status[0]
            backlog = c["pick"] + c["pack"] + c["ship"]
            parts.append(f"Next CPT {c['cpt']} has {backlog} units outstanding with {c['hours_left']}h left")
        alerts = env.active_alerts()
        if alerts:
            parts.append(f"alert: {alerts[0]}")
        prev = env.prev_alloc
        moves = {p: alloc[p] - prev.get(p, 0) for p in PROCESSES if alloc[p] != prev.get(p, 0)}
        if moves:
            parts.append("adjusting " + ", ".join(f"{p} {d:+d}" for p, d in moves.items()))
        else:
            parts.append("keeping staffing stable to avoid move costs")
        out_share = sum(alloc[p] for p in OUTBOUND) / max(1, sum(alloc.values()))
        parts.append(f"outbound share {out_share:.0%}")
        return "; ".join(parts) + "."

    def _turn(self, conv: list[dict], ctx: dict) -> str:
        env: FulfillmentEnv = ctx["env"]
        allowed: set[str] = set(ctx.get("allowed", []))
        budget = int(ctx.get("tool_budget", 3))
        n = self._n_assistant_turns(conv[ctx.get("start", 0):])
        plan = []
        if "get_cpt_status" in allowed:
            plan.append(("get_cpt_status", {}, "Check outbound backlog by CPT before staffing."))
        if "get_alerts" in allowed and (env.active_alerts() or self.rng.random() < 0.5):
            plan.append(("get_alerts", {}, "Check for carrier or equipment alerts."))
        if "get_process_rates" in allowed and env.active_alerts() and any("rate" in a or "lines" in a
                                                                           for a in env.active_alerts()):
            plan.append(("get_process_rates", {}, "An outage may change process rates; verify them."))
        if "lookup_sop" in allowed and env.active_alerts():
            plan.append(("lookup_sop", {"query": env.active_alerts()[0]}, "Retrieve the SOP for this disruption."))
        plan = plan[:budget]
        if n < len(plan) and self.rng.random() < self.tool_prob:
            tool, args, why = plan[n]
            return json.dumps({"thought": why, "tool": tool, "args": args})
        if self.noise > 0 and self.rng.random() < self.noise:
            cands = candidate_plans(env, 8)
            alloc = cands[int(self.rng.integers(len(cands)))]
        else:
            alloc = self.action_fn(env)
        return json.dumps({"thought": self._thought(env, alloc), "allocation": alloc})

    def generate_batch(self, convs, *, temperature=0.0, max_new_tokens=256, contexts=None):
        if contexts is None:
            raise ValueError("ScriptedBackend requires per-conversation contexts with 'env'")
        outs = []
        for conv, ctx in zip(convs, contexts):
            task = ctx.get("task", "act")
            if task == "act":
                outs.append(self._turn(conv, ctx))
            elif task == "reflect":
                outs.append(ctx.get("fallback_text", "Protect the earliest CPT first."))
            else:
                outs.append(ctx.get("fallback_text", "{}"))
        return outs


class MixtureBackend:
    """Per-turn mixture of a primary (policy) backend and an exploration backend.

    With probability ``mix`` a turn is written by ``explorer`` (e.g. a noisy scripted teacher).
    This injects off-policy, protocol-valid samples. It exists for the offline smoke test
    (where a random tiny model never emits valid JSON, so RFT/DPO/GRPO would otherwise have
    no learning signal) and as an optional teacher-mixing ablation. Full runs use mix = 0.
    """

    def __init__(self, primary, explorer, mix: float, seed: int = 0):
        self.primary = primary
        self.explorer = explorer
        self.mix = float(mix)
        self.rng = np.random.default_rng(seed)
        self.name = f"{getattr(primary, 'name', 'policy')}+mix{mix:g}"

    def generate_batch(self, convs, *, temperature=0.7, max_new_tokens=256, contexts=None):
        use_exp = self.rng.random(len(convs)) < self.mix
        out = [""] * len(convs)
        pi = [i for i in range(len(convs)) if not use_exp[i]]
        ei = [i for i in range(len(convs)) if use_exp[i]]
        if pi:
            res = self.primary.generate_batch([convs[i] for i in pi], temperature=temperature,
                                              max_new_tokens=max_new_tokens,
                                              contexts=None if contexts is None else [contexts[i] for i in pi])
            for i, r in zip(pi, res):
                out[i] = r
        if ei:
            res = self.explorer.generate_batch([convs[i] for i in ei], temperature=temperature,
                                               max_new_tokens=max_new_tokens,
                                               contexts=None if contexts is None else [contexts[i] for i in ei])
            for i, r in zip(ei, res):
                out[i] = r
        return out


def maybe_mix(backend, mix: float, seed: int = 0):
    if not mix or mix <= 0:
        return backend
    return MixtureBackend(backend, ScriptedBackend(noise=0.5, seed=seed + 1, name="explorer"), mix, seed)


# =========================================================================== Hugging Face
def _torch():
    import torch

    return torch


class HFBackend:
    """Local causal LM with optional LoRA adapter; batched left-padded sampling."""

    def __init__(self, model_name_or_path: str | None = None, adapter: str | None = None, *, model: Any = None,
                 tokenizer: Any = None, device: str | None = None, dtype: str = "auto", name: str | None = None,
                 batch_size: int = 16):
        from opsagent.rl.trainer import _device

        self.device = device or (next(model.parameters()).device.type if model is not None else _device())
        if model is None:
            from opsagent.rl.trainer import TrainConfig, load_model

            model, tokenizer, _ = load_model(model_name_or_path, adapter, cfg=TrainConfig(dtype=dtype),
                                             device=self.device)
        self.model = model
        self.tok = tokenizer
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.name = name or (Path(adapter).name if adapter else str(model_name_or_path))
        self.batch_size = batch_size
        self.eos_ids = self._eos_ids()

    def _eos_ids(self) -> list[int]:
        ids = set()
        if self.tok.eos_token_id is not None:
            ids.add(int(self.tok.eos_token_id))
        for t in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>"):
            tid = self.tok.convert_tokens_to_ids(t) if t in self.tok.get_vocab() else None
            if tid is not None and tid != self.tok.unk_token_id:
                ids.add(int(tid))
        return sorted(ids)

    def generate_batch(self, convs, *, temperature=0.7, max_new_tokens=256, contexts=None):
        from opsagent.rl.chat import render

        torch = _torch()
        outs: list[str] = []
        self.model.eval()
        prev_side = self.tok.padding_side
        self.tok.padding_side = "left"
        try:
            for i in range(0, len(convs), self.batch_size):
                chunk = convs[i:i + self.batch_size]
                prompts = [render(self.tok, c, add_generation_prompt=True) for c in chunk]
                enc = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
                gen_kwargs = dict(max_new_tokens=max_new_tokens, pad_token_id=self.tok.pad_token_id,
                                  eos_token_id=self.eos_ids)
                if temperature > 0:
                    gen_kwargs.update(do_sample=True, temperature=temperature, top_p=1.0)
                else:
                    gen_kwargs.update(do_sample=False)
                with torch.no_grad():
                    out = self.model.generate(**enc, **gen_kwargs)
                new = out[:, enc["input_ids"].shape[1]:]
                outs += [self.tok.decode(row, skip_special_tokens=True) for row in new]
        finally:
            self.tok.padding_side = prev_side
        return outs

    def score_completions(self, conv: list[dict], completions: list[str]) -> np.ndarray:
        """Sum log-probability of each assistant completion given the conversation prefix."""
        from opsagent.rl.chat import encode_with_assistant_mask
        from opsagent.rl.losses import sequence_logps

        torch = _torch()
        batch = [encode_with_assistant_mask(self.tok, conv + [{"role": "assistant", "content": c}])
                 for c in completions]
        L = max(len(b[0]) for b in batch)
        pad = self.tok.pad_token_id
        ids = torch.full((len(batch), L), pad, dtype=torch.long)
        mask = torch.zeros((len(batch), L), dtype=torch.long)
        lmask = torch.zeros((len(batch), L), dtype=torch.float32)
        for j, (a, m) in enumerate(batch):
            ids[j, : len(a)] = torch.tensor(a)
            mask[j, : len(a)] = 1
            lmask[j, : len(a)] = torch.tensor(m, dtype=torch.float32)
        self.model.eval()
        with torch.no_grad():
            lp = sequence_logps(self.model, ids.to(self.device), mask.to(self.device), lmask.to(self.device))
        return lp.float().cpu().numpy()


# =========================================================================== OpenAI-compatible
class OpenAIBackend:  # pragma: no cover - requires network/credentials
    def __init__(self, model: str = "gpt-4o-mini", base_url: str | None = None, api_key_env: str = "OPENAI_API_KEY",
                 max_retries: int = 5, name: str | None = None, request_interval_s: float = 0.0):
        from openai import OpenAI

        key = os.environ.get(api_key_env) or ("EMPTY" if base_url else None)
        if key is None:
            raise RuntimeError(f"{api_key_env} not set (see .env.example)")
        self.client = OpenAI(api_key=key, base_url=base_url or os.environ.get("OPENAI_BASE_URL") or None)
        self.model = model
        self.max_retries = max_retries
        self.name = name or model
        self.interval = request_interval_s

    def _one(self, conv: list[dict], temperature: float, max_new_tokens: int) -> str:
        delay = 1.0
        for attempt in range(self.max_retries):
            try:
                r = self.client.chat.completions.create(model=self.model, messages=conv, temperature=temperature,
                                                        max_tokens=max_new_tokens)
                if self.interval:
                    time.sleep(self.interval)
                return r.choices[0].message.content or ""
            except Exception as exc:  # retry on rate limits / transient errors
                log.warning("API error (%s), retry %d", exc, attempt + 1)
                time.sleep(delay)
                delay = min(30.0, delay * 2)
        return ""

    def generate_batch(self, convs, *, temperature=0.7, max_new_tokens=256, contexts=None):
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=8) as ex:
            return list(ex.map(lambda c: self._one(c, temperature, max_new_tokens), convs))


# =========================================================================== tiny offline model
def build_tiny_model(out_dir: str | Path, corpus: list[str] | None = None, vocab_size: int = 512, hidden: int = 64,
                     layers: int = 2, seed: int = 0) -> Path:
    """Create (once) a tiny random Qwen2-architecture LM and BPE tokenizer for offline smoke tests."""
    out_dir = Path(out_dir)
    if (out_dir / "config.json").exists():
        return out_dir
    torch = _torch()
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(seed)
    if corpus is None:
        corpus = [json.dumps({"thought": "check", "tool": "get_cpt_status", "args": {}}),
                  json.dumps({"thought": "staff outbound", "allocation": {p: 8 for p in PROCESSES}}),
                  "receive stow pick pack ship CPT backlog headcount alerts forecast"]
    tk = Tokenizer(models.BPE(unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=["<pad>", "<unk>", "<eos>"],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tk.train_from_iterator(corpus * 20, trainer)
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>")
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=hidden, intermediate_size=hidden * 2,
                      num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=2,
                      max_position_embeddings=4096, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
                      bos_token_id=tok.eos_token_id, tie_word_embeddings=True)
    model = Qwen2ForCausalLM(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    return out_dir
