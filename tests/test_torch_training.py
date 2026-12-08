"""Tests of the PyTorch training stack on a random tiny model (CPU, seconds)."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")

from opsagent.rl.chat import encode_with_assistant_mask, render  # noqa: E402
from opsagent.rl.losses import dpo_loss, group_advantages, grpo_loss, ipo_loss, sequence_logps  # noqa: E402
from opsagent.rl.trainer import (  # noqa: E402
    TrainConfig,
    collate,
    load_model,
    save_adapter,
    train_preference,
    train_sft,
)

MSGS = [{"role": "system", "content": "sys"}, {"role": "user", "content": "state"},
        {"role": "assistant", "content": '{"tool": "get_alerts"}'}, {"role": "user", "content": "TOOL_RESULT x"},
        {"role": "assistant", "content": '{"allocation": {"pick": 3}}'}]
CFG = TrainConfig(lr=5e-3, epochs=1, batch_size=2, grad_accum=1, lora_r=4, lora_alpha=8,
                  target_modules=["q_proj", "v_proj"], dtype="float32", log_every=1)


def test_dpo_ipo_and_advantage_math():
    z = torch.zeros(4)
    loss, st = dpo_loss(z, z, z, z, 0.1)
    assert torch.isclose(loss, torch.log(torch.tensor(2.0))) and st["reward_acc"] == 0.0
    loss, _ = dpo_loss(torch.full((2,), 5.0), z[:2], z[:2], z[:2], 1.0)
    assert loss < 0.01
    assert torch.isclose(ipo_loss(z, z, z, z, 0.5)[0], torch.tensor(1.0))
    a = group_advantages(torch.tensor([1.0, 3.0, 2.0, 2.0]), 2)
    assert torch.allclose(a[:2], torch.tensor([-1.0, 1.0]), atol=1e-3) and torch.all(a[2:] == 0)
    assert torch.allclose(group_advantages(torch.tensor([1.0, 3.0]), 2, scale=False), torch.tensor([-1.0, 1.0]))


def test_grpo_clipping_and_sign():
    lp = torch.zeros(1, 3, requires_grad=True)
    m = torch.ones(1, 3)
    loss, st = grpo_loss(lp, torch.zeros(1, 3), None, torch.tensor([1.0]), m, beta=0.0)
    loss.backward()
    assert loss.item() == pytest.approx(-1.0) and torch.all(lp.grad < 0)  # gradient ascent on positive advantage
    high = torch.full((1, 3), 1.0)  # ratio e ~ 2.7 > 1.2 -> clipped for positive advantage
    _, st = grpo_loss(high, torch.zeros(1, 3), torch.zeros(1, 3), torch.tensor([1.0]), m)
    assert st["clip_frac"] == 1.0 and st["kl"] > 0


def test_assistant_mask_covers_only_assistant(tiny_model_dir):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tiny_model_dir)
    ids, mask = encode_with_assistant_mask(tok, MSGS)
    assert len(ids) == len(mask)
    text = tok.decode([i for i, m in zip(ids, mask) if m])
    assert "get_alerts" in text and "allocation" in text and "TOOL_RESULT" not in text and "state" not in text
    assert tok.decode(ids).replace(" ", "") == render(tok, MSGS, False).replace(" ", "")


def test_sft_reduces_loss_and_lineage_roundtrip(tiny_model_dir, tmp_path):
    model, tok, parents = load_model(str(tiny_model_dir), None, trainable_lora=True, cfg=CFG)
    data = [encode_with_assistant_mask(tok, MSGS)] * 8
    cfg = TrainConfig(**{**CFG.__dict__, "epochs": 6})
    res = train_sft(model, tok, data, cfg, tmp_path / "sft", parents)
    assert res["final_loss"] < res["first_loss"]
    ids, attn, lm = collate([data[0]], tok.pad_token_id, next(model.parameters()).device.type)
    model.eval()
    with torch.no_grad():
        ref = sequence_logps(model, ids, attn, lm)
    child, tok2, parents2 = load_model(str(tiny_model_dir), str(tmp_path / "sft"), trainable_lora=True, cfg=CFG)
    assert parents2 and parents2[-1].endswith("sft")
    child.eval()
    with torch.no_grad():  # fresh LoRA is initialised to zero -> identical function to the merged parent
        out = sequence_logps(child, ids, attn, lm)
    assert torch.allclose(ref, out, atol=1e-4)
    save_adapter(child, tok2, tmp_path / "child", parents2)
    reloaded, _, _ = load_model(str(tiny_model_dir), str(tmp_path / "child"), cfg=CFG)
    reloaded.eval()
    with torch.no_grad():
        assert torch.allclose(sequence_logps(reloaded, ids, attn, lm), out, atol=1e-4)


def test_dpo_increases_margin(tiny_model_dir, tmp_path):
    model, tok, parents = load_model(str(tiny_model_dir), None, trainable_lora=True, cfg=CFG)
    chosen = MSGS
    rejected = MSGS[:-1] + [{"role": "assistant", "content": "garbage output"}]
    cfg = TrainConfig(**{**CFG.__dict__, "epochs": 8, "beta": 0.5})
    res = train_preference(model, tok, [{"chosen": chosen, "rejected": rejected}] * 4, cfg, tmp_path / "dpo", parents)
    assert res["final_reward_acc"] == 1.0 and res["final_margin"] > 0


def test_grpo_iteration_updates_parameters(tiny_model_dir, tmp_path):
    from opsagent.rl.trainer import train_grpo

    model, tok, parents = load_model(str(tiny_model_dir), None, trainable_lora=True, cfg=CFG)
    before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    cfg = TrainConfig(**{**CFG.__dict__, "iterations": 1, "states_per_iter": 2, "group_size": 3,
                         "max_new_tokens": 16, "exploration_mix": 0.8, "allow_off_policy": True, "save_every": 0})
    res = train_grpo(model, tok, cfg, {"tool_budget": 1, "max_new_tokens": 16}, {"n_rollouts": 1}, ["normal"], 4,
                     tmp_path / "grpo", parents)
    changed = any(not torch.equal(before[n], p) for n, p in model.named_parameters() if p.requires_grad)
    assert res["iterations"] == 1 and changed
