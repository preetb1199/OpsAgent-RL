"""Chat rendering shared by inference and training.

Training on multi-turn tool-use traces requires that only assistant tokens contribute to
the loss (tool observations and prompts are masked). ``encode_with_assistant_mask``
builds token ids and a 0/1 mask by rendering successive conversation prefixes with the
model's chat template and labelling only the assistant segments. Tokenizers without a
chat template (e.g. the tiny smoke-test model) use a simple fallback template.
"""
from __future__ import annotations

from typing import Any

FALLBACK_ROLES = {"system": "<|system|>", "user": "<|user|>", "assistant": "<|assistant|>"}


def has_chat_template(tokenizer: Any) -> bool:
    return bool(getattr(tokenizer, "chat_template", None))


def _fallback_render(tokenizer: Any, messages: list[dict], add_generation_prompt: bool) -> str:
    eos = tokenizer.eos_token or ""
    parts = []
    for m in messages:
        tag = FALLBACK_ROLES.get(m["role"], "<|user|>")
        end = eos if m["role"] == "assistant" else ""
        parts.append(f"{tag}\n{m['content']}{end}\n")
    if add_generation_prompt:
        parts.append(f"{FALLBACK_ROLES['assistant']}\n")
    return "".join(parts)


def render(tokenizer: Any, messages: list[dict], add_generation_prompt: bool) -> str:
    msgs = [{"role": m["role"], "content": m["content"]} for m in messages]
    if has_chat_template(tokenizer):
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_generation_prompt)
    return _fallback_render(tokenizer, msgs, add_generation_prompt)


def _ids(tokenizer: Any, text: str) -> list[int]:
    return list(tokenizer(text, add_special_tokens=False)["input_ids"])


def encode_with_assistant_mask(tokenizer: Any, messages: list[dict], max_length: int | None = None
                               ) -> tuple[list[int], list[int]]:
    """Token ids and a mask that is 1 exactly on assistant-message tokens (incl. end-of-turn)."""
    ids: list[int] = []
    mask: list[int] = []
    prev_text = ""
    for i, m in enumerate(messages):
        is_asst = m["role"] == "assistant"
        if is_asst and i == 0:
            raise ValueError("conversation must start with a system or user message")
        full = render(tokenizer, messages[: i + 1], add_generation_prompt=False)
        if is_asst:
            prefix = render(tokenizer, messages[:i], add_generation_prompt=True)
            if not prefix.startswith(prev_text) or not full.startswith(prefix):
                return _encode_last_assistant_only(tokenizer, messages, max_length)
            gen_prompt = prefix[len(prev_text):]
            body = full[len(prefix):]
            a = _ids(tokenizer, gen_prompt)
            b = _ids(tokenizer, body)
            ids += a + b
            mask += [0] * len(a) + [1] * len(b)
        else:
            if not full.startswith(prev_text):
                return _encode_last_assistant_only(tokenizer, messages, max_length)
            seg = _ids(tokenizer, full[len(prev_text):])
            ids += seg
            mask += [0] * len(seg)
        prev_text = full
    if max_length is not None and len(ids) > max_length:
        ids, mask = ids[-max_length:], mask[-max_length:]
    return ids, mask


def _encode_last_assistant_only(tokenizer: Any, messages: list[dict], max_length: int | None
                                ) -> tuple[list[int], list[int]]:
    last = max(i for i, m in enumerate(messages) if m["role"] == "assistant")
    prompt = render(tokenizer, messages[:last], add_generation_prompt=True)
    full = render(tokenizer, messages[: last + 1], add_generation_prompt=False)
    a = _ids(tokenizer, prompt)
    b = _ids(tokenizer, full[len(prompt):]) if full.startswith(prompt) else _ids(tokenizer, messages[last]["content"])
    ids, mask = a + b, [0] * len(a) + [1] * len(b)
    if max_length is not None and len(ids) > max_length:
        ids, mask = ids[-max_length:], mask[-max_length:]
    return ids, mask
