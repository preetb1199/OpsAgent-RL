"""Parse a model turn into a tool call, a final allocation, or an invalid turn.

Expected protocol (one JSON object per turn)::

    {"thought": "...", "tool": "get_cpt_status", "args": {}}
    {"thought": "...", "allocation": {"receive": 6, "stow": 9, "pick": 10, "pack": 11, "ship": 4}}

The parser tolerates surrounding prose / markdown fences and takes the first balanced
JSON object. It never evaluates model output.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ParsedTurn:
    kind: str  # "tool" | "final" | "invalid"
    thought: str = ""
    tool: str = ""
    args: dict = field(default_factory=dict)
    allocation: Any = None
    error: str = ""


def extract_first_json_object(text: str) -> str | None:
    """Return the first balanced ``{...}`` substring, respecting JSON strings/escapes."""
    start = text.find("{")
    while start != -1:
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start:i + 1]
                    try:
                        json.loads(candidate)
                        return candidate
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    return None


def parse_turn(text: str) -> ParsedTurn:
    blob = extract_first_json_object(text or "")
    if blob is None:
        return ParsedTurn(kind="invalid", error="no JSON object found")
    obj = json.loads(blob)
    if not isinstance(obj, dict):
        return ParsedTurn(kind="invalid", error="top-level JSON is not an object")
    thought = obj.get("thought", "")
    thought = thought if isinstance(thought, str) else json.dumps(thought)
    if "allocation" in obj:
        return ParsedTurn(kind="final", thought=thought, allocation=obj["allocation"])
    if isinstance(obj.get("final"), dict) and "allocation" in obj["final"]:
        return ParsedTurn(kind="final", thought=thought, allocation=obj["final"]["allocation"])
    if "tool" in obj:
        name = obj.get("tool")
        if not isinstance(name, str):
            return ParsedTurn(kind="invalid", thought=thought, error="tool name must be a string")
        args = obj.get("args", {})
        if args is None:
            args = {}
        if not isinstance(args, dict):
            return ParsedTurn(kind="invalid", thought=thought, error="args must be an object")
        return ParsedTurn(kind="tool", thought=thought, tool=name.strip(), args=args)
    return ParsedTurn(kind="invalid", thought=thought, error="object has neither 'tool' nor 'allocation'")
