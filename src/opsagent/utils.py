"""Configuration, reproducibility and I/O helpers."""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import platform
import random
import subprocess
import sys
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import yaml

log = logging.getLogger("opsagent")


def setup_logging(level: str = "INFO", log_file: str | Path | None = None) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))
    logging.basicConfig(level=getattr(logging, level.upper(), logging.INFO),
                        format="%(asctime)s %(levelname)s %(name)s | %(message)s", handlers=handlers, force=True)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:  # pragma: no cover
        pass


SEED_BITS = 53  # fits exactly in a float64 / int64 and is accepted by numpy / python ``random``


def derive_seed(*parts: Any) -> int:
    """Collision-resistant seed from an ordered tuple of hashable parts (SHA-256, 53 bits).

    ``derive_seed(base_seed, "grpo", iteration)`` replaces the historical additive offsets
    (``seed + 17``, ``seed * 100_003 + it`` ...), which alias across stages (e.g. at
    ``seed=0`` the teacher data and GRPO iteration 0 used the very same episode seeds).
    Stable across processes and Python versions (does not use ``hash()``).
    """
    payload = "\x1f".join(f"{type(p).__name__}:{p!r}" for p in parts).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") >> (64 - SEED_BITS)


def stage_seed(base_seed: int, stage: str, index: int = 0) -> int:
    """Seed of ``stage`` (teacher_sft / rft / grpo / eval ...) at position ``index`` (round, iteration, ...)."""
    return derive_seed("stage", int(base_seed), str(stage), int(index))


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _coerce(value: str) -> Any:
    try:
        return yaml.safe_load(value)
    except yaml.YAMLError:
        return value


def apply_overrides(cfg: dict, overrides: Iterable[str]) -> dict:
    """Apply ``a.b.c=value`` overrides (values parsed as YAML)."""
    cfg = copy.deepcopy(cfg)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override must be key=value, got {item!r}")
        key, value = item.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = _coerce(value)
    return cfg


def load_config(path: str | Path, overrides: Iterable[str] = ()) -> dict:
    path = Path(path)
    raw = yaml.safe_load(path.read_text()) or {}
    base_name = raw.pop("extends", None)
    if base_name:
        base = load_config(path.parent / base_name)
        raw = deep_merge(base, raw)
    cfg = apply_overrides(raw, overrides)
    validate_config(cfg)
    return cfg


REQUIRED_KEYS = ("name", "seed", "sim", "eval")


def validate_config(cfg: dict) -> None:
    missing = [k for k in REQUIRED_KEYS if k not in cfg]
    if missing:
        raise ValueError(f"config missing required keys: {missing}")
    if int(cfg["sim"].get("horizon", 0)) < 3:
        raise ValueError("sim.horizon must be >= 3")
    for r in cfg["eval"].get("regimes", []):
        from opsagent.sim.scenarios import ID_REGIMES, OOD_REGIMES

        if r not in ID_REGIMES + OOD_REGIMES:
            raise ValueError(f"unknown regime {r!r}")


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:8]


def experiment_id(cfg: dict) -> str:
    return f"{cfg['name']}-{time.strftime('%Y%m%d-%H%M%S')}-{config_hash(cfg)}"


def git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return None


def environment_info() -> dict:
    info = {"python": sys.version.split()[0], "platform": platform.platform(), "git_commit": git_commit(),
            "numpy": np.__version__}
    for mod in ("torch", "transformers", "peft", "sklearn", "scipy", "openai"):
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "unknown")
        except ImportError:
            info[mod] = None
    try:
        import torch

        info["cuda"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return info


def write_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_json_default))


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text())


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, default=_json_default) + "\n")
            n += 1
    return n


def read_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def prepare_run_dir(cfg: dict, root: str | Path = "results", run_dir: str | Path | None = None) -> Path:
    out = Path(run_dir) if run_dir else Path(root) / experiment_id(cfg)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "config.resolved.json", cfg)
    write_json(out / "environment.json", environment_info())
    return out
