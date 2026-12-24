"""YAML configuration with dotted command-line overrides."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import yaml


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def _to_ns(obj: Any) -> Any:
    if isinstance(obj, dict):
        return SimpleNamespace(**{k: _to_ns(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_to_ns(v) for v in obj]
    return obj


def ns_to_dict(obj: Any) -> Any:
    """Inverse of the namespace conversion, for saving the exact config of a run."""
    if isinstance(obj, SimpleNamespace):
        return {k: ns_to_dict(v) for k, v in vars(obj).items()}
    if isinstance(obj, list):
        return [ns_to_dict(v) for v in obj]
    return obj


def parse_overrides(pairs: list[str] | None) -> dict:
    """Turn ["model.mode=url_only", "train.epochs=3"] into a nested dict (YAML-typed values)."""
    out: dict = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise ValueError(f"override must look like key.sub=value, got: {pair!r}")
        key, raw = pair.split("=", 1)
        node = out
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(raw)
    return out


def load_config(path: str | Path, overrides: dict | None = None) -> SimpleNamespace:
    with open(path, "r", encoding="utf-8") as fh:
        base = yaml.safe_load(fh) or {}
    return _to_ns(_merge(base, overrides or {}))
