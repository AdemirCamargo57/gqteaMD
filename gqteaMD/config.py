"""TOML configuration loading (and writing) helpers."""

from __future__ import annotations

import json
import math
import re
import tomllib
from pathlib import Path

BARE_KEY = re.compile(r"^[A-Za-z0-9_-]+$")


def config_bool(value: object) -> bool:
    """Parse booleans from TOML-native bools or simple string values."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "on"}:
            return True
        if normalized in {"false", "0", "no", "off"}:
            return False
    return bool(value)



def load_config(path: str | Path) -> dict:
    """Load a TOML configuration file into a plain dictionary."""
    with Path(path).open("rb") as handle:
        return tomllib.load(handle)


def dump_config(config: dict) -> str:
    """Write a configuration dictionary as TOML text that ``load_config`` reads back unchanged.

    Handles what gqteaMD inputs contain: tables and nested tables, strings, booleans, integers,
    floats, and arrays of these or of inline tables (for example UFF or constraint ``bonds``).
    Python's standard library reads TOML but cannot write it.
    """
    lines: list[str] = []
    _write_table(lines, [], config)
    return "\n".join(lines).strip("\n") + "\n"


def _write_table(lines: list[str], path: list[str], table: dict) -> None:
    scalars = {k: v for k, v in table.items() if not isinstance(v, dict)}
    tables = {k: v for k, v in table.items() if isinstance(v, dict)}
    if path and (scalars or not tables):
        lines.extend(["", "[" + ".".join(_key(part) for part in path) + "]"])
    for key, value in scalars.items():
        lines.append(f"{_key(key)} = {_value(value)}")
    for key, value in tables.items():
        _write_table(lines, [*path, key], value)


def _key(key: str) -> str:
    return key if BARE_KEY.match(key) else json.dumps(key)


def _value(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value)  # a valid TOML basic string, escapes included
    if isinstance(value, list):
        return "[" + ", ".join(_value(item) for item in value) + "]"
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{_key(k)} = {_value(v)}" for k, v in value.items()) + " }"
    raise TypeError(f"Cannot write {type(value).__name__} values to TOML")
