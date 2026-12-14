"""Atomic JSON persistence shared by the budget and the cache."""

import json
import os
from pathlib import Path


class StorageCorrupt(RuntimeError):
    """A persistence file exists but cannot be parsed. Never silently reset it."""


def load_json(path: Path, default):
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise StorageCorrupt(f"{path} is corrupt; fix or move it by hand") from exc


def save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)
