"""Persistent response cache for OpenRouter calls (data/cache.json).

Key = sha256(model_id + canonical JSON of {state, recent_moves, options}).
Every response that arrived is stored, valid or invalid, so a replay never re-spends budget.
Transport errors and timeouts (no response) are not stored.
The file is never cleared by code.
"""

import hashlib
import json
from pathlib import Path

from engine.cube import MOVES

from .storage import load_json, save_json


def cache_key(model_id: str, state: str, recent_moves: list[str], variant: str = "") -> str:
    """`variant` names the request configuration (e.g. token limits). Empty keeps old keys valid."""
    canonical = json.dumps(
        {"state": state, "recent_moves": list(recent_moves), "options": list(MOVES)},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256((model_id + variant + canonical).encode("utf-8")).hexdigest()


class ResponseCache:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._data: dict[str, dict] = load_json(self.path, {})

    def __len__(self) -> int:
        return len(self._data)

    def get(self, key: str) -> dict | None:
        return self._data.get(key)

    def put(self, key: str, value: dict) -> None:
        self._data[key] = value
        save_json(self.path, self._data)
