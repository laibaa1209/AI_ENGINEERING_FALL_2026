"""Persistent request budget for live OpenRouter calls.

Counters live in data/budget.json and are never reset by code. `reserve()` is
called BEFORE each network request: it checks the per-model and total caps and
increments the counters (and saves them) in one step, so a failed or timed-out
request still counts.
"""

import threading
from pathlib import Path

from .storage import load_json, save_json


class BudgetExceeded(RuntimeError):
    """Raised instead of making a request that would breach a cap."""


class BudgetGuard:
    def __init__(self, path: Path, caps: dict[str, int], total_cap: int):
        if total_cap <= 0 or any(v <= 0 for v in caps.values()):
            raise ValueError("caps must be positive")
        self.path = Path(path)
        self.caps = dict(caps)
        self.total_cap = total_cap
        self._lock = threading.Lock()
        state = load_json(self.path, {"total": 0, "per_model": {}})
        self._total = int(state["total"])
        self._per_model = {k: int(v) for k, v in state["per_model"].items()}

    def used(self, model_id: str) -> int:
        return self._per_model.get(model_id, 0)

    def remaining(self, model_id: str) -> int:
        return min(self.caps.get(model_id, 0) - self.used(model_id),
                   self.total_cap - self._total)

    @property
    def total_used(self) -> int:
        return self._total

    @property
    def total_remaining(self) -> int:
        return self.total_cap - self._total

    def reserve(self, model_id: str) -> None:
        with self._lock:
            if model_id not in self.caps:
                raise BudgetExceeded(f"no budget cap configured for {model_id}")
            if self.used(model_id) >= self.caps[model_id]:
                raise BudgetExceeded(
                    f"{model_id} reached its cap of {self.caps[model_id]} requests")
            if self._total >= self.total_cap:
                raise BudgetExceeded(f"total cap of {self.total_cap} requests reached")
            self._per_model[model_id] = self.used(model_id) + 1
            self._total += 1
            save_json(self.path, {"total": self._total, "per_model": self._per_model})
