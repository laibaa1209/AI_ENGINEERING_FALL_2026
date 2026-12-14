"""Who races in each mode. Adapters are built fresh for every race."""

from dataclasses import dataclass

from config import (
    CLAUDE_MODEL, CLAUDE_MOVE_LIMIT, DECISION_MODELS, MOVE_LIMIT, OLLAMA_MODELS, OLLAMA_THINK,
    Settings,
)
from models.base import MoveAdapter
from models.budget import BudgetGuard
from models.cache import ResponseCache
from models.mock import MockAdapter
from models.ollama import OllamaAdapter
from models.openrouter import ChatAdapter, DecisionsAdapter

DECISION = "DECISION MODEL"
LLM = "LLM"

MOCK_SKILL = {
    f"mock:{DECISION_MODELS[0]}": 0.85,
    f"mock:{DECISION_MODELS[1]}": 0.6,
    f"mock:{DECISION_MODELS[2]}": 0.35,
    f"mock:{CLAUDE_MODEL}": 0.7,
}


@dataclass
class Contestant:
    model_id: str
    kind: str
    move_limit: int
    adapter: MoveAdapter


def lineup_spec(mode: str) -> list[tuple[str, str, int]]:
    """(model id, kind, move limit) for each contestant. Claude is capped at 5 moves."""
    if mode == "mock":
        return [(f"mock:{m}", DECISION, MOVE_LIMIT) for m in DECISION_MODELS] + [
            (f"mock:{CLAUDE_MODEL}", LLM, CLAUDE_MOVE_LIMIT)]
    if mode == "ollama":
        return [(tag, kind, MOVE_LIMIT) for tag, kind in OLLAMA_MODELS.items()]
    if mode == "openrouter":
        return [(m, DECISION, MOVE_LIMIT) for m in DECISION_MODELS] + [
            (CLAUDE_MODEL, LLM, CLAUDE_MOVE_LIMIT)]
    raise ValueError(f"unknown mode {mode!r}")


def build_lineup(mode: str, *, seed: int, settings: Settings,
                 guard: BudgetGuard | None = None,
                 cache: ResponseCache | None = None) -> list[Contestant]:
    contestants = []
    for model_id, kind, limit in lineup_spec(mode):
        if mode == "mock":
            low, high = settings.mock_delay_s
            adapter: MoveAdapter = MockAdapter(model_id, skill=MOCK_SKILL[model_id], seed=seed,
                                               min_delay_s=low, max_delay_s=high)
        elif mode == "ollama":
            adapter = OllamaAdapter(model_id, base_url=settings.ollama_url,
                                    api_key=settings.ollama_api_key,
                                    think=OLLAMA_THINK.get(model_id))
        else:
            cls = ChatAdapter if kind == LLM else DecisionsAdapter
            adapter = cls(model_id, api_key=settings.openrouter_api_key, guard=guard,
                          cache=cache, live_enabled=settings.live_openrouter)
        contestants.append(Contestant(model_id, kind, limit, adapter))
    return contestants
