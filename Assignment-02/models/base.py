"""Common adapter interface, the shared prompt, and output validation.

Every adapter gets the same state text, the same 18 move definitions and the
same recent-move history (last MOVE_HISTORY_N moves). Output is validated
strictly: anything outside the 18 moves is an invalid output, never fixed up.
"""

import json
import re
from abc import ABC, abstractmethod

from pydantic import BaseModel

from config import MOVE_HISTORY_N
from engine.cube import MOVES, MOVE_SET, validate_state

FACE_NAME = {"U": "up", "R": "right", "F": "front", "D": "down", "L": "left", "B": "back"}


def describe_move(move: str) -> str:
    face = FACE_NAME[move[0]]
    if move.endswith("2"):
        return f"turn the {face} face 180 degrees (half turn)"
    if move.endswith("'"):
        return f"turn the {face} face counter-clockwise (90 degrees)"
    return f"turn the {face} face clockwise (90 degrees)"


MOVE_DESCRIPTIONS = {m: describe_move(m) for m in MOVES}

SYSTEM_PROMPT = (
    "You are playing a Rubik's Cube race. The cube is a 54-character facelet string "
    "in URFDLB order: 9 stickers for each face U, R, F, D, L, B, each read left to right, "
    "top to bottom as seen from outside that face (the standard layout: U is drawn with "
    "its back edge at the top, D with its front edge at the top). Each letter is a sticker colour. "
    "The cube is solved when every face has a single letter. Metric: half-turn metric, "
    "each move counts as 1. Reply with exactly one move from the allowed list."
)


def build_user_prompt(state: str, recent_moves: list[str]) -> str:
    recent = ", ".join(recent_moves[-MOVE_HISTORY_N:]) or "none"
    lines = [
        f"State: {validate_state(state)}",
        f"Recent moves (oldest first): {recent}",
        "Allowed moves:",
    ]
    lines += [f"- {m}: {MOVE_DESCRIPTIONS[m]}" for m in MOVES]
    lines.append('Answer with JSON only: {"move": "<one allowed move>"}')
    return "\n".join(lines)


MOVE_SCHEMA = {
    "type": "object",
    "properties": {"move": {"type": "string", "enum": list(MOVES)}},
    "required": ["move"],
    "additionalProperties": False,
}

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)


def strip_thinking(text: str) -> str:
    """Keep only the final answer. An unclosed <think> block has no final answer."""
    cleaned = _THINK_BLOCK.sub("", text)
    if "<think>" in cleaned:
        return ""
    return cleaned.strip()


_CODE_FENCE = re.compile(r"^```[a-zA-Z]*\s*(.*?)\s*```$", re.DOTALL)


def extract_final_answer(text: str) -> str:
    """Final answer only: drop <think> blocks and one wrapping markdown code fence.

    The move itself is never edited; it must still be one of the 18 exact strings.
    """
    cleaned = strip_thinking(text)
    fenced = _CODE_FENCE.match(cleaned)
    return fenced.group(1) if fenced else cleaned


def parse_move_json(text: str) -> tuple[str | None, str | None]:
    """Return (move, error). Strict: the move must be one of the 18 exact strings."""
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None, "malformed_json"
    if not isinstance(data, dict):
        return None, "malformed_json"
    move = data.get("move")
    if not isinstance(move, str) or move not in MOVE_SET:
        return None, f"invalid_move:{move!r}"
    return move, None


class MoveResult(BaseModel):
    model_id: str
    move: str | None = None
    raw: str | None = None
    valid: bool = False
    error: str | None = None
    # Two separate timings: only live_latency_ms feeds the speed statistics.
    live_latency_ms: float | None = None
    cache_latency_ms: float | None = None
    cache_hit: bool = False
    api_call_made: bool = False
    cost_usd: float | None = None
    confidence: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None


class MoveAdapter(ABC):
    model_id: str

    @abstractmethod
    async def choose_move(self, state: str, recent_moves: list[str]) -> MoveResult:
        """Return one move for the state. Must never raise for bad model output."""

    async def warm_up(self) -> None:
        """Optional throwaway call so a cold start does not count against the model."""
        return None

    async def aclose(self) -> None:
        return None
