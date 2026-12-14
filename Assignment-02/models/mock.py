"""MOCK adapter: no network. Plays the optimal move with probability `skill`,
otherwise a random move. Simulated latency is random but seeded."""

import asyncio
import json
import random
import time

from config import MOVE_HISTORY_N
from engine import optimal
from engine.cube import MOVES, validate_state

from .base import MoveAdapter, MoveResult


class MockAdapter(MoveAdapter):
    def __init__(self, model_id: str, *, skill: float = 0.6, seed: int = 0,
                 min_delay_s: float = 0.02, max_delay_s: float = 0.2):
        if not 0.0 <= skill <= 1.0:
            raise ValueError("skill must be in [0, 1]")
        self.model_id = model_id
        self.skill = skill
        self._rng = random.Random(f"{seed}:{model_id}")
        self._min_delay = min_delay_s
        self._max_delay = max_delay_s

    async def choose_move(self, state: str, recent_moves: list[str]) -> MoveResult:
        validate_state(state)
        start = time.perf_counter()
        await asyncio.sleep(self._rng.uniform(self._min_delay, self._max_delay))
        solving = optimal.solution(state)
        if solving and self._rng.random() < self.skill:
            move = solving[0]
        else:
            move = self._rng.choice(MOVES)
        return MoveResult(
            model_id=self.model_id, move=move, raw=json.dumps({"move": move}), valid=True,
            live_latency_ms=(time.perf_counter() - start) * 1000.0, cost_usd=0.0,
        )
