"""Race runner: every contestant plays the same scrambled start state.

Every loop is bounded: `for step in range(move_limit)` per trial, plus a wall-clock
limit around the whole trial. Invalid outputs are wasted turns (they use a step).
The speed multiplier is a UI-only concern and does not appear here.
"""

import asyncio
import logging
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Awaitable, Callable

from config import TRIAL_TIME_LIMIT_S
from engine import cube, optimal
from lineup import DECISION, Contestant
from models.budget import BudgetExceeded
from results import append_results

log = logging.getLogger("rubik.runner")
Emit = Callable[[dict], Awaitable[None]]


@dataclass
class TrialResult:
    run_id: str
    mode: str
    seed: int
    model: str
    kind: str
    start: str
    shortest_distance: int
    status: str = "NOT STARTED"
    solved: bool = False
    moves: list[str] = field(default_factory=list)
    move_count: int = 0
    optimality_gap: int | None = None
    invalid_outputs: int = 0
    api_calls: int = 0
    cache_hits: int = 0
    start_score: int = 0
    final_score: int = 0
    best_score: int = 0
    live_latencies_ms: list[float] = field(default_factory=list)
    wall_time_ms: float = 0.0
    total_cost_usd: float | None = None
    rank: int | None = None
    error: str | None = None


@dataclass
class _Clock:
    run_id: str
    t0: float
    emit: Emit

    async def send(self, kind: str, **fields) -> None:
        await self.emit({"type": kind, "run_id": self.run_id,
                         "t_ms": round((time.monotonic() - self.t0) * 1000), **fields})


async def run_trial(c: Contestant, res: TrialResult, clock: _Clock, time_limit_s: float) -> None:
    started = time.monotonic()
    state = res.start
    history: list[str] = []
    costs: list[float | None] = []
    thinking = "deciding" if c.kind == DECISION else "thinking"
    res.start_score = res.final_score = res.best_score = cube.sticker_score(state)

    async def play() -> None:
        nonlocal state
        for step in range(c.move_limit):
            if cube.is_solved(state):
                break
            await clock.send("status", model=c.model_id, status=thinking, step=step)
            result = await c.adapter.choose_move(state, list(history))
            res.api_calls += int(result.api_call_made)
            res.cache_hits += int(result.cache_hit)
            if result.api_call_made and result.live_latency_ms is not None:
                res.live_latencies_ms.append(result.live_latency_ms)
            costs.append(result.cost_usd)
            if not result.valid or result.move is None:
                res.invalid_outputs += 1
                await clock.send("invalid", model=c.model_id, step=step, error=result.error)
                continue
            state = cube.apply(state, result.move)
            history.append(result.move)
            res.final_score = cube.sticker_score(state)
            res.best_score = max(res.best_score, res.final_score)
            latency = result.live_latency_ms if result.live_latency_ms is not None \
                else result.cache_latency_ms
            await clock.send("move", model=c.model_id, step=step, move=result.move,
                             state=state, latency_ms=latency, cache_hit=result.cache_hit)

    try:
        await asyncio.wait_for(play(), time_limit_s)
    except asyncio.TimeoutError:
        res.status = "OUT OF TIME"
    except BudgetExceeded as exc:
        res.status, res.error = "BUDGET EXHAUSTED", str(exc)
    except Exception as exc:  # one model failing must not stop the race
        res.status, res.error = "ERROR", f"{type(exc).__name__}: {exc}"[:200]
        log.warning("model=%s trial_error %s", c.model_id, type(exc).__name__)
    else:
        res.status = "SOLVED" if cube.is_solved(state) else "RAN OUT OF MOVES"

    res.moves = history
    res.move_count = len(history)
    res.solved = res.status == "SOLVED"
    if res.solved:
        res.optimality_gap = optimal.optimality_gap(res.move_count, res.shortest_distance)
    known = [x for x in costs if x is not None]
    res.total_cost_usd = sum(known) if known else None
    res.wall_time_ms = (time.monotonic() - started) * 1000.0
    await clock.send("trial_done", model=c.model_id, result=asdict(res))


async def run_race(lineup: list[Contestant], *, seed: int, mode: str, emit: Emit,
                   results_path: Path, time_limit_s: float = TRIAL_TIME_LIMIT_S,
                   concurrent: bool = True, warm_up: bool = False,
                   run_id: str | None = None) -> list[TrialResult]:
    run_id = run_id or uuid.uuid4().hex[:8]
    start, scramble = optimal.start_position(seed)
    dist = optimal.shortest_distance(start)
    if warm_up:
        # One at a time (cloud free plans allow one model at once). Not timed, not counted.
        await emit({"type": "warmup", "run_id": run_id, "models": [c.model_id for c in lineup]})
        for c in lineup:
            try:
                await c.adapter.warm_up()
            except Exception as exc:  # a failed warm-up must not stop the race
                log.warning("model=%s warm_up_failed %s", c.model_id, type(exc).__name__)
    clock = _Clock(run_id, time.monotonic(), emit)
    await clock.send(
        "race_start", mode=mode, seed=seed, start=start, scramble=scramble,
        shortest_distance=dist,
        contestants=[{"model": c.model_id, "kind": c.kind, "move_limit": c.move_limit}
                     for c in lineup])
    results = [TrialResult(run_id, mode, seed, c.model_id, c.kind, start, dist) for c in lineup]
    try:
        if concurrent:
            await asyncio.gather(*(run_trial(c, r, clock, time_limit_s)
                                   for c, r in zip(lineup, results)))
        else:
            for c, r in zip(lineup, results):
                await run_trial(c, r, clock, time_limit_s)
    finally:
        for c in lineup:
            await c.adapter.aclose()
    ranked = sorted((r for r in results if r.solved), key=lambda r: r.wall_time_ms)
    for place, r in enumerate(ranked, 1):
        r.rank = place
    append_results(results_path, [asdict(r) for r in results])
    await clock.send("race_done", ranking=[r.model for r in ranked])
    return results
