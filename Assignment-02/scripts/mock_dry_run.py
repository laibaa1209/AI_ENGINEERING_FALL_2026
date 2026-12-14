"""MOCK dry run: every MOCK adapter plays the same start state, no network.

Usage: python scripts/mock_dry_run.py [seed]
Invalid outputs are counted and skipped (a wasted turn), never applied.
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine import cube, optimal  # noqa: E402
from models.mock import MockAdapter  # noqa: E402

MAX_STEPS = 20
ADAPTERS = {"mock-fast": 0.9, "mock-mid": 0.5, "mock-weak": 0.1}


async def play(model_id: str, skill: float, start: str, start_dist: int, seed: int) -> dict:
    adapter = MockAdapter(model_id, skill=skill, seed=seed, min_delay_s=0.0, max_delay_s=0.01)
    state, history = start, []
    stats = {"live_ms": [], "invalid": 0, "api_calls": 0}
    for _ in range(MAX_STEPS):
        if cube.is_solved(state):
            break
        result = await adapter.choose_move(state, history)
        stats["api_calls"] += int(result.api_call_made)
        stats["live_ms"].append(result.live_latency_ms)
        if not result.valid:
            stats["invalid"] += 1
            continue
        state = cube.apply(state, result.move)
        history.append(result.move)
    solved = cube.is_solved(state)
    return {
        "model": model_id, "solved": solved, "moves": history, "moves_count": len(history),
        "gap": optimal.optimality_gap(len(history), start_dist) if solved else None,
        "invalid": stats["invalid"], "api_calls": stats["api_calls"],
        "avg_live_ms": sum(stats["live_ms"]) / len(stats["live_ms"]) if stats["live_ms"] else None,
    }


async def main(seed: int) -> None:
    start, scramble = optimal.start_position(seed)
    dist = optimal.shortest_distance(start)
    print(f"seed={seed} scramble={scramble} start={start} shortest_distance={dist}")
    results = await asyncio.gather(*(play(m, s, start, dist, seed) for m, s in ADAPTERS.items()))
    for r in results:
        status = "SOLVED" if r["solved"] else "UNSOLVED"
        print(f"{r['model']:10s} {status:9s} moves={r['moves_count']:2d} "
              f"gap={r['gap']} invalid={r['invalid']} calls={r['api_calls']} "
              f"avg_live_ms={r['avg_live_ms'] and round(r['avg_live_ms'], 1)} "
              f"path={' '.join(r['moves'])}")


if __name__ == "__main__":
    asyncio.run(main(int(sys.argv[1]) if len(sys.argv) > 1 else 1))
