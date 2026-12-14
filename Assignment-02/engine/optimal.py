"""Exact shortest distances for shallow states (half-turn metric).

BFS from the solved state to depth MAX_DEPTH. Because every move has an inverse
in MOVES, the distance from a state to solved equals the distance from solved to
that state, so one table answers both questions.
"""

import random
from functools import lru_cache

from . import cube

MAX_DEPTH = 3


@lru_cache(maxsize=1)
def _table() -> dict[str, tuple[int, tuple[str, ...]]]:
    """state -> (distance, moves that solve the state optimally)."""
    table: dict[str, tuple[int, tuple[str, ...]]] = {cube.SOLVED: (0, ())}
    # frontier maps state -> moves applied to solved to reach it.
    frontier: dict[str, tuple[str, ...]] = {cube.SOLVED: ()}
    for depth in range(1, MAX_DEPTH + 1):
        nxt: dict[str, tuple[str, ...]] = {}
        for state, path in frontier.items():
            for move in cube.MOVES:
                s = cube.apply(state, move)
                if s in table or s in nxt:
                    continue
                nxt[s] = path + (move,)
        for s, path in nxt.items():
            solving = tuple(cube.inverse(m) for m in reversed(path))
            table[s] = (depth, solving)
        frontier = nxt
    return table


def table_size_by_depth() -> dict[int, int]:
    counts: dict[int, int] = {}
    for dist, _ in _table().values():
        counts[dist] = counts.get(dist, 0) + 1
    return dict(sorted(counts.items()))


def shortest_distance(state: str) -> int | None:
    """Exact HTM distance if <= MAX_DEPTH, else None (not in the table)."""
    entry = _table().get(cube.validate_state(state))
    return None if entry is None else entry[0]


def solution(state: str) -> tuple[str, ...] | None:
    """One optimal solving sequence if the state is within MAX_DEPTH, else None."""
    entry = _table().get(cube.validate_state(state))
    return None if entry is None else entry[1]


def start_position(seed: int, distance: int = MAX_DEPTH, n: int = MAX_DEPTH,
                   max_attempts: int = 50) -> tuple[str, list[str]]:
    """Reproducible start state whose true shortest distance is exactly `distance`.

    Draws scrambles from one seeded RNG; the first one whose BFS distance matches
    is returned, so the same seed always gives the same puzzle.
    """
    if distance > MAX_DEPTH:
        raise ValueError("distance beyond the BFS table")
    rng = random.Random(seed)
    for _ in range(max_attempts):
        moves = cube.scramble_moves(rng, n)
        state = cube.apply_moves(cube.SOLVED, moves)
        if shortest_distance(state) == distance:
            return state, moves
    raise RuntimeError(f"no scramble at distance {distance} for seed {seed}")


def optimality_gap(model_moves: int, start_distance: int) -> int:
    """Extra moves over the optimum. Only meaningful for solved runs."""
    return model_moves - start_distance
