import pytest

from engine import cube, optimal


def test_bfs_layer_sizes_match_known_htm_counts():
    # Known half-turn-metric counts from the solved state: 1, 18, 243, 3240.
    assert optimal.table_size_by_depth() == {0: 1, 1: 18, 2: 243, 3: 3240}


@pytest.mark.parametrize("seed", range(1, 11))
def test_start_position_is_exactly_three_from_solved(seed):
    state, moves = optimal.start_position(seed)
    assert len(moves) == 3
    assert optimal.shortest_distance(state) == 3
    faces = [m[0] for m in moves]
    assert all(x != y for x, y in zip(faces, faces[1:]))


def test_start_position_is_reproducible():
    assert optimal.start_position(5) == optimal.start_position(5)


def test_stored_solution_actually_solves_and_is_optimal():
    state, _ = optimal.start_position(9)
    sol = optimal.solution(state)
    assert len(sol) == optimal.shortest_distance(state) == 3
    assert cube.is_solved(cube.apply_moves(state, sol))


def test_every_table_entry_solves_in_its_stated_distance():
    for state, (dist, sol) in optimal._table().items():
        assert len(sol) == dist
        assert cube.is_solved(cube.apply_moves(state, sol))


def test_distance_beyond_table_is_none():
    deep, _ = cube.scramble(1, n=6)
    if optimal.shortest_distance(deep) is None:
        assert optimal.solution(deep) is None


def test_optimality_gap():
    assert optimal.optimality_gap(5, 3) == 2
    assert optimal.optimality_gap(3, 3) == 0
