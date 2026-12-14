import pytest

from engine import cube

SEXY = ["R", "U", "R'", "U'"]


def idx(pos, normal):
    return cube._STICKER_INDEX[(pos, normal)]


@pytest.mark.parametrize("move", cube.MOVES)
def test_move_then_inverse_returns_to_start(move):
    scrambled = cube.apply_moves(cube.SOLVED, ["R", "U", "F2", "D'", "L"])
    assert cube.apply(cube.apply(scrambled, move), cube.inverse(move)) == scrambled


@pytest.mark.parametrize("face", cube.FACES)
def test_four_quarter_turns_is_identity(face):
    state = cube.SOLVED
    for _ in range(4):
        state = cube.apply(state, face)
    assert state == cube.SOLVED


@pytest.mark.parametrize("face", cube.FACES)
def test_half_turn_twice_is_identity(face):
    assert cube.apply(cube.apply(cube.SOLVED, face + "2"), face + "2") == cube.SOLVED


@pytest.mark.parametrize("face", cube.FACES)
def test_clockwise_then_counter_clockwise_is_identity(face):
    assert cube.apply(cube.apply(cube.SOLVED, face), face + "'") == cube.SOLVED


def test_sexy_move_has_order_six():
    state = cube.SOLVED
    for _ in range(6):
        state = cube.apply_moves(state, SEXY)
    assert cube.is_solved(state)
    assert not cube.is_solved(cube.apply_moves(cube.SOLVED, SEXY * 3))


def test_scramble_then_inverse_solves():
    state, moves = cube.scramble(42, n=5)
    solve = [cube.inverse(m) for m in reversed(moves)]
    assert cube.is_solved(cube.apply_moves(state, solve))


def test_R_moves_front_stickers_up_to_U():
    # Clockwise R (seen from the right): the front-right-top sticker goes to U.
    state = cube.apply(cube.SOLVED, "R")
    assert state[idx((1, 1, 0), (0, 1, 0))] == "F"
    assert state[idx((1, 0, -1), (0, 0, -1))] == "U"  # U moves to B


def test_U_moves_front_stickers_to_left_and_right_to_front():
    # Clockwise U (seen from above): F -> L, R -> F.
    state = cube.apply(cube.SOLVED, "U")
    assert state[idx((0, 1, 1), (0, 0, 1))] == "R"
    assert state[idx((-1, 1, 0), (-1, 0, 0))] == "F"
    assert state[idx((-1, 0, 1), (-1, 0, 0))] == "L"  # middle layer untouched


def test_moves_are_a_permutation_of_stickers():
    state = cube.apply_moves(cube.SOLVED, ["F", "U'", "R2", "B", "D", "L'"])
    for face in cube.FACES:
        assert state.count(face) == 9


def test_scramble_is_reproducible_and_obeys_face_rule():
    a = cube.scramble(7, n=3)
    b = cube.scramble(7, n=3)
    assert a == b
    moves = a[1]
    faces = [m[0] for m in moves]
    assert all(x != y for x, y in zip(faces, faces[1:]))


def test_validate_state_and_move_reject_bad_input():
    with pytest.raises(ValueError):
        cube.validate_state("U" * 53)
    with pytest.raises(ValueError):
        cube.validate_state("X" * 54)
    with pytest.raises(ValueError):
        cube.validate_move("M")


def test_serialize_round_trip():
    state, _ = cube.scramble(3)
    assert cube.deserialize(cube.serialize(state)) == state


def test_layout_matches_the_standard_kociemba_strings():
    # Independent reference strings for one clockwise R and one clockwise U from solved.
    std_r = "UUFUUFUUF" "RRRRRRRRR" "FFDFFDFFD" "DDBDDBDDB" "LLLLLLLLL" "UBBUBBUBB"
    std_u = "UUUUUUUUU" "BBBRRRRRR" "RRRFFFFFF" "DDDDDDDDD" "FFFLLLLLL" "LLLBBBBBB"
    assert cube.apply(cube.SOLVED, "R") == std_r
    assert cube.apply(cube.SOLVED, "U") == std_u


def test_sticker_score():
    assert cube.sticker_score(cube.SOLVED) == 54
    assert cube.sticker_score(cube.apply(cube.SOLVED, "R")) < 54
    state, _ = cube.scramble(11, n=12)
    assert 6 <= cube.sticker_score(state) < 54  # the 6 centres always match
