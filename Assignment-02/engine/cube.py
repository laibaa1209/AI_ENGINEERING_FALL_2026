"""3x3 cube engine.

State: 54-character facelet string in URFDLB order. Each face has 9 stickers
(U, R, F, D, L, B in that order); each character is the colour letter of that
sticker. Solved = "U"*9 + "R"*9 + "F"*9 + "D"*9 + "L"*9 + "B"*9.

Metric: half-turn metric (HTM). 18 moves: X (clockwise), X' (counter-clockwise)
and X2 (half turn) for each face X in U R F D L B. Every move counts as 1.

Engine: stickers are tracked geometrically. A sticker is a (cubelet position,
outward normal) pair with coordinates in {-1, 0, 1}. A face turn rotates the 9
cubelets of one layer (and their stickers' normals) by 90 degrees, which gives a
facelet permutation. Those permutations are precomputed once at import.
"""

import json
import random

FACES = "URFDLB"
SOLVED = "".join(face * 9 for face in FACES)
MOVES = (
    "U", "U'", "U2",
    "R", "R'", "R2",
    "F", "F'", "F2",
    "D", "D'", "D2",
    "L", "L'", "L2",
    "B", "B'", "B2",
)
MOVE_SET = frozenset(MOVES)
FACE_NORMAL = {
    "U": (0, 1, 0),
    "R": (1, 0, 0),
    "F": (0, 0, 1),
    "D": (0, -1, 0),
    "L": (-1, 0, 0),
    "B": (0, 0, -1),
}

Vec = tuple[int, int, int]


def _cross(a: Vec, b: Vec) -> Vec:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _rotate_90(v: Vec, axis: Vec) -> Vec:
    """Right-hand 90 degree rotation of v about a unit axis (+axis direction)."""
    along = sum(x * y for x, y in zip(v, axis))
    return tuple(along * a + c for a, c in zip(axis, _cross(axis, v)))


# Standard (Kociemba) layout: each face is read left to right, top to bottom as seen from
# outside it. U is drawn with the back edge at the top, D with the front edge at the top.
_READING_ORDER = {
    "U": lambda p: (p[2], p[0]),
    "R": lambda p: (-p[1], -p[2]),
    "F": lambda p: (-p[1], p[0]),
    "D": lambda p: (-p[2], p[0]),
    "L": lambda p: (-p[1], p[2]),
    "B": lambda p: (-p[1], -p[0]),
}


def _build_sticker_index() -> dict[tuple[Vec, Vec], int]:
    index: dict[tuple[Vec, Vec], int] = {}
    for face_idx, face in enumerate(FACES):
        normal = FACE_NORMAL[face]
        axis = next(i for i in range(3) if normal[i])
        t1, t2 = [i for i in range(3) if i != axis]
        cells = []
        for a in (-1, 0, 1):
            for b in (-1, 0, 1):
                pos = [0, 0, 0]
                pos[axis] = normal[axis]
                pos[t1] = a
                pos[t2] = b
                cells.append(tuple(pos))
        cells.sort(key=_READING_ORDER[face])
        for k, pos in enumerate(cells):
            index[(pos, normal)] = face_idx * 9 + k
    return index


_STICKER_INDEX = _build_sticker_index()


def _clockwise_quarter_dest(face: str) -> list[int]:
    """dest[i] = where the sticker at facelet i goes after one clockwise quarter turn."""
    normal = FACE_NORMAL[face]
    axis = next(i for i in range(3) if normal[i])
    dest = list(range(54))
    for (pos, sticker_normal), i in _STICKER_INDEX.items():
        if pos[axis] != normal[axis]:
            continue
        # Clockwise seen from outside the face = -90 deg about its outward normal,
        # which is three +90 deg turns.
        for _ in range(3):
            pos = _rotate_90(pos, normal)
            sticker_normal = _rotate_90(sticker_normal, normal)
        dest[i] = _STICKER_INDEX[(pos, sticker_normal)]
    return dest


def _compose(dest: list[int], times: int) -> list[int]:
    result = list(range(54))
    for _ in range(times):
        result = [dest[j] for j in result]
    return result


def _build_move_tables() -> dict[str, list[int]]:
    tables: dict[str, list[int]] = {}
    for face in FACES:
        quarter = _clockwise_quarter_dest(face)
        tables[face] = _compose(quarter, 1)
        tables[face + "'"] = _compose(quarter, 3)
        tables[face + "2"] = _compose(quarter, 2)
    return tables


_MOVE_DEST = _build_move_tables()


def validate_state(state: str) -> str:
    if not isinstance(state, str) or len(state) != 54:
        raise ValueError("state must be a 54-character facelet string")
    if any(c not in FACES for c in state):
        raise ValueError("state may only contain the letters U R F D L B")
    for face in FACES:
        if state.count(face) != 9:
            raise ValueError(f"state must contain exactly 9 '{face}' stickers")
    return state


def validate_move(move: str) -> str:
    if move not in MOVE_SET:
        raise ValueError(f"unknown move: {move!r}")
    return move


def apply(state: str, move: str) -> str:
    """Return the state after one move. Pure function, no side effects."""
    dest = _MOVE_DEST[validate_move(move)]
    out = [""] * 54
    for i, colour in enumerate(state):
        out[dest[i]] = colour
    return "".join(out)


def apply_moves(state: str, moves: list[str] | tuple[str, ...]) -> str:
    for move in moves:
        state = apply(state, move)
    return state


def inverse(move: str) -> str:
    validate_move(move)
    face = move[0]
    if move.endswith("2"):
        return move
    if move.endswith("'"):
        return face
    return face + "'"


def is_solved(state: str) -> bool:
    return state == SOLVED


def sticker_score(state: str) -> int:
    """Stickers already in their solved position. The 6 centres always count, so the range
    is 6..54 and 54 means solved. A crude progress measure for runs that never finish."""
    return sum(a == b for a, b in zip(state, SOLVED))


def scramble_moves(rng: random.Random, n: int) -> list[str]:
    """Random n-move sequence: never the same face twice in a row, so no
    consecutive same-face moves and no cancelling adjacent pairs."""
    moves: list[str] = []
    prev_face: str | None = None
    for _ in range(n):
        face = rng.choice([f for f in FACES if f != prev_face])
        moves.append(face + rng.choice(["", "'", "2"]))
        prev_face = face
    return moves


def scramble(seed: int, n: int = 3) -> tuple[str, list[str]]:
    """Reproducible scramble from a seed. Returns (state, moves).

    The true distance is NOT checked here; see engine.optimal.start_position.
    """
    moves = scramble_moves(random.Random(seed), n)
    return apply_moves(SOLVED, moves), moves


def serialize(state: str) -> str:
    return json.dumps({"facelets": validate_state(state)})


def deserialize(text: str) -> str:
    return validate_state(json.loads(text)["facelets"])


def sticker_geometry() -> list[dict]:
    """Cubelet position and outward normal for each facelet index (used by the 3D view)."""
    by_index = {i: key for key, i in _STICKER_INDEX.items()}
    return [{"pos": list(by_index[i][0]), "normal": list(by_index[i][1])} for i in range(54)]
