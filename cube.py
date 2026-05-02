"""Pocket cube (2x2) environment.

Sticker representation, move tables, and OP (orientation+permutation)
hashing are ported from MeepMoop/py222 (MIT licensed,
https://github.com/MeepMoop/py222) with the action space restricted to
the 6 quarter turns {U, U', R, R', F, F'} that leave the DLB corner
cubie fixed in place.

Conventions
-----------
- Faces are labelled U=0, R=1, F=2, D=3, L=4, B=5.
- A state is a length-24 int array of sticker colors. The solved cube is
  ``[0]*4 + [1]*4 + ... + [5]*4`` (four stickers per face, in face order).
- Stickers 14, 18, 23 (the three stickers on the DLB cubie) are constants
  under the 6 actions: this is what factors out whole-cube rotations and
  yields the canonical 3,674,160 reachable states.
- The canonical state ID lives in ``[0, 3_674_160)`` and is computed as
  ``perm_index * 729 + orient_index`` over the seven movable corners
  (DLB excluded). One orientation is determined by the
  sum-mod-3 constraint, so only six are stored.
"""

from __future__ import annotations

import numpy as np

NUM_STICKERS = 24
NUM_COLORS = 6
NUM_ACTIONS = 6
GODS_NUMBER = 14
NUM_STATES = 3_674_160

# Action labels in their canonical order. Index 0 is U, 1 is U', etc.
ACTIONS: tuple[str, ...] = ("U", "U'", "R", "R'", "F", "F'")
_INVERSE_INDEX = np.array([1, 0, 3, 2, 5, 4], dtype=np.int64)

# Sticker permutations for each action, shape (6, 24).
# Reading: ``new_state = old_state[MOVE_TABLE[a]]``.
# Source: py222 ``moveDefs`` rows 0, 1, 3, 4, 6, 7.
MOVE_TABLE = np.array(
    [
        [ 2,  0,  3,  1, 20, 21,  6,  7,  4,  5, 10, 11, 12, 13, 14, 15,  8,  9, 18, 19, 16, 17, 22, 23],  # U
        [ 1,  3,  0,  2,  8,  9,  6,  7, 16, 17, 10, 11, 12, 13, 14, 15, 20, 21, 18, 19,  4,  5, 22, 23],  # U'
        [ 0,  9,  2, 11,  6,  4,  7,  5,  8, 13, 10, 15, 12, 22, 14, 20, 16, 17, 18, 19,  3, 21,  1, 23],  # R
        [ 0, 22,  2, 20,  5,  7,  4,  6,  8,  1, 10,  3, 12,  9, 14, 11, 16, 17, 18, 19, 15, 21, 13, 23],  # R'
        [ 0,  1, 19, 17,  2,  5,  3,  7, 10,  8, 11,  9,  6,  4, 14, 15, 16, 12, 18, 13, 20, 21, 22, 23],  # F
        [ 0,  1,  4,  6, 13,  5, 12,  7,  9, 11,  8, 10, 17, 19, 14, 15, 16,  3, 18,  2, 20, 21, 22, 23],  # F'
    ],
    dtype=np.int64,
)

# OP-representation lookup tables for canonical state ID.
# Source: py222 ``pieceDefs``, ``pieceInds``.
# Each row of _PIECE_DEFS lists the three sticker positions of a movable corner.
_PIECE_DEFS = np.array(
    [
        [ 0, 21, 16],  # piece 0 = ULB
        [ 2, 17,  8],  # piece 1 = ULF
        [ 3,  9,  4],  # piece 2 = UFR
        [ 1,  5, 20],  # piece 3 = UBR
        [12, 10, 19],  # piece 4 = DLF
        [13,  6, 11],  # piece 5 = DRF
        [15, 22,  7],  # piece 6 = DRB
    ],
    dtype=np.int64,
)
_HASH_OP = np.array([1, 2, 10], dtype=np.int64)

# Maps the hashed-sticker triple of a corner piece to (piece_id, orient).
# The 21 entries are populated; the rest are -1 sentinels.
_PIECE_INDS = np.full((58, 2), -1, dtype=np.int64)
for _h, _piece, _orient in [
    (50, 0, 0), (54, 0, 1), (13, 0, 2),
    (28, 1, 0), (42, 1, 1), ( 8, 1, 2),
    (14, 2, 0), (21, 2, 1), ( 4, 2, 2),
    (52, 3, 0), (15, 3, 1), (11, 3, 2),
    (47, 4, 0), (30, 4, 1), (40, 4, 2),
    (25, 5, 0), (18, 5, 1), (35, 5, 2),
    (23, 6, 0), (57, 6, 1), (37, 6, 2),
]:
    _PIECE_INDS[_h] = (_piece, _orient)

_POW3 = np.array([1, 3, 9, 27, 81, 243], dtype=np.int64)
_FACT6 = np.array([720, 120, 24, 6, 2, 1], dtype=np.int64)

SOLVED = np.repeat(np.arange(NUM_COLORS, dtype=np.int8), 4)


def is_solved(stickers: np.ndarray) -> bool:
    return np.array_equal(stickers, SOLVED)


def apply_move(stickers: np.ndarray, action: int) -> np.ndarray:
    return stickers[MOVE_TABLE[action]]


def apply_sequence(stickers: np.ndarray, actions) -> np.ndarray:
    s = stickers
    for a in actions:
        s = s[MOVE_TABLE[a]]
    return s


def inverse_action(action: int) -> int:
    return int(_INVERSE_INDEX[action])


def random_scramble(rng: np.random.Generator, depth: int) -> tuple[np.ndarray, list[int]]:
    """Apply ``depth`` random moves from solved, never picking the immediate
    inverse of the previous move (so the realised distance is meaningful)."""
    s = SOLVED.copy()
    seq: list[int] = []
    last = -1
    for _ in range(depth):
        if last == -1:
            a = int(rng.integers(0, NUM_ACTIONS))
        else:
            forbidden = int(_INVERSE_INDEX[last])
            choices = [x for x in range(NUM_ACTIONS) if x != forbidden]
            a = int(rng.choice(choices))
        s = s[MOVE_TABLE[a]]
        seq.append(a)
        last = a
    return s, seq


def state_id(stickers: np.ndarray) -> int:
    """Canonical integer ID of a state in ``[0, 3_674_160)``."""
    op = _PIECE_INDS[stickers[_PIECE_DEFS] @ _HASH_OP]
    perms = op[:, 0]
    orients = op[:, 1]
    p_compressed = np.empty(6, dtype=np.int64)
    for i in range(6):
        p_compressed[i] = perms[i] - np.count_nonzero(perms[:i] < perms[i])
    p_idx = int(p_compressed @ _FACT6)
    o_idx = int(orients[:6] @ _POW3)
    return p_idx * 729 + o_idx


def apply_move_batch(states: np.ndarray, action: int) -> np.ndarray:
    """Apply ``action`` to a batch of states. ``states`` shape (B, 24)."""
    return states[:, MOVE_TABLE[action]]


def expand_all(states: np.ndarray) -> np.ndarray:
    """Apply every action to every state. Returns shape (B*6, 24) where rows
    are grouped by parent state: rows ``[6i .. 6i+6)`` are children of state i."""
    b = states.shape[0]
    out = np.empty((b, NUM_ACTIONS, NUM_STICKERS), dtype=states.dtype)
    for a in range(NUM_ACTIONS):
        out[:, a, :] = states[:, MOVE_TABLE[a]]
    return out.reshape(b * NUM_ACTIONS, NUM_STICKERS)


def state_ids_batch(states: np.ndarray) -> np.ndarray:
    """Vectorised state IDs. ``states`` shape (B, 24) → returns shape (B,)."""
    b = states.shape[0]
    op_arr = _PIECE_INDS[states[:, _PIECE_DEFS] @ _HASH_OP]   # (B, 7, 2)
    perms = op_arr[:, :, 0]                                    # (B, 7)
    orients = op_arr[:, :, 1]                                  # (B, 7)
    p_compressed = np.empty((b, 6), dtype=np.int64)
    p_compressed[:, 0] = perms[:, 0]
    for i in range(1, 6):
        smaller = (perms[:, :i] < perms[:, i:i + 1]).sum(axis=1)
        p_compressed[:, i] = perms[:, i] - smaller
    p_idx = (p_compressed * _FACT6).sum(axis=1)
    o_idx = (orients[:, :6] * _POW3).sum(axis=1)
    return p_idx * 729 + o_idx


def to_one_hot(stickers: np.ndarray) -> np.ndarray:
    """24-int sticker array → 144-dim float32 one-hot vector for NN input."""
    out = np.zeros((NUM_STICKERS, NUM_COLORS), dtype=np.float32)
    out[np.arange(NUM_STICKERS), stickers] = 1.0
    return out.reshape(-1)


def batch_to_one_hot(states: np.ndarray) -> np.ndarray:
    """(B, 24) → (B, 144) one-hot, vectorised."""
    b = states.shape[0]
    out = np.zeros((b, NUM_STICKERS, NUM_COLORS), dtype=np.float32)
    out[np.arange(b)[:, None], np.arange(NUM_STICKERS)[None, :], states] = 1.0
    return out.reshape(b, -1)


_TOKEN_TO_ACTION = {label: i for i, label in enumerate(ACTIONS)}


def parse(alg: str) -> list[int]:
    """Parse a space-separated WCA-ish algorithm string to action ids."""
    out: list[int] = []
    for tok in alg.split():
        if tok not in _TOKEN_TO_ACTION:
            raise ValueError(
                f"Unknown move {tok!r}; expected one of {sorted(_TOKEN_TO_ACTION)}"
            )
        out.append(_TOKEN_TO_ACTION[tok])
    return out


def format_alg(actions) -> str:
    return " ".join(ACTIONS[a] for a in actions)
