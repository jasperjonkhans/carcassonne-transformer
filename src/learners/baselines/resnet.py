"""Inference for Joshua Ishal's iter_06 residual CNN, without its game engine."""

from functools import cache
from io import BytesIO

import numpy as np
import torch
from torch.nn import functional as F

from carcassonne import Action, State

from .turn import PERIOD, SIDE_PAIRS, Cell, Tile, Turn, tile
from .weights import weights

_SIZE = 25
_MEEPLE = _SIZE * _SIZE * 4 + 1  # skip the tile-phase pass logit
_PASS = _MEEPLE + 9


@cache
def _checkpoint():
    return torch.load(
        BytesIO(weights("iter_06.pt")), map_location="cpu", weights_only=True
    )


@torch.inference_mode()
def _logits(board, scalars):
    # Only the policy branch is needed for greedy play. Use the frozen batch
    # statistics and avoid initializing a second copy of the network.
    checkpoint = _checkpoint()
    params = checkpoint["model_state"]

    def layer(x, conv, bn):
        kernel = params[conv + ".weight"]
        x = F.conv2d(x, kernel, padding=kernel.size(-1) // 2)
        return F.batch_norm(
            x,
            params[bn + ".running_mean"],
            params[bn + ".running_var"],
            params[bn + ".weight"],
            params[bn + ".bias"],
        )

    x = layer(torch.from_numpy(board)[None], "stem.0", "stem.1").relu()
    for i in range(checkpoint["n_blocks"]):
        prefix = f"trunk.{i}."
        h = layer(x, prefix + "conv1", prefix + "bn1").relu()
        x = (x + layer(h, prefix + "conv2", prefix + "bn2")).relu()
    h = layer(x, "policy_project.0", "policy_project.1").relu().flatten()
    inputs = torch.cat((h, h.new_tensor(scalars)))
    return F.linear(
        inputs, params["policy_fc.weight"], params["policy_fc.bias"]
    ).numpy()


@cache
def _channels(piece: Tile):
    out = np.zeros(31, dtype=np.float32)
    for side, edge in enumerate(piece.edges):
        out[4 * side + "CRF".index(edge)] = 1
    out[16:19] = 1, piece.shield, piece.monastery
    for i, (a, b) in enumerate(SIDE_PAIRS):
        if b in piece.groups[a]:
            out[(19 if piece.edges[a] == "R" else 25) + i] = 1
    return out


def _slot(piece: Tile, pos: int) -> int:
    if pos == 12:
        return 4
    if pos < 4:
        return pos
    # Field halves run clockwise; the CNN's corners are TL, TR, BL, BR.
    return 5 + (0, 1, 3, 2)[(piece.groups[pos][0] - 4) // 2]


def _center(turn: Turn) -> Cell:
    rows, cols = zip(*turn.board)
    return round(sum(rows) / len(rows)), round(sum(cols) / len(cols))


def _window(cell: Cell, center: Cell):
    r = cell[0] - center[0] + _SIZE // 2
    c = cell[1] - center[1] + _SIZE // 2
    if 0 <= r < _SIZE and 0 <= c < _SIZE:
        return r, c
    return None


def _encode(turn: Turn, center: Cell):
    board = np.zeros((78, _SIZE, _SIZE), dtype=np.float32)
    for cell, piece in turn.board.items():
        if (at := _window(cell, center)) is None:
            continue
        r, c = at
        board[:31, r, c] = _channels(piece)
        if cell in turn.claims:
            owner, pos = turn.claims[cell]
            slot = _slot(piece, pos)
            if slot < 5:
                board[31 + 5 * owner + slot, r, c] = 1
            else:
                board[41 + 4 * owner + (slot - 5), r, c] = 1

    meeple = bool(turn.choices)
    ref = _channels(turn.board[turn.last] if meeple else tile(turn.draw, 0))
    board[49:65] = ref[:16, None, None]
    board[65:77] = ref[19:, None, None]
    if meeple:
        r, c = _window(turn.last, center)
        board[77, r, c] = 1
    mine, other = turn.scores
    # Training counts the current tile through both phases, even after placing it.
    left = turn.remaining + 1
    scalars = (
        turn.supply[0] / 7,
        turn.supply[1] / 7,
        mine / 100,
        other / 100,
        (mine - other) / 50,
        left / 85,
        1,
        not meeple,
        meeple,
        1 - left / 72,
    )
    return board, scalars


def resnet(state: State) -> Action:
    """Greedy two-player ResNet policy. Score only SGE's legal choices."""
    turn = Turn(state)
    center = _center(turn)
    scores = {}
    period = PERIOD[turn.draw]
    # SGE has no 25x25 limit. Cover any outlying moves in extra windows.
    pending = dict.fromkeys(turn.moves)
    while pending:
        policy = _logits(*_encode(turn, center))
        for cell, rotation in list(pending):
            if (at := _window(cell, center)) is None:
                continue
            first = (at[0] * _SIZE + at[1]) * 4
            # The training engine offered all four rotations even on symmetric tiles.
            scores[cell, rotation] = policy[first + rotation : first + 4 : period].max()
            del pending[cell, rotation]
        if pending:
            center = next(iter(pending))[0]

    turn.place(max(scores, key=scores.get))
    if len(turn.choices) == 1:
        return turn.choices[-1]
    center = _center(turn)
    if _window(turn.last, center) is None:
        center = turn.last
    policy = _logits(*_encode(turn, center))
    piece = turn.board[turn.last]

    def score(pos):
        if pos == -1:
            return policy[_PASS]
        if pos < 4:  # every side of a connected road/city has a logit
            return max(policy[_MEEPLE + s] for s in piece.groups[pos])
        return policy[_MEEPLE + _slot(piece, pos)]

    return turn.choices[max(turn.choices, key=score)]
