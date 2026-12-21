"""DinoBoard carcassonne_tok_2p, greedy inference on variable-length tokens.

Feature layout adapted from DinoBoard's token_reference.py (LICENSE.DinoBoard).
"""

from functools import cache

import numpy as np
import onnxruntime as ort

from carcassonne import Action, State

from .regions import EDGE, OPPOSITE, analyze, neighbors, occupancy, preview
from .turn import PERIOD, SIDE_PAIRS, Turn, tile
from .weights import weights

_COUNTS = (2, 4, 1, 4, 5, 2, 1, 3, 2, 3, 3, 3, 2, 3, 2, 3, 1, 3, 2, 1, 8, 9, 4, 1)
_PASS = 1600


@cache
def _session():
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    return ort.InferenceSession(
        weights("carcassonne_tok_2p.onnx"), options, providers=["CPUExecutionProvider"]
    )


@cache
def _fitting(need):
    return tuple(
        kind
        for kind, period in enumerate(PERIOD)
        if any(
            all(not req or req == edge for req, edge in zip(need, tile(kind, r).edges))
            for r in range(period)
        )
    )


def _slots(board, labels, cell, choices):
    out = np.zeros((13, 6), dtype=np.float32)
    piece = board[cell]
    for pos, group in enumerate(piece.groups):
        if not group:
            continue
        feature = labels[cell, pos]
        if pos < 4:
            out[pos] = (
                pos in choices,
                feature.kind == "C",
                feature.size / 10,
                feature.open_edges / 10,
                not feature.open_edges,
                feature.shields / 5,
            )
        else:
            done = feature.completed_cities
            out[pos] = (
                pos in choices,
                (min(group) - 3) / 8,
                (len(feature.cities) - done) / 5,
                0,
                0,
                done / 5,
            )
    if piece.monastery:
        count = occupancy(board, cell)
        out[12] = 12 in choices, 0, 0, 0, count == 9, count / 9
    return out.ravel()


@cache
def _draw_slots(kind):
    board = {(0, 0): tile(kind, 0)}
    labels, _ = analyze(board, {}, (0, 0))
    return _slots(board, labels, (0, 0), ())


def _placed(f, turn, labels, cell):
    piece = turn.board[cell]
    f[piece.rotation] = 1
    f[6] = cell == turn.last
    if cell in turn.claims:
        owner, pos = turn.claims[cell]
        f[7 + owner] = 1
        if pos < 4:
            f[9 if piece.edges[pos] == "C" else 10] = 1
        else:
            f[12 if pos == 12 else 11] = 1
    for p, group in enumerate(piece.groups):
        if not group:
            continue
        region = labels[cell, p]
        mine, other = region.meeples
        if p < 4:
            i = 13 + 8 * p
            f[i : i + 8] = (
                region.kind == "C",
                region.kind == "R",
                region.size / 10,
                region.open_edges / 10,
                not region.open_edges,
                mine / 3,
                other / 3,
                region.shields / 5,
            )
        else:
            i = 45 + 3 * (p - 4)
            f[i : i + 3] = mine / 3, other / 3, region.completed_cities / 5
    if piece.monastery:
        f[69] = occupancy(turn.board, cell) / 9
    f[70] = sum(n in turn.board for n in neighbors(cell)) / 4
    for i, (a, b) in enumerate(SIDE_PAIRS):
        f[71 + i] = (cell, a) in labels and labels[cell, a] is labels.get((cell, b))


def _frontier(f, turn, labels, cell, bag):
    adjacent = neighbors(cell)
    need = [None] * 4
    for side, n in enumerate(adjacent):
        if n not in turn.board:
            continue
        edge = turn.board[n].edges[OPPOSITE[side]]
        need[side] = edge
        i = 2 + 8 * side
        f[i + "FRC".index(edge)] = 1
        if edge != "F":
            region = labels[n, OPPOSITE[side]]
            mine, other = region.meeples
            f[i + 3 : i + 8] = (
                region.size / 10,
                region.open_edges / 10,
                mine / 3,
                other / 3,
                region.shields / 5,
            )
    for p in range(4, 12):
        farm = labels.get((adjacent[EDGE[p]], OPPOSITE[p]))
        if farm:
            i = 34 + (p - 4) * 2
            f[i : i + 2] = farm.meeples[0] / 3, farm.meeples[1] / 3
    f[50] = occupancy(turn.board, cell) / 8
    if turn.remaining:
        fitting = sum(bag[k] for k in _fitting(tuple(need)))
        f[55:57] = fitting / turn.remaining, fitting == 0
    if not turn.choices:
        for rot in range(PERIOD[turn.draw]):
            if (cell, rot) in turn.moves:
                f[51 + rot] = 1
                i = 57 + 7 * rot
                f[i : i + 7] = preview(turn, cell, tile(turn.draw, rot))


def _encode(turn: Turn):
    board = turn.board
    labels, projected = analyze(board, turn.claims, turn.scores)
    meeple = bool(turn.choices)
    bag = list(_COUNTS)
    for piece in board.values():
        bag[piece.kind] -= 1
    for kind in turn.discarded:
        bag[kind] -= 1
    if not meeple:
        bag[turn.draw] -= 1

    frontier = {n for c in board for n in neighbors(c) if n not in board}
    cells = sorted(board) + sorted(frontier)
    tokens = np.zeros((2 + len(cells), 94), dtype=np.float32)
    tokens[:, 0] = 1
    g, cur = tokens[:2, 7:]
    for i, (a, b) in ((0, turn.scores), (3, projected)):
        g[i : i + 3] = a / 100, b / 100, (a - b) / 50
    g[6:12] = (
        turn.supply[0] / 7,
        turn.supply[1] / 7,
        turn.remaining / 71,
        not meeple,
        meeple,
        1,
    )
    g[12:36] = [count / 9 for count in bag]
    g[36] = len(turn.discarded) / 5
    tokens[1, 1:4] = turn.draw + 1, 401, 1
    cur[:2] = not meeple, meeple
    if meeple:
        row, col = turn.last
        tokens[1, 4:7] = 1, col, row
        cur[2 + board[turn.last].rotation] = 1
        cur[9:] = _slots(board, labels, turn.last, turn.choices)
    else:
        cur[8] = len(turn.moves) / 40
        cur[9:] = _draw_slots(turn.draw)

    # The checkpoint uses relative coordinates, not anchor embeddings. Dense
    # pointer IDs keep every SGE move addressable even outside a 20x20 board.
    anchors = {cell: i for i, cell in enumerate(cells)}
    for cell, i in anchors.items():
        row, col = cell
        token = tokens[i + 2]
        token[2:7] = i + 1, 2 if cell in board else 3, 1, col, row
        if cell in board:
            token[1] = board[cell].kind + 1
            _placed(token[7:], turn, labels, cell)
        else:
            _frontier(token[7:], turn, labels, cell, bag)
    return tokens.reshape(1, -1), anchors


def _policy(turn):
    features, anchors = _encode(turn)
    logits = _session().run(["policy"], {"features": features})[0][0]
    return logits, anchors


def dinoboard(state: State) -> Action:
    """Greedy two-player token transformer, without MCTS or future draws."""
    turn = Turn(state)
    logits, anchors = _policy(turn)

    def score(move):
        cell, rotation = move
        return logits[4 * anchors[cell] + rotation]

    turn.place(max(turn.moves, key=score))
    if len(turn.choices) == 1:
        return turn.choices[-1]
    logits, _ = _policy(turn)
    return turn.choices[max(turn.choices, key=lambda p: logits[_PASS + 1 + p])]
