"""Translate one public SGE observation into the two pretrained policies' frame."""

from dataclasses import dataclass
from functools import cache
from itertools import combinations

from carcassonne import Action, State, tile_types

Cell = tuple[int, int]  # row, column
SIDE_PAIRS = tuple(combinations(range(4), 2))

# SGE and DinoBoard use the same A..X IDs, but not the same zero rotations.
# Rotate the entire board CCW once so start D has its city on top. Entries
# are then the clockwise model rotations corresponding to SGE rotation 0.
_ZERO = (3, 0, 0, 0, 3, 1, 0, 1, 0, 3, 0, 0, 2, 2, 3, 3, 3, 3, 3, 3, 1, 3, 3, 0)
PERIOD = (4, 1, 1, 4, 4, 2, 2, 2, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 2, 4, 4, 1)

# Connected field halves on the unrotated model tile (DinoBoard A..X).
# Clockwise from the upper half of the left edge. Within each field, put
# the ResNet's representative corner first; DinoBoard uses the lowest index.
# fmt: off
_FIELDS = (
    "01234567", "01234567", "", "03 6745", "034567", "12 65",
    "12 65", "1256", "0567", "0367 45", "0345 67", "03 67 45",
    "0567", "0567", "63 45", "63 45", "65", "65", "6 5", "6 5",
    "0167 2345", "67 012345", "67 45 0123", "67 45 01 23",
)
# fmt: on


@dataclass(frozen=True, slots=True)
class Tile:
    kind: int
    rotation: int
    edges: str  # top, right, bottom, left
    groups: tuple[tuple[int, ...], ...]  # connected slots at each side / field half
    shield: bool
    monastery: bool

    def position(self, area: int) -> int:
        if area in (-1, 12):
            return area
        side, offset = divmod(area, 3)
        side = (side + 2) % 4
        if self.edges[side] == "C" or (self.edges[side] == "R" and offset == 1):
            return min(self.groups[side])
        half = (2 * side + 1 + (offset == 2)) % 8
        return min(self.groups[4 + half])


@cache
def tile(kind: int, rotation: int) -> Tile:
    spec = tile_types()[kind]
    shift = (2 + _ZERO[kind] - rotation) % 4
    edges = spec.edges[shift:] + spec.edges[:shift]
    groups = [()] * 12
    for terrain in "CR":
        sides = tuple(i for i, edge in enumerate(edges) if edge == terrain)
        joined = spec.connected_cities if terrain == "C" else len(sides) == 2
        for i in sides:
            groups[i] = sides if joined else (i,)
    for field in _FIELDS[kind].split():
        halves = tuple(4 + (int(h) + 2 * rotation) % 8 for h in field)
        for i in halves:
            groups[i] = halves
    return Tile(kind, rotation, edges, tuple(groups), spec.shield, spec.monastery)


def _rotation(kind: int, rotation: int) -> int:
    return (_ZERO[kind] - rotation) % PERIOD[kind]


class Turn:
    """A private preview. Only Game.step commits a move or resolves scoring."""

    def __init__(self, state: State):
        if state.done:
            raise ValueError("game is over")
        if len(state.scores) != 2:
            raise ValueError("pretrained policies require exactly two players")
        me = state.player
        self.scores = state.scores[me], state.scores[1 - me]
        self.supply = state.meeples[me], state.meeples[1 - me]
        self.remaining = state.remaining
        self.discarded = state.discarded
        self.draw = state.tile
        self.last = None
        self.board: dict[Cell, Tile] = {}
        self.claims: dict[Cell, tuple[int, int]] = {}
        for t in state.board:
            cell = (-t.x, -t.y)
            piece = tile(t.tile, _rotation(t.tile, t.rotation))
            self.board[cell] = piece
            if t.owner != -1:
                self.claims[cell] = (int(t.owner != me), piece.position(t.area))
            if (t.x, t.y) == state.last_position:
                self.last = cell

        self.moves: dict[tuple[Cell, int], dict[int, Action]] = {}
        for a in state.actions:
            rot = _rotation(self.draw, a.rotation)
            choices = self.moves.setdefault(((-a.x, -a.y), rot), {})
            choices[tile(self.draw, rot).position(a.area)] = a
        self.choices: dict[int, Action] = {}

    def place(self, move: tuple[Cell, int]):
        self.last, rotation = move
        self.board[self.last] = tile(self.draw, rotation)
        self.choices = self.moves[move]
