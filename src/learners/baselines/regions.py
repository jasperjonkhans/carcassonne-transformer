"""DinoBoard feature statistics, not a simulator. SGE supplies all legal moves.

Adapted from DinoBoard's Carcassonne reference encoder (see LICENSE.DinoBoard).
"""

from dataclasses import dataclass, field

from .turn import Cell, Tile, Turn

# Per model slot: which edge it lies on and the slot across that edge.
EDGE = (0, 1, 2, 3, 3, 0, 0, 1, 1, 2, 2, 3)
OPPOSITE = (2, 3, 0, 1, 7, 10, 9, 4, 11, 6, 5, 8)


def neighbors(cell: Cell):
    r, c = cell
    return (r - 1, c), (r, c + 1), (r + 1, c), (r, c - 1)


def occupancy(board, cell: Cell) -> int:
    r, c = cell
    return sum((r + dr, c + dc) in board for dr in (-1, 0, 1) for dc in (-1, 0, 1))


@dataclass(eq=False)
class Region:
    kind: str
    size: int = 0
    open_edges: int = 0
    shields: int = 0
    meeples: list[int] = field(default_factory=lambda: [0, 0])
    cities: set[Region] = field(default_factory=set)
    completed_cities: int = 0

    def award(self, scores):
        if self.kind == "F":
            points = 3 * self.completed_cities
        else:
            points = self.size + self.shields
            if self.kind == "C" and not self.open_edges:
                points *= 2
        for seat, count in enumerate(self.meeples):
            if count and count >= self.meeples[1 - seat]:
                scores[seat] += points


def _trace(board, claims, labels, cell, pos):
    """Label one connected feature, counting each tile just once even on loops."""
    region = Region(board[cell].edges[pos] if pos < 4 else "F")
    cells = set()
    pending = [(cell, pos)]
    while pending:
        at, slot = pending.pop()
        if (at, slot) in labels:
            continue
        cells.add(at)
        adjacent = neighbors(at)
        for p in board[at].groups[slot]:
            labels[at, p] = region
            if at in claims and claims[at][1] == p:
                region.meeples[claims[at][0]] += 1
            other = adjacent[EDGE[p]]
            if other in board:
                pending.append((other, OPPOSITE[p]))
            else:
                region.open_edges += 1
    region.size = len(cells)
    if region.kind == "C":
        region.shields = sum(board[c].shield for c in cells)
    return region


def analyze(board, claims, scores):
    labels = {}
    for cell, piece in board.items():
        for p, group in enumerate(piece.groups):
            if group and (cell, p) not in labels:
                _trace(board, claims, labels, cell, p)

    # The other half at the same corner (p ^ 1) can border a city.
    for cell, piece in board.items():
        for p in range(4, 12):
            side = EDGE[p ^ 1]
            if piece.groups[p] and piece.edges[side] == "C":
                labels[cell, p].cities.add(labels[cell, side])

    projected = list(scores)
    for region in set(labels.values()):
        region.completed_cities = sum(not city.open_edges for city in region.cities)
        region.award(projected)
    for cell, (seat, pos) in claims.items():
        if pos == 12:
            projected[seat] += occupancy(board, cell)
    return labels, projected


def preview(turn: Turn, cell: Cell, piece: Tile):
    """Seven frontier features before a meeple is added; trace only touched roads/cities."""
    board = turn.board | {cell: piece}
    labels = {}
    completed = 0
    delta = [0, 0]
    meeples = [0, 0]
    claim = {"C": 0, "R": 0}
    for side, edge in enumerate(piece.edges):
        if edge == "F" or (cell, side) in labels:
            continue
        region = _trace(board, turn.claims, labels, cell, side)
        for seat in (0, 1):
            meeples[seat] += region.meeples[seat]
        if not region.open_edges:
            completed += 1
            region.award(delta)
        if turn.supply[0] and not any(region.meeples):
            claim[edge] = max(claim[edge], 1 if region.open_edges else 2)

    if piece.monastery and occupancy(board, cell) == 9:
        completed += 1
    for at, (seat, pos) in turn.claims.items():
        if pos == 12 and occupancy(board, at) == 9:
            completed += 1
            delta[seat] += 9
    return (
        completed / 4,
        delta[0] / 20,
        delta[1] / 20,
        claim["C"] / 2,
        claim["R"] / 2,
        meeples[0] / 3,
        meeples[1] / 3,
    )
