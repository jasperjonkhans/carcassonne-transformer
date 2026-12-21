"""Seeded, player-turn API for the supplied SGE Carcassonne environment."""

from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Literal

import jpype
from jpype import JClass

Mode = Literal["competitive", "collaborative"]
_JAR = Path(__file__).with_name("Carcassonne-Environment-1.0-SNAPSHOT-all.jar")


@dataclass(frozen=True, slots=True, order=True)
class Action:
    x: int
    y: int
    rotation: int  # counterclockwise quarter turns
    area: int = -1  # -1: no meeple, 0..11: oriented perimeter, 12: monastery


@dataclass(frozen=True, slots=True)
class TileType:
    edges: str  # west, north, east, south before rotation; F=field, C=city, R=road
    connected_cities: bool
    shield: bool
    monastery: bool


@dataclass(frozen=True, slots=True)
class PlacedTile:
    x: int
    y: int
    tile: int
    rotation: int
    owner: int  # -1 when unoccupied
    area: int


@dataclass(frozen=True, slots=True)
class State:
    board: tuple[PlacedTile, ...]
    tile: int | None
    remaining: int
    player: int | None
    scores: tuple[int, ...]
    meeples: tuple[int, ...]
    mode: Mode
    utility: tuple[float, ...]
    actions: tuple[Action, ...]
    last_position: tuple[int, int] | None = None
    discarded: tuple[int, ...] = ()  # unplayable tile types in draw order

    @property
    def done(self) -> bool:
        return self.player is None

    @property
    def winners(self) -> tuple[int, ...]:
        if not self.done or self.mode == "collaborative":
            return ()
        best = max(self.scores)
        return tuple(i for i, score in enumerate(self.scores) if score == best)


@cache
def _engine():
    if jpype.isJVMStarted():
        jpype.addClassPath(str(_JAR))
    else:
        jpype.startJVM(classpath=[str(_JAR)])
    return JClass("sge.CarcassonneGame")


@cache
def tile_types() -> tuple[TileType, ...]:
    """The SGE graphics ID is the public tile vocabulary, not a physical copy ID."""
    config = _engine()("default", 2, 0).getBoard().getGameConfig()
    directions = JClass("model.enums.Direction").values()
    specs = {int(t.getGraphicsId()): t for t in config.tiles()}
    return tuple(
        TileType(
            "".join("FCR"[t.getEdgeType(d, 0).toSimpleInt()] for d in directions),
            bool(t.isConnectCastles()),
            bool(t.hasBlazon()),
            bool(t.isMonastery()),
        )
        for t in sorted(specs.values(), key=lambda spec: spec.getGraphicsId())
    )


def _board(state, registry, types):
    meeple = JClass("model.bits.MeepleLayoutBit")
    entry = JClass("model.bits.PositionTileMapLayoutBit")
    tile = JClass("model.bits.TileLayoutBit")
    occupied = {}
    for m in registry.getMeeples():
        area = int(meeple.getGlobalAreaId(m))
        if area >= 0:
            # SGE stores 13 areas per physical tile in its unrotated frame.
            tile_id, local = divmod(area, 13)
            owner = (
                int(meeple.getGlobalMeepleId(m)) // registry.getMeeplesPerPlayerCount()
            )
            occupied[tile_id] = (owner, local)

    board = []
    for item in state.getTiles():
        packed = entry.getValue(item)
        tile_id = int(tile.getTileId(packed))
        rotation = int(tile.getRotation(packed))
        owner, area = occupied.get(tile_id, (-1, -1))
        if 0 <= area < 12:
            area = (area - 3 * rotation) % 12
        board.append(
            PlacedTile(
                int(tile.getX(packed)),
                int(tile.getY(packed)),
                types[tile_id],
                rotation,
                owner,
                area,
            )
        )
    return tuple(sorted(board, key=lambda t: (t.x, t.y)))


def _actions(game, state):
    actions = list(state.calculatePossibleActionsUnique())
    tile = state.getCurrentTile()
    if tile.isMonastery() and tile.getDifferentRotationsCount() > 1:
        # SGE's unique generator skips monks on rotated road monasteries.
        actions.extend(
            a
            for a in game.getPossibleActions()
            if a.getAreaId() == 12 and a.getRotation() != 0
        )
    return tuple(
        sorted(
            Action(
                int(a.getX()), int(a.getY()), int(a.getRotation()), int(a.getAreaId())
            )
            for a in actions
        )
    )


class Game:
    """One independent game. Only immutable Python observations cross the policy boundary."""

    def __init__(self, seed: int = 0, mode: Mode = "competitive", players: int = 2):
        if mode not in ("competitive", "collaborative"):
            raise ValueError("mode must be competitive or collaborative")
        if type(players) is not int or not 2 <= players <= 4:
            raise ValueError("players must be 2, 3 or 4")
        self.mode = mode
        self.players = players
        self.seed = seed
        self.reset()

    def reset(self, seed: int | None = None) -> State:
        """Restart with the same seed unless a new one is given."""
        if seed is None:
            seed = self.seed
        if type(seed) is not int or not -(2**31) <= seed < 2**31:
            raise ValueError("seed must be a signed 32-bit integer")
        self.seed = seed
        game = _engine()("default", self.players, seed)
        config = game.getBoard().getGameConfig()
        self._types = [int(t.getGraphicsId()) for t in config.tiles()]
        self._types.append(int(config.startTile().getGraphicsId()))
        return self._advance(game)

    def step(self, action: Action) -> State:
        """Place the current tile, resolve scoring and advance to the next decision."""
        if self.state.done:
            raise RuntimeError("game is over")
        if not isinstance(action, Action) or action not in self.state.actions:
            raise ValueError(f"not a legal action: {action!r}")
        place = JClass("sge.CarcassonnePlaceAction")
        move = place(action.x, action.y, action.rotation, action.area)
        return self._advance(
            self._game.doAction(move), (action.x, action.y), self.state.discarded
        )

    def _advance(self, game, last_position=None, discarded=()) -> State:
        # A draw that leaves SGE at a chance node was discarded, not played.
        while not game.isGameOver() and game.getCurrentPlayer() < 0:
            draw = game.determineNextAction()
            game = game.doAction(draw)
            if game.getCurrentPlayer() < 0:
                discarded += (self._types[draw.getTileId()],)
        state = game.getBoard()
        registry = state.getMeepleRegistry()
        deck = state.getTileDeck()
        players = range(self.players)
        done = game.isGameOver()
        if self.mode == "competitive":
            utility = tuple(float(state.getCompetitiveUtility(i)) for i in players)
        else:
            utility = (float(state.getCollaborativeUtility()),) * self.players
        self.state = State(
            board=_board(state, registry, self._types),
            tile=None if done else int(state.getCurrentTile().getGraphicsId()),
            remaining=int(deck.getTileCount() - deck.getDeckPos()),
            player=None if done else int(game.getCurrentPlayer()),
            scores=tuple(int(state.getPlayerPoints(i)) for i in players),
            meeples=tuple(int(registry.countFreeMeeples(i)) for i in players),
            mode=self.mode,
            utility=utility,
            actions=() if done else _actions(game, state),
            last_position=last_position,
            discarded=discarded,
        )
        self._game = game
        return self.state
