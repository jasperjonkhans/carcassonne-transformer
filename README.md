# Carcassonne transformer research

A Python environment and local policy debugger for the supplied SGE Carcassonne engine. Java handles the deck, legal moves, meeples and scoring. Python exposes **one decision per turn**, with the same observation and action list in headless games and the GUI. Two optional [pretrained baselines](#pretrained-baselines) support two-player games. Weights are downloaded separately.

## Start

Install [uv](https://docs.astral.sh/uv/) and a 64-bit JDK 21 or newer. Set `JAVA_HOME` if JPype cannot find the JVM. The project pins Python 3.14 and includes the standalone environment JAR. No Maven build or separate SGE server is needed.

```sh
uv sync --locked
uv run carcassonne
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765). The debugger starts with two players and a reproducible random policy. Set the seed and scoring mode, then click **New game** to apply them.

- Click any square to preview a move. Dashed squares have at least one legal rotation. Click the preview, press **R**, or use **Rotation** to try all four orientations. Choose a meeple area in the bottom bar. **Restore** returns to the policy's pick.
- Orange means playable. Red means an invalid position, rotation or action. Red previews never change the game: **Step** and **Run** pause until you correct the move. Equivalent rotations of symmetric tiles map to SGE's canonical action.
- **Step** (→) commits the preview. **Run** (Space) follows the policy for both seats. **Undo** (←) rewinds the game and restores the previous suggestion. Drag to pan; **Fit** recenters the board.
- Hover over a placed tile for its coordinates, type, rotation and any meeple. The GUI labels players 1 and 2; Python uses 0 and 1. Tile IDs, area IDs and action indices are zero-based in both.

## Python API

```python
from random import Random
from carcassonne import Game

rng = Random(9)                      # policy RNG, separate from the deck
game = Game(seed=9, mode="competitive", players=2)
state = game.state
while not state.done:
    action = rng.choice(state.actions)
    state = game.step(action)
print(state.scores, state.winners)   # (16, 16) (0, 1)
```

- `Game(seed=0, mode="competitive", players=2)` starts at the first playable draw. Seeds are signed 32-bit integers. SGE supports 2–4 players.
- `game.state` is an immutable `State` snapshot. You can keep it after stepping, or serialize it with `json.dumps(dataclasses.asdict(state))`. It contains no Java objects, seed or future draw order.
- `game.step(action) -> State` takes one `Action` from `state.actions`. It places the tile, optionally claims a feature, scores, and draws until the next decision or game end. An illegal action raises `ValueError` without advancing; stepping a finished game raises `RuntimeError`.
- `game.reset(seed=None) -> State` starts over with the same settings, optionally changing the seed. Replay a trajectory with the same seed, player count and sequence of actions.

### State

| Field | Meaning |
| --- | --- |
| `board` | Tuple of `PlacedTile(x, y, tile, rotation, owner, area)` sorted by `(x, y)`. Both `owner` and `area` are `-1` if unoccupied. |
| `tile`, `remaining` | Drawn tile type ID and count still face down, excluding the current tile. `tile` is `None` at game end. |
| `last_position`, `discarded` | `(x, y)` of the last player placement (`None` before the first move) and the tuple of already discarded unplayable tile types in draw order. Neither reveals future draws. |
| `player`, `done` | Zero-based acting seat, or `None` when `done` is true. Chance turns are automatic. |
| `actions` | Legal `Action(x, y, rotation, area=-1)` values sorted by those four fields. Empty at game end. |
| `scores`, `meeples` | Per-seat points and available meeples. Terminal scores include final scoring. |
| `mode`, `utility` | In `competitive`, each seat's score minus the mean of the other scores. In `collaborative`, the team total repeated for each seat. These are current values, not step rewards. |
| `winners` | All highest-scoring seat IDs at competitive game end, otherwise `()`. |

### Tile and action encoding

`(0, 0)` is the starting square. Positive x is east, positive y is north. `rotation` counts **counterclockwise** quarter turns (0–3). `carcassonne.tile_types()[tile]` returns a `TileType` from the 24-entry SGE vocabulary. Its `edges` string gives west, north, east, south before rotation: `F` field, `R` road, `C` city. For side `i` after rotation, read `edges[(i + rotation) % 4]`. `connected_cities`, `shield` and `monastery` distinguish otherwise similar tiles. Two road edges connect; at intersections the roads terminate separately.

`area` addresses the tile **after rotation**. `-1` skips the meeple, `12` claims the monastery. Perimeter slots run clockwise: west `0–2` bottom to top, north `3–5` left to right, east `6–8` top to bottom, south `9–11` right to left. The middle slot of a road edge is the road; the outer two are fields. A city occupies its whole edge.

SGE collapses equivalent rotations and placements on the same feature. The bridge also checks SGE's full action list for rotated road monasteries because its distinct-move generator skips those monk placements. **Use the returned actions**, not every geometrically equivalent encoding.

## Plug in a policy

`carcassonne.gui.serve(policy=None, *, seed=2084, mode="competitive", port=8765)` takes a callable `State -> Action`. It blocks until stopped with Ctrl+C. For example, save this as `policy.py` and run `uv run python policy.py`:

```python
from carcassonne import Action, State
from carcassonne.gui import serve


def prefer_monasteries(state: State) -> Action:
    return max(state.actions, key=lambda a: a.area == 12)


serve(prefer_monasteries, seed=427, mode="collaborative")
```

For a transformer, encode the board and current draw, then score one candidate per `state.actions` entry. Return `state.actions[int(logits.argmax())]`. Indices are local to the observation; save the actual action or the ordered candidates with training targets. Use `state.player` to dispatch different policies by seat. An out-of-list `Action` pauses autoplay and appears in red at the proposed coordinates. Correct it and press **Step** to continue. Exceptions or malformed outputs show an error instead. Undo restores the game and cached pick, not a model's internal state or RNG.

## Pretrained baselines

From the repository root, download and verify both checkpoints once (~33 MB total). They stay in the ignored `checkpoints/` directory. Inference is offline on CPU.

```sh
uv run --locked python -m src.learners.baselines
uv run --locked python -c 'from carcassonne.gui import serve; from src.learners.baselines import dinoboard; serve(dinoboard)'
```

Replace `dinoboard` with `resnet` in both places for the CNN. For a headless match:

```python
from carcassonne import Game
from src.learners.baselines import dinoboard, resnet

game = Game(seed=9)
policies = (dinoboard, resnet)
while not game.state.done:
    policy = policies[game.state.player]
    game.step(policy(game.state))
print(game.state.scores)
```

Both policies take a `State` and return a member of `state.actions`. They greedily choose a legal tile placement, then a legal meeple placement or pass on a private preview. Only `Game.step` advances SGE. No MCTS, training, hidden deck or policy history is involved. Both require two players and were trained for competition; collaborative mode does not change their objective.

- **[DinoBoard token transformer](https://github.com/Dino-Board/DinoBoard/blob/e0125062aa3344650e97f0f0a59f14d501c356fc/games/carcassonne/model/carcassonne_tok_2p.onnx)** (`carcassonne_tok_2p.onnx`, [step 2800](https://github.com/Dino-Board/DinoBoard/commit/d844ffbb4)). The [token layout](https://github.com/Dino-Board/DinoBoard/blob/e0125062aa3344650e97f0f0a59f14d501c356fc/docs/games/carcassonne_api.md) includes connected features, projected scores, bag counts and placement previews. Relative positions let us remap pointer IDs without imposing the original 20×20 limit. The encoder adapts [DinoBoard's reference](https://github.com/Dino-Board/DinoBoard/tree/e0125062aa3344650e97f0f0a59f14d501c356fc/tests/carcassonne) under [MIT](src/learners/baselines/LICENSE.DinoBoard).
- **[Joshua Ishal's residual CNN](https://github.com/dentaljosh/carcassone/blob/0e4f3aae8193b72711c6def0f7cc6d5d5b5e02e6/src/carcassonne_ai/network.py)** ([`iter_06.pt`](https://github.com/dentaljosh/carcassone/releases/tag/bootstrap-v1), 6 blocks × 96 channels). Training included the River, which SGE does not use. The adapter encodes the base game with 78 board planes and 10 scalars. Moves outside the centered 25×25 window are scored in additional windows; these predictions see only part of the board.

`tests/test_baselines.py` includes offline encoding tests. With both checkpoints present it also plays a full game and tests a board wider than either model's native window.

## Engine scope and research tools

[game_rules.md](game_rules.md) is the tabletop reference. Execution follows the supplied `sge-carcassonne-2026wt` default environment: fixed start (city east, road north–south), 71 draws before discards, seven meeples per player and farmers enabled. No River, Abbot or gardens. Both modes use the same legal play and point scoring. The private repo vendors only `Carcassonne-Environment-1.0-SNAPSHOT-all.jar` from the bundle, not its nested repositories, agents or PDFs.

The `../__template` runner lives in `src/runner.py`. Create `Game` inside each spawned worker; do not fork a running JVM or send a live game across processes. Remote Modal images must include Java and the Python package. Local checks need no cloud accounts:

```sh
uv run python -m unittest discover -s tests
uv run python experiments/runner-smoke/smoke.py
```
