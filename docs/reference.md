# Carcassonne reference

[Setup and launch commands](../README.md#run-locally) · [Benchmark](../experiments/baseline-duel/README.md)

## Python API

### Play a headless match

Run this from the repository root after downloading the checkpoints:

```python
from carcassonne import Game
from src.learners.baselines import dinoboard, resnet

game = Game(seed=9, mode="competitive", players=2)
policies = (dinoboard, resnet)
while not game.state.done:
    state = game.state
    game.step(policies[state.player](state))

print(game.state.scores, game.state.winners)
```

To play without weights, give the policy its own random generator, independent of the deck:

```python
from random import Random
from carcassonne import Game

rng = Random(9)
game = Game(seed=9)
while not game.state.done:
    game.step(rng.choice(game.state.actions))

print(game.state.scores, game.state.winners)  # (16, 16) (0, 1)
```

### Write a policy

Save this as `policy.py` and run `uv run python policy.py`:

```python
from carcassonne import Action, State
from carcassonne.gui import serve


def prefer_monasteries(state: State) -> Action:
    return max(state.actions, key=lambda action: action.area == 12)


serve(prefer_monasteries, seed=427, mode="collaborative")
```

For a model that produces one logit per legal candidate, return `state.actions[int(logits.argmax())]`. Indices are local to the observation. Store the action itself or the ordered candidate list alongside training targets. Use `state.player` to dispatch different policies by seat.

### Game lifecycle

- `Game(seed=0, mode="competitive", players=2)` starts at the first playable draw. SGE supports 2–4 players and signed 32-bit seeds.
- `game.state` is an immutable Python snapshot. It contains no Java objects, seed or future draws. Serialize it with `json.dumps(dataclasses.asdict(state))`.
- `game.step(action)` places the tile, resolves any claim, scores and draws until the next decision or game end. An illegal action raises `ValueError` without advancing. Stepping a finished game raises `RuntimeError`.
- `game.reset(seed=None)` restarts with the same settings, optionally changing the seed. Replay a trajectory using the same seed, player count and sequence of actions.

### State

| Field | Meaning |
| --- | --- |
| `board` | Tuple of `PlacedTile(x, y, tile, rotation, owner, area)` sorted by `(x, y)`. Unoccupied tiles use `-1` for `owner` and `area`. |
| `tile`, `remaining` | Drawn tile type ID and count still face down, excluding the current tile. `tile` is `None` at game end. |
| `last_position`, `discarded` | Last placement `(x, y)` or `None` before the first move, and all discarded unplayable tile types in draw order. |
| `player`, `done` | Zero-based acting seat, or `None` when `done` is true. Chance turns are automatic. |
| `actions` | Legal `Action(x, y, rotation, area=-1)` values sorted by those four fields. Empty at game end. |
| `scores`, `meeples` | Per-seat points and available meeples. Terminal scores include final scoring. |
| `mode`, `utility` | In `competitive`, each seat's score minus the mean of the other scores. In `collaborative`, the team total repeated for each seat. These are current values, not step rewards. |
| `winners` | All highest-scoring seat IDs at competitive game end, otherwise `()`. |

### Tile geometry

![All 24 tile types in SGE order, six per row, at rotation zero.](../src/data_gen/carcassonne/tiles.png)

The tiles are cropped from the supplied *Carcassonne Tile Distribution Sheet* and oriented for SGE. Read left to right, starting at ID 0. The start tile uses ID 3, the same artwork as the other copies of that tile.

The starting square is `(0, 0)`. Positive x points east and positive y points north. `rotation` counts counterclockwise quarter turns (0–3). `carcassonne.tile_types()[tile]` returns a `TileType`. Its unrotated `edges` string runs west, north, east, south: `F` field, `R` road, `C` city. For side `i` after rotation, read `edges[(i + rotation) % 4]`.

`connected_cities`, `shield` and `monastery` distinguish otherwise similar tiles. Two road edges connect. At intersections the roads terminate separately.

`area` addresses the tile after rotation. `-1` skips the meeple and `12` claims the monastery. Perimeter slots run clockwise: west `0–2` bottom to top, north `3–5` left to right, east `6–8` top to bottom, south `9–11` right to left. The middle slot of a road edge is the road; the outer two are fields. A city occupies its whole edge.

SGE collapses equivalent rotations and placements on the same feature. The bridge also checks SGE's full action list for rotated road monasteries because its distinct-move generator skips those monk placements. Use `state.actions`, not every geometrically equivalent encoding.

## Policy debugger

`carcassonne.gui.serve(policy=None, *, seed=2084, mode="competitive", port=8765)` serves a two-player game on loopback until Ctrl+C. Set the seed and scoring mode, then select **New game**.

| Control | Effect |
| --- | --- |
| Click a square | Preview a placement. Dashed squares have at least one legal rotation. |
| **R** or click the preview | Cycle through orientations. Choose a meeple area in the bottom bar. Equivalent rotations map to SGE's canonical action. |
| **Restore** | Return to the policy's suggestion. Orange is playable. Red indicates an invalid position, rotation or action. |
| **→** Step / **Space** Run | Commit the preview or let the policy play both seats. Invalid previews pause play without changing the game. |
| **←** Undo | Restore the previous game and cached suggestion, not a policy's internal state or RNG. |
| Drag / **Fit** | Pan or recenter the board. Hover over a tile to inspect its coordinates, type, rotation and meeple. |

The GUI labels seats 1 and 2, while Python uses 0 and 1. Tile IDs, area IDs and action indices are zero-based in both. Out-of-list actions appear in red at the proposed coordinates. Correct the move and press **Step** to continue. Exceptions or malformed outputs produce an error instead.

## Pretrained baselines

Both adapters require two players and were trained for competition. Changing the engine to collaborative scoring does not change their objective. To run the CNN, replace both occurrences of `dinoboard` with `resnet` in the [launch command](../README.md#run-locally). Weights are stored in `checkpoints/` and verified against [pinned SHA-256 hashes](../src/learners/baselines/weights.py).

### DinoBoard

[ONNX checkpoint](https://github.com/Dino-Board/DinoBoard/blob/e0125062aa3344650e97f0f0a59f14d501c356fc/games/carcassonne/model/carcassonne_tok_2p.onnx) · [Step 2800](https://github.com/Dino-Board/DinoBoard/commit/d844ffbb4) · [Network](https://github.com/Dino-Board/DinoBoard/blob/e0125062aa3344650e97f0f0a59f14d501c356fc/training/model.py#L689-L747) · [Configuration](https://github.com/Dino-Board/DinoBoard/blob/e0125062aa3344650e97f0f0a59f14d501c356fc/games/carcassonne/config/train_transformer.json) · [Token layout](https://github.com/Dino-Board/DinoBoard/blob/e0125062aa3344650e97f0f0a59f14d501c356fc/docs/games/carcassonne_api.md)

The [encoder](../src/learners/baselines/dinoboard.py) adapts [DinoBoard's reference](https://github.com/Dino-Board/DinoBoard/tree/e0125062aa3344650e97f0f0a59f14d501c356fc/tests/carcassonne) under [MIT](../src/learners/baselines/LICENSE.DinoBoard). Each token has a seven-field header and 87 feature fields. Depending on the token, they describe the remaining tile counts, connected roads and cities, meeple ownership or the outcome of a candidate placement.

Each token type has its own projection. The model adds a tile embedding and prepends a learned `CLS` token. Four residual blocks alternate self-attention and a GELU feed-forward network, with LayerNorm before each sublayer. A learned bias encodes relative row and column offsets, clipped to ±6. Separating positions from action IDs allows the adapter to renumber cells without cropping the board to a fixed 20 × 20 grid.

The 1,614 policy logits cover 1,600 placement slots, 13 meeple slots and pass. The greedy adapter does not request the two value estimates. In the [README position](../README.md), the 189 legal actions reduce to 48 distinct square–rotation pairs. On a private preview of `(-2, -2)` at rotation `3`, the network scores four choices: pass, road, field or monastery. The result is `Action(x=-2, y=-2, rotation=3, area=12)`. If passing is the only choice, the adapter skips the second call.

### ResNet

[PyTorch checkpoint](https://github.com/dentaljosh/carcassone/releases/tag/bootstrap-v1) · [Network](https://github.com/dentaljosh/carcassone/blob/0e4f3aae8193b72711c6def0f7cc6d5d5b5e02e6/src/carcassonne_ai/network.py) · [Adapter](../src/learners/baselines/resnet.py)

Joshua Ishal's `iter_06.pt` has six residual blocks with 96 channels. It takes 78 board planes and 10 scalars. Training included the River, which SGE does not use. Extra 25 × 25 windows cover outlying moves but see only part of the board.

## Engine and development

The [tabletop rules](../game_rules.md) are a reference. Execution follows the supplied `sge-carcassonne-2026wt` environment: fixed start (city east, road north–south), 71 draws before discards, seven meeples per player and farmers enabled. No River, Abbot or gardens. Both modes use the same legal play and point scoring. This private repository includes only the standalone environment JAR from the bundle. If JPype cannot find Java, set `JAVA_HOME`.

The [experiment runner](../src/runner.py) starts a separate worker. Create `Game` inside each worker. Never fork a running JVM or send a live game across processes. Remote Modal images need Java and the Python package. Local checks require no cloud account:

```sh
uv run --locked python -m unittest discover -s tests
uv run --locked python experiments/runner-smoke/smoke.py
```

[Baseline tests](../tests/test_baselines.py) exercise the encoders offline. With both checkpoints present they also run a full game and cover boards wider than the models' native windows.
