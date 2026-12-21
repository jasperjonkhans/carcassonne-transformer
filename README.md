# ![Carcassonne Transformer — SGE policy research](docs/images/carcassonne.jpg)

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="#transformer-architecture">Architecture</a> ·
  <a href="#benchmark">Benchmark</a> ·
  <a href="#python-api">Python API</a> ·
  <a href="#policy-debugger">Debugger</a>
</p>

**Build a Carcassonne policy in Python, watch it play, then benchmark it on the same engine.** A policy receives an immutable `State` and returns one legal `Action`. The supplied SGE engine handles draws, placement rules, meeples and scoring. The browser debugger and headless experiments use exactly the same interface.

## Quickstart

Install [uv](https://docs.astral.sh/uv/) and a **64-bit JDK 21+**. The project pins Python 3.14 and includes the standalone Java environment. No Maven build or game server is required. If JPype cannot find Java, set `JAVA_HOME`.

```sh
uv sync --locked
uv run carcassonne
```

Open [127.0.0.1:8765](http://127.0.0.1:8765). The default policy plays reproducible random moves. To watch the pretrained transformer instead, stop the server with Ctrl+C and run these commands from the repository root:

```sh
uv run --locked python -m src.learners.baselines
uv run --locked python -c '
from carcassonne.gui import serve
from src.learners.baselines import dinoboard
serve(dinoboard, seed=10)
'
```

The first command downloads both [checkpoints](#pretrained-baselines) once, verifies their SHA-256 hashes and stores them in `checkpoints/` (~33 MB). Inference runs offline on CPU.

![The debugger on turn 49 of seed 10. Blue leads 32 to 24 and previews a monastery at the left of the board.](docs/images/debugger.png)

*Seed 10 · Turn 49 · DinoBoard playing both seats.* After 48 moves, the engine offers **189 legal actions**. The orange outline marks the suggested move. Press **Step** to play it or **Undo** to revisit the previous decision.

## Transformer architecture

[DinoBoard](https://github.com/Dino-Board/DinoBoard/tree/e0125062aa3344650e97f0f0a59f14d501c356fc/games/carcassonne) represents the board as a sequence that grows with the game. It uses one token for the game context, one for the draw, one per placed tile and one per **frontier cell**: an empty square sharing an edge with a tile. The board above gives `1 + 1 + 49 + 41 = 92` tokens.

![DinoBoard projects 94-field tokens to width 128, runs four pre-LayerNorm blocks with four attention heads each, then outputs 1,614 policy logits and two values.](docs/images/transformer.svg)

**Encoding.** Each token has a seven-field header and 87 feature fields. Depending on the token, they describe the remaining tile counts, connected roads and cities, meeple ownership or the outcome of a candidate placement. The [encoder](src/learners/baselines/dinoboard.py) derives these from public observations, without reading the deck order.

**Attention.** Each token type has its own projection. The model adds a tile embedding and prepends a learned `CLS` token. Four residual blocks alternate self-attention and a GELU feed-forward network, with LayerNorm before each sublayer. A learned bias encodes relative row and column offsets, clipped to ±6. Because positions are separate from action IDs, the adapter can renumber cells without cropping the board to a fixed 20 × 20 grid.

**Readout.** The policy head maps token scores back to action slots. The model also produces two player values, which the greedy adapter does not request. The bars above show the 48 legal placement logits from this turn, rescaled for display. Gold marks the selected placement.

[Network implementation](https://github.com/Dino-Board/DinoBoard/blob/e0125062aa3344650e97f0f0a59f14d501c356fc/training/model.py#L689-L747) · [Training configuration](https://github.com/Dino-Board/DinoBoard/blob/e0125062aa3344650e97f0f0a59f14d501c356fc/games/carcassonne/config/train_transformer.json) · [Token and action layout](https://github.com/Dino-Board/DinoBoard/blob/e0125062aa3344650e97f0f0a59f14d501c356fc/docs/games/carcassonne_api.md)

### Two decisions, one action

On turn 49, the 189 legal actions reduce to **48 distinct square–rotation pairs**. DinoBoard scores those pairs and selects `(-2, -2)` with rotation `3`. The [adapter](src/learners/baselines/turn.py) previews the tile on a private copy and runs the network again, now with 93 tokens. This time only four choices are legal:

![Tile 0 after three counterclockwise turns. Its road points west. Legal choices are pass, road, field or monastery. The policy chooses area 12.](docs/images/monastery.svg)

The policy returns `Action(x=-2, y=-2, rotation=3, area=12)` from the original action list. If passing is the only option, it skips the second call. **Only `game.step(action)` changes the game.**

## Benchmark

DinoBoard won **200 of 200 games** against ResNet, including all 100 games as the second player. Its mean lead was **61.7 points** (95% paired bootstrap interval: 59.3–64.2).

| Competitive play · 100 seeds, seats swapped | DinoBoard · Transformer | ResNet · CNN |
| :--- | ---: | ---: |
| Wins / draws / losses | **200 / 0 / 0** | 0 / 0 / 200 |
| Final score, mean ± SD | **108.90 ± 14.06** | 47.21 ± 13.45 |
| Mean decision time | **4.64 ms** | 16.55 ms |
| Median / p95 | 4.42 / 7.91 ms | 12.97 / 26.05 ms |
| Meeples placed per game | 18.55 | 10.19 |
| Turns starting with no free meeples | 8.64% | 70.10% |

**The clearest behavioral difference was when the policies passed.** Given a legal claim on the chosen tile, ResNet placed a meeple 99.6% of the time versus 58.6% for DinoBoard. By their tenth turn, ResNet had run out of free meeples at least once in 161 games. DinoBoard had done so in none.

These results compare **two trained checkpoints**, not architectures in isolation. Training environments, features and inference runtimes differ. Both policies played greedily without MCTS. Timing covers 14,190 complete policy calls on an Intel i7-1165G7 with one inference thread per model, excluding warmup and `Game.step`.

<details>
<summary><strong>Reproduce the benchmark</strong> · Hydra configuration, CSV telemetry and offline W&amp;B</summary>

Download the weights as in [Quickstart](#quickstart), then run:

```sh
uv run --locked --with hydra-core==1.3.8 --with wandb==0.32.0 \
  python experiments/baseline-duel/run.py
```

The [configuration](experiments/baseline-duel/config.yaml) plays seeds 0–99 twice, swapping seats. Append `first_seed=500 seed_count=2` for a four-game smoke test. Each run writes `resolved.yaml`, `games.csv`, `turns.csv`, `summary.json` and an offline W&B run under `experiments/baseline-duel/outputs/<timestamp>/`.

[Experiment notes](experiments/baseline-duel/README.md) · [Runner](experiments/baseline-duel/run.py) · [Paired statistics](src/metrics/duel.py)

</details>

## Python API

### Play a headless match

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

<details>
<summary><strong>Run without checkpoints</strong> · deterministic random play</summary>

```python
from random import Random
from carcassonne import Game

rng = Random(9)  # Independent of the deck RNG
game = Game(seed=9)
while not game.state.done:
    game.step(rng.choice(game.state.actions))

print(game.state.scores, game.state.winners)  # (16, 16) (0, 1)
```

</details>

### Write a policy

A policy can be as small as a preference for monasteries. Save this as `policy.py` and run `uv run python policy.py`:

```python
from carcassonne import Action, State
from carcassonne.gui import serve


def prefer_monasteries(state: State) -> Action:
    return max(state.actions, key=lambda action: action.area == 12)


serve(prefer_monasteries, seed=427, mode="collaborative")
```

For a model that produces one logit per legal candidate, return `state.actions[int(logits.argmax())]`. Action indices are local to the observation. Store the action itself or the ordered candidate list alongside training targets. Use `state.player` to dispatch different policies by seat.

### Game lifecycle

- `Game(seed=0, mode="competitive", players=2)` starts at the first playable draw. SGE supports 2–4 players and signed 32-bit seeds.
- `game.state` is an immutable Python snapshot. It contains no Java objects, seed or future draws. Serialize it with `json.dumps(dataclasses.asdict(state))`.
- `game.step(action)` places the tile, resolves any claim, scores and draws until the next decision or game end. An illegal action raises `ValueError` without advancing. Stepping a finished game raises `RuntimeError`.
- `game.reset(seed=None)` restarts with the same settings, optionally changing the seed. Replay a trajectory using the same seed, player count and sequence of actions.

<details>
<summary><strong>State reference</strong> · observations, actions and scoring</summary>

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

</details>

<details>
<summary><strong>Tile geometry</strong> · coordinates, rotations and meeple areas</summary>

The starting tile is at `(0, 0)`. Positive x points east and positive y points north. `rotation` counts counterclockwise quarter turns (0–3). `carcassonne.tile_types()[tile]` returns one of 24 `TileType` entries. The unrotated `edges` string runs west, north, east, south: `F` field, `R` road, `C` city. For side `i` after rotation, read `edges[(i + rotation) % 4]`.

`connected_cities`, `shield` and `monastery` distinguish otherwise similar tiles. Two road edges connect. At intersections the roads terminate separately.

`area` addresses the tile **after rotation**, as in the [monastery example](#two-decisions-one-action). `-1` skips the meeple and `12` claims the monastery. Perimeter slots run clockwise: west `0–2` bottom to top, north `3–5` left to right, east `6–8` top to bottom, south `9–11` right to left. The middle slot of a road edge is the road; the outer two are fields. A city occupies its whole edge.

SGE collapses equivalent rotations and placements on the same feature. The bridge also checks SGE's full action list for rotated road monasteries because its distinct-move generator skips those monk placements. **Use `state.actions`**, not every geometrically equivalent encoding.

</details>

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

Both adapters require two players and were trained for competition. Changing the engine to collaborative scoring does not change their objective. To run the CNN in the debugger, replace both occurrences of `dinoboard` with `resnet` in the [launch command](#quickstart).

| Policy | Checkpoint | Integration notes |
| --- | --- | --- |
| [DinoBoard](src/learners/baselines/dinoboard.py) · ONNX Runtime | [carcassonne_tok_2p.onnx](https://github.com/Dino-Board/DinoBoard/blob/e0125062aa3344650e97f0f0a59f14d501c356fc/games/carcassonne/model/carcassonne_tok_2p.onnx) · [step 2800](https://github.com/Dino-Board/DinoBoard/commit/d844ffbb4) | The token encoder adapts [DinoBoard's reference](https://github.com/Dino-Board/DinoBoard/tree/e0125062aa3344650e97f0f0a59f14d501c356fc/tests/carcassonne) under [MIT](src/learners/baselines/LICENSE.DinoBoard). |
| [ResNet](src/learners/baselines/resnet.py) · PyTorch | [iter_06.pt](https://github.com/dentaljosh/carcassone/releases/tag/bootstrap-v1) · 6 blocks × 96 channels | [Joshua Ishal's network](https://github.com/dentaljosh/carcassone/blob/0e4f3aae8193b72711c6def0f7cc6d5d5b5e02e6/src/carcassonne_ai/network.py) takes 78 board planes and 10 scalars. Training included the River. Extra 25 × 25 windows cover outlying moves but see only part of the board. |

## Engine and development

The [tabletop rules](game_rules.md) are a reference. Execution follows the supplied `sge-carcassonne-2026wt` environment: fixed start (city east, road north–south), 71 draws before discards, seven meeples per player and farmers enabled. No River, Abbot or gardens. Both modes use the same legal play and point scoring. This private repository includes only the standalone environment JAR from the bundle, not its nested repositories, agents or PDFs.

The [experiment runner](src/runner.py) starts a separate worker. Create `Game` inside each worker. Never fork a running JVM or send a live game across processes. Remote Modal images need Java and the Python package. Local checks require no cloud account:

```sh
uv run --locked python -m unittest discover -s tests
uv run --locked python experiments/runner-smoke/smoke.py
```

[Baseline tests](tests/test_baselines.py) exercise the encoders offline. With both checkpoints present they also run a full game and cover boards wider than the models' native windows.
