# Carcassonne Transformer

A Python environment for testing Carcassonne policies. The browser debugger and headless games share one interface: `State → Action`. The SGE engine handles legal moves, draws and scoring.

![DinoBoard playing both seats on turn 49. Blue leads 32–24 and proposes a monastery on the left.](docs/images/debugger.png)

*DinoBoard self-play, seed 10, turn 49. The orange border marks the proposed move.*

## Run locally

Install [uv](https://docs.astral.sh/uv/) and a 64-bit JDK 21 or newer. The repository pins Python 3.14 and includes the engine JAR.

```sh
uv sync --locked
uv run carcassonne
```

Open [127.0.0.1:8765](http://127.0.0.1:8765). The default policy plays random moves. Use **→** to step, **←** to undo, **R** to rotate the preview and **Space** to run or pause.

To watch DinoBoard play both seats, stop the server and run:

```sh
uv run --locked python -m src.learners.baselines
uv run --locked python -c '
from carcassonne.gui import serve
from src.learners.baselines import dinoboard
serve(dinoboard, seed=10)
'
```

The first command downloads and verifies both checkpoints (~33 MB). After that, inference runs offline on CPU.

## Transformer architecture

[DinoBoard](docs/reference.md#dinoboard) is an encoder-only transformer with **806,409 parameters**. It maps a variable number of board tokens to a fixed set of 1,614 policy logits. The same network handles tile placement and meeple selection.

```mermaid
flowchart TB
    X["N tokens × 94 fields"] --> E["Project to width 128<br/>Add tile embedding<br/>Prepend CLS"]
    E --> T["4 pre-LN blocks<br/>4 heads × 32 channels<br/>Final LayerNorm"]
    T -->|Tokens| P["Pointer head<br/>128 → 17"]
    T -->|CLS| G["Global policy<br/>128 → 1,614"]
    T -->|CLS| V["Value MLP<br/>128 → 128 → 2"]
    P -->|Moves| L["1,614 logits"]
    G -->|Pass| L
```

### Board encoding

The [encoder](src/learners/baselines/dinoboard.py) reads the public state from the acting player's perspective. Each empty square that shares an edge with a placed tile is a frontier cell. The screenshot contains **92 tokens**:

| Token | Count | Features |
| --- | ---: | --- |
| Game | 1 | Scores, projected final scores, meeple supplies, remaining tile counts |
| Current tile | 1 | Drawn tile, decision phase, available meeple positions |
| Placed tile | 49 | Rotation, ownership, connected roads, cities and fields |
| Frontier | 41 | Required edges, legal rotations, placement previews |

Each token has seven header fields (`valid`, `tile_id`, `anchor`, `type`, `has_position`, `x`, `y`) and 87 features. ONNX receives a flat `float32` tensor of shape `[1, N × 94]`.

Each token type has its own `87 → 128` projection. The model adds the tile embedding and prepends a learned `CLS` token to summarize the whole position. For this turn, the encoder input is `[1, 93, 128]`.

### Encoder blocks

Each of the four blocks uses LayerNorm **before** each sublayer and a residual connection around it:

1. **Self-attention.** A `128 → 384` projection produces queries, keys and values for four heads of width 32. Each head adds a learned bias to its attention scores before softmax. The bias depends on the relative row and column offsets, each clipped to ±6. All four blocks share the same `170 × 4` table: 13 × 13 offsets plus one bucket for pairs without spatial coordinates.
2. **Feed-forward.** A `128 → 256 → 128` network with GELU processes each token independently. A final LayerNorm follows the fourth block.

### Policy and value heads

The pointer head produces 17 scores per token: four rotations and 13 meeple positions. The adapter assigns each board or frontier cell a temporary index `c`. Coordinates determine spatial relationships; these indices only route scores to the fixed output slots.

| Policy index | Source | Decision |
| --- | --- | --- |
| `0–1599` | Frontier token | Place at cell `c` with model rotation `r`, using index `4c + r` |
| `1600` | Global policy on `CLS` | Skip the meeple |
| `1601–1613` | Current tile token | Claim one of four sides, eight field positions or the monastery |

Only the pass logit comes from the global policy. A separate `CLS` head uses ReLU followed by a final `tanh` to estimate one value per player. Greedy inference requests only the policy output.

### One turn, two passes

The [adapter](src/learners/baselines/turn.py) takes the highest logit among legal choices at each stage. On turn 49 of the game above:

1. **Tile.** The 189 legal SGE actions reduce to 48 square–rotation pairs. Logit `324` wins: cell `81`, rotation `0` in model coordinates. This maps to `(-2, -2)` and rotation `3` in SGE.
2. **Meeple.** The adapter places the tile on a private preview and re-encodes the board. Four logits are legal: pass `1600`, road `1603`, field `1605` and monastery `1613`. The monastery wins.

The policy returns `Action(x=-2, y=-2, rotation=3, area=12)` from the original action list. If no claim is legal, the adapter skips the second pass. Only `game.step(action)` changes the game.

## ResNet baseline

The [PyTorch baseline](src/learners/baselines/resnet.py) has **7,411,596 parameters**. It takes 78 board planes of `25 × 25` cells and 10 scalars. A `3 × 3` convolution produces 96 channels. Six residual blocks each apply two `3 × 3` convolutions with batch normalization, preserving the spatial dimensions.

The policy head reduces the board to four channels with a `1 × 1` convolution, flattens the result and appends the scalars. Its `2,510 → 2,511` linear layer alone accounts for **85% of the parameters**. It scores 2,500 placements, nine meeple slots and a separate pass for each phase. Unlike DinoBoard, the CNN needs additional windows to score moves outside its centered crop.

## Benchmark

DinoBoard and ResNet played each of 100 seeds twice, swapping seats. Neither used tree search. Latency covers a complete move decision on one CPU thread, including encoding.

| Metric | DinoBoard | ResNet |
| --- | ---: | ---: |
| Wins | 200 | 0 |
| Mean score | 108.90 | 47.21 |
| Mean latency | 4.64 ms | 16.55 ms |
| p95 latency | 7.91 ms | 26.05 ms |

These results compare two checkpoints with different training environments and inference runtimes. [Reproduce the benchmark](experiments/baseline-duel/README.md).

[Python API](docs/reference.md#python-api) · [Debugger controls](docs/reference.md#policy-debugger) · [Models and weights](docs/reference.md#pretrained-baselines) · [Tile sheet](src/data_gen/carcassonne/tiles.png) · [Rules](game_rules.md)
