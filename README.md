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

[DinoBoard](src/learners/baselines/dinoboard.py) uses one token for the game, one for the draw, one per placed tile and one per empty square adjacent to the board. The position above has `1 + 1 + 49 + 41 = 92` tokens.

```mermaid
flowchart LR
    X["N tokens<br/>94 fields each"] --> E["Type projection<br/>Tile embedding + CLS"]
    E --> T["4 encoder blocks<br/>4 heads · width 128<br/>FFN 128 → 256 → 128"]
    T --> P["Policy<br/>1,614 logits"]
    T --> V["Value<br/>2 players"]
```

The policy first selects a square and rotation. If a meeple can be placed, it scores the claim options and pass on a private preview. The [adapter](src/learners/baselines/turn.py) returns one legal action. Only `game.step(action)` changes the board.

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
