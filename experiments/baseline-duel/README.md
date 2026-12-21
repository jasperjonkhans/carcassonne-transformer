# Paired baseline duel

## Result: seeds 0–99, both seats

DinoBoard won 200/200 games, 100 in each seat. The mean lead was **61.7 points** (95% paired bootstrap CI 59.3–64.2, 10,000 resamples); the smallest lead was 21. The 14,190 decisions took 169.45 seconds including the engine on an i7-1165G7. Both policies ran on CPU with one inference thread. Local run: `outputs/2026-12-20_19-24-13/`, W&B offline ID `dwr9wdm0`.

| Metric | DinoBoard | ResNet |
| --- | ---: | ---: |
| Score, mean ± standard deviation | 108.90 ± 14.06 | 47.21 ± 13.45 |
| Policy latency, mean | 4.64 ms | 16.55 ms |
| Policy latency, median / p95 | 4.42 / 7.91 ms | 12.97 / 26.05 ms |
| Total policy time per game | 165 ms | 587 ms |
| Meeple placements per game | 18.55 | 10.19 |
| Turns starting with no free meeples | 8.64% | 70.10% |
| Games with no free meeples at least once by own turn 10 | 0 | 161 |

Replaying the recorded actions in SGE reproduced every score. At each selected `(x, y, rotation)` where a meeple action existed, DinoBoard placed one 3,710/6,331 times (58.6%) and ResNet 2,037/2,045 times (99.6%). ResNet's frequent passes were mostly forced by an empty supply (4,974/5,059). These are observations about the two greedy checkpoints, not a causal comparison of network architectures. They differ in training, input features and runtime.

## Reproduction

From the repository root, run `uv run --locked python -m src.learners.baselines` once to fetch and verify the checkpoints. Then:

```sh
uv run --locked --with hydra-core==1.3.8 --with wandb==0.32.0 python experiments/baseline-duel/run.py
```

Hydra overrides such as `first_seed=500 seed_count=2` give a four-game smoke test. Each seed is played twice with the starting seat swapped. Games use competitive SGE scoring and both policies play greedily without search. The 95% interval for the mean score difference resamples seed pairs, not individual games.

The local worker warms both seat orders before measurement. Latency is elapsed time for one `State -> Action` call, including encoding, placement inference and any meeple inference, excluding `Game.step`, startup and logging. ONNX Runtime and PyTorch use one inference thread each by default. These are deployment measurements on each policy's actual turns, not a comparison of forward passes on identical inputs.

Each `outputs/<timestamp>/` contains `resolved.yaml`, per-game `games.csv`, per-decision `turns.csv`, `summary.json` and an offline W&B run. The CSV records each move for deterministic replay. `free` is the acting player's available stock before the move; `score` and `opponent_score` are after the move, including final scoring on the last turn. `no_meeples_pct` counts turns starting with zero free meeples, not all passes.
