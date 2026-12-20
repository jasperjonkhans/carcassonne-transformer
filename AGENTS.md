# Research experiments

## Layout

- `experiments/<id>/`: experiment-specific code and Hydra configs.
- `src/metrics/`: reusable metrics and the metric resolver.
- `src/learners/`: reusable learning algorithms, grouped by family (e.g. `rl/ppo.py`, `transformers/`).
- `src/data_gen/`: supervised data generation and environments.
- `src/runner.py`: run compute-heavy training and evaluation here.

Put reusable code in `src/` even on first use. Make shared changes needed for the experiment without separate approval.

## Implementation

- Put hyperparameters and component choices in Hydra, not Python. Make optimizers, metrics, learners, and model architectures swappable through config without speculative abstractions.
- Reuse repo code and library APIs. Use PyTorch, Hugging Face Transformers, and `metaoptimize` as appropriate.
- Keep training code minimal. Comment non-obvious algorithm logic; skip redundant checks on trusted inputs and workflow gates such as Git commit checks.
- For autonomous runs, use small smoke tests to check estimated runtime and resource use against the run budget. Do not enforce budget or run-policy limits in training code.
- Create worktrees only on request, at `../<repo_name>__worktrees/<branch_name>` relative to the repo root.

## Run tracking

- Use W&B for run tracking and plots. No MLflow or plotting notebooks.
- Log metrics and seeds to W&B. Save each run’s resolved Hydra config under its experiment directory and in W&B.
- Tag W&B runs by algorithm, model, environment, and tuned parameter names (e.g. `ppo`, `cnn_small`, `cartpole-v1`, `meta-lr`, `meta-gamma`, `meta-lambda`).
