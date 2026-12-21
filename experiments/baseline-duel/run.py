"""Run from the repo root: uv run --with hydra-core --with wandb python experiments/baseline-duel/run.py"""

import csv
import json
from pathlib import Path
import sys
from time import perf_counter_ns, process_time_ns

import hydra
from omegaconf import OmegaConf


def claim_type(action, spec):
    if action.area == -1:
        return "pass"
    if action.area == 12:
        return "monastery"
    edge = spec.edges[(action.area // 3 + action.rotation) % 4]
    if edge == "C":
        return "city"
    return "road" if edge == "R" and action.area % 3 == 1 else "field"


def play(seed, seats, policies):
    from carcassonne import Game, tile_types

    game = Game(seed)
    types = tile_types()
    moves = []
    while not game.state.done:
        state = game.state
        seat = state.player
        name = seats[seat]
        policy = policies[name]
        cpu = process_time_ns()
        start = perf_counter_ns()
        action = policy(state)
        elapsed = perf_counter_ns() - start
        cpu = process_time_ns() - cpu
        after = game.step(action)
        moves.append(
            dict(
                seed=seed,
                first=seats[0],
                turn=len(moves) + 1,
                seat=seat,
                policy=name,
                tile=state.tile,
                legal=len(state.actions),
                free=state.meeples[seat],
                x=action.x,
                y=action.y,
                rotation=action.rotation,
                area=action.area,
                claim=claim_type(action, types[state.tile]),
                score=after.scores[seat],
                opponent_score=after.scores[1 - seat],
                policy_ms=elapsed / 1e6,
                cpu_ms=cpu / 1e6,
            )
        )
    scores = game.state.scores
    result = dict(
        seed=seed, first=seats[0], turns=len(moves), discarded=len(game.state.discarded)
    )
    for i, name in enumerate(seats):
        diff = scores[i] - scores[1 - i]
        timings = [m["policy_ms"] for m in moves if m["seat"] == i]
        result[name + "_score"] = scores[i]
        result[name + "_margin"] = diff
        result[name + "_win"] = int(diff > 0)
        result[name + "_mean_ms"] = sum(timings) / len(timings)
    return result, moves


def benchmark(cfg):
    import torch

    torch.set_num_threads(cfg["torch_threads"])
    policies = {
        name: hydra.utils.get_method(path) for name, path in cfg["policies"].items()
    }
    names = tuple(policies)
    for order in (names, names[::-1]):
        play(cfg["warmup_seed"], order, policies)
    games, turns = [], []
    start = perf_counter_ns()
    for i in range(cfg["seed_count"]):
        # Alternate which seating runs first to balance slow timing drift.
        orders = (names, names[::-1])
        for order in orders if i % 2 == 0 else orders[::-1]:
            game, moves = play(cfg["first_seed"] + i, order, policies)
            games.append(game)
            turns.extend(moves)
        if (i + 1) % 10 == 0:
            print(
                f"{len(games)} games, {(perf_counter_ns() - start) / 1e9:.1f} s",
                flush=True,
            )
    return games, turns, (perf_counter_ns() - start) / 1e9


def main():
    from src.metrics.duel import summarize
    from src.runner import Runner

    # Use Compose: Hydra's CLI help formatter is incompatible with Python 3.14.
    with hydra.initialize(version_base="1.3", config_path="."):
        config = hydra.compose(config_name="config", overrides=sys.argv[1:])
        cfg = OmegaConf.to_container(config, resolve=True)
    out = Path(cfg["output_dir"]).resolve()
    out.mkdir(parents=True)
    OmegaConf.save(cfg, out / "resolved.yaml")
    with Runner() as runner:
        games, turns, seconds = runner.submit(benchmark, {"cfg": cfg}).result()
    summary = summarize(
        games, turns, cfg["policies"], cfg["bootstrap_seed"], cfg["bootstrap_samples"]
    )
    summary["wall_seconds"] = seconds
    for filename, rows in (("games.csv", games), ("turns.csv", turns)):
        with (out / filename).open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    text = json.dumps(summary, indent=2)
    (out / "summary.json").write_text(text + "\n")
    print(out, text, sep="\n", flush=True)

    # Keep tracking and serialization off the timed path.
    import wandb

    with wandb.init(
        **cfg["tracking"],
        dir=str(out),
        config=cfg,
        tags=["greedy", "sge-carcassonne", *cfg["policies"]],
    ) as run:
        run.save(str(out / "resolved.yaml"), base_path=str(out))
        for game in games:
            run.log(game)
        run.summary.update(summary)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    main()
