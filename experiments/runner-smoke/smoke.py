"""One local game in a spawned worker; no training, network or tracking."""

from pathlib import Path
from random import Random
import sys


def play(seed):
    from carcassonne import Game

    game = Game(seed)
    rng = Random(seed)
    while not game.state.done:
        game.step(rng.choice(game.state.actions))
    return game.state.scores


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.runner import Runner

    with Runner() as runner:
        job = runner.submit(play, kwargs={"seed": 9})
        scores = job.result(timeout=30)
        assert scores == (16, 16), scores
        print(f"Local SGE game OK: {scores}")
