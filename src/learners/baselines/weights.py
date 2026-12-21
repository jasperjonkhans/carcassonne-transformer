"""Pinned baseline artifacts. Policy calls never access the network."""

from hashlib import sha256
from pathlib import Path

DIRECTORY = Path(__file__).resolve().parents[3] / "checkpoints"
MODELS = {
    "carcassonne_tok_2p.onnx": (
        "https://raw.githubusercontent.com/Dino-Board/DinoBoard/e0125062aa3344650e97f0f0a59f14d501c356fc/games/carcassonne/model/carcassonne_tok_2p.onnx",
        "8daad9355d9afce1befd4ebde2081f86cf6a3169d7d12a621d1252409024fa1c",
    ),
    "iter_06.pt": (
        "https://github.com/dentaljosh/carcassone/releases/download/bootstrap-v1/iter_06.pt",
        "23c1e49cb044c0782836cf69cda3b0c44350fffa416c8bb234340e08433cb229",
    ),
}


def weights(name: str) -> bytes:
    path = DIRECTORY / name
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run uv run python -m src.learners.baselines"
        )
    data = path.read_bytes()
    if sha256(data).hexdigest() != MODELS[name][1]:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return data
