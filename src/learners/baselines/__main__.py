"""Download the original checkpoints, checking their SHA-256 before use."""

from torch.hub import download_url_to_file

from .weights import DIRECTORY, MODELS, weights

DIRECTORY.mkdir(exist_ok=True)
for name, (url, digest) in MODELS.items():
    path = DIRECTORY / name
    if path.exists():
        weights(name)
    else:
        download_url_to_file(url, str(path), hash_prefix=digest)
    print(path)
