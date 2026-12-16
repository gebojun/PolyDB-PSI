"""Fetch the exact Prior Labs regression checkpoint used for the paper."""

import hashlib
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from .config import CHECKPOINT, CHECKSUM

REVISION = "24a16a89d245878b846555110985634aa2e656d7"
URL = f"https://huggingface.co/Prior-Labs/tabpfn_3/resolve/{REVISION}/{CHECKPOINT.name}"


def check_weights(path):
    """Reject a partial file, a pointer or another version of the regressor."""
    if not path.is_file():
        raise FileNotFoundError("Run python -m scripts.download_tabpfn first.")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != CHECKSUM:
            raise ValueError(
                f"SHA-256 mismatch for {path}. Check the file before continuing."
            )


def download(destination=CHECKPOINT):
    """Reuse local weights or fetch the pinned revision once."""
    if destination.exists():
        return check_weights(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as directory:
        temporary = Path(directory) / "checkpoint.part"
        with urlopen(URL, timeout=120) as source, temporary.open("wb") as target:
            copyfileobj(source, target)
        check_weights(temporary)
        destination.hardlink_to(temporary)  # Never overwrite an existing checkpoint.


if __name__ == "__main__":
    download()
    print(f"Verified {CHECKPOINT.name} (SHA-256 {CHECKSUM})")
