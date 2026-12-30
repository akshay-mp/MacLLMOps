"""Immutable identity of the two files vLLM loads as a PEFT adapter."""

import hashlib
from pathlib import Path


ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")


def checkpoint_sha256(folder: Path) -> str:
    digest = hashlib.sha256()
    for name in ADAPTER_FILES:
        path = folder / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Adapter checkpoint is missing a regular {name} file.")
        with path.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").digest()
        digest.update(name.encode("ascii") + b"\0" + checksum)
    return digest.hexdigest()
