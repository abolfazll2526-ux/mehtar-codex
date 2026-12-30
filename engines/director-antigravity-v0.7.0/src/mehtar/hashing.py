"""Streaming SHA-256 hashing and file integrity verification."""

from __future__ import annotations

import hashlib
from pathlib import Path

DEFAULT_CHUNK_SIZE = 1024 * 1024  # 1 MiB


def sha256_file(path: Path, chunk_size: int = DEFAULT_CHUNK_SIZE) -> str:
    """Compute lowercase hex SHA-256 digest of a file without loading it fully into RAM."""
    if not path.exists():
        raise FileNotFoundError(f"Input file does not exist: {path}")
    if not path.is_file():
        raise IsADirectoryError(f"Input path is not a regular file: {path}")

    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def verify_sha256(path: Path, expected_sha256: str) -> bool:
    """Verify a file matches an expected SHA-256 digest (case-insensitive)."""
    actual = sha256_file(path)
    return actual.lower() == expected_sha256.strip().lower()
