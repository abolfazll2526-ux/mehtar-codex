import hashlib
from pathlib import Path

import pytest

from mehtar.hashing import sha256_file, verify_sha256


def test_sha256_streaming_matches_hashlib(tmp_path: Path) -> None:
    payload = b"mehtar-rush-engine-" * 1500
    f = tmp_path / "sample.bin"
    f.write_bytes(payload)
    expected = hashlib.sha256(payload).hexdigest()
    assert sha256_file(f, chunk_size=256) == expected
    assert verify_sha256(f, expected.upper()) is True
    assert verify_sha256(f, "0" * 64) is False


def test_sha256_missing_or_directory(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        sha256_file(tmp_path / "missing.mp4")
    with pytest.raises(IsADirectoryError):
        sha256_file(tmp_path)
