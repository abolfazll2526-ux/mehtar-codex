import json
import subprocess
import sys
from pathlib import Path

from mehtar.hashing import sha256_file


def test_corrupt_mp4_fails_without_mutation(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    bad_file = raw / "C9999-CORRUPT.mp4"
    bad_file.write_bytes(b"NOT_A_REAL_MP4_HEADER_" * 100)
    before = sha256_file(bad_file)

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "mehtar",
            "ingest",
            "--input-dir",
            str(raw),
            "--out-dir",
            str(tmp_path / "out"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    payload = json.loads(proc.stderr)
    assert payload["status"] == "FAILED"
    assert sha256_file(bad_file) == before
