import json
import subprocess
import sys
from pathlib import Path

import pytest

from mehtar.media_probe import probe_media


def test_missing_media_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        probe_media(tmp_path / "does_not_exist.mp4")


def test_cli_ingest_missing_dir_fails_cleanly(tmp_path: Path) -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "mehtar",
            "ingest",
            "--input-dir",
            str(tmp_path / "nonexistent"),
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


def test_cli_ingest_empty_dir_fails_cleanly(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "mehtar",
            "ingest",
            "--input-dir",
            str(empty),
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
