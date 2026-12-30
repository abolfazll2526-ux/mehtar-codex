import json
import subprocess
import sys

import pytest


@pytest.mark.parametrize("subcmd", ["analyze", "compare-takes", "propose-cuts", "export", "evaluate"])
def test_unimplemented_phases_report_not_assessed(subcmd: str) -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "mehtar", subcmd],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    payload = json.loads(proc.stdout)
    assert payload["status"] == "NOT_ASSESSED"
