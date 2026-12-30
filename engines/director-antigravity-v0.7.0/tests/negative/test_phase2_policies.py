from pathlib import Path

import pytest
import yaml

from mehtar.speech.pipeline import run_phase2_speech_pipeline


def test_pipeline_blocks_pyannote_and_gemini_reference(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"sources": []}', encoding="utf-8")

    cfg_py = tmp_path / "bad_pyannote.yaml"
    cfg_py.write_text(yaml.safe_dump({"allow_pyannote": True}), encoding="utf-8")
    with pytest.raises(ValueError, match="Pyannote"):
        run_phase2_speech_pipeline(manifest, cfg_py, tmp_path / "out")

    cfg_gem = tmp_path / "bad_gemini.yaml"
    cfg_gem.write_text(yaml.safe_dump({"allow_gemini_as_reference": True}), encoding="utf-8")
    with pytest.raises(ValueError, match="Gemini"):
        run_phase2_speech_pipeline(manifest, cfg_gem, tmp_path / "out")
