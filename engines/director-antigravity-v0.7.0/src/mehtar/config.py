"""YAML configuration loader for Mehtar Rush Intelligence Engine."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class MehtarConfig:
    raw: dict[str, Any]
    source_path: Path

    @property
    def proxy_width(self) -> int:
        return int(self.raw.get("ingest", {}).get("proxy", {}).get("max_width", 540))

    @property
    def proxy_height(self) -> int:
        return int(self.raw.get("ingest", {}).get("proxy", {}).get("max_height", 960))

    @property
    def proxy_crf(self) -> int:
        return int(self.raw.get("ingest", {}).get("proxy", {}).get("crf", 28))

    @property
    def proxy_preset(self) -> str:
        return str(self.raw.get("ingest", {}).get("proxy", {}).get("preset", "veryfast"))

    @property
    def proxy_gop(self) -> int:
        return int(self.raw.get("ingest", {}).get("proxy", {}).get("gop", 25))

    @property
    def proxy_enabled(self) -> bool:
        return bool(self.raw.get("ingest", {}).get("proxy", {}).get("enabled", True))

    @property
    def audio_sample_rate(self) -> int:
        return int(self.raw.get("ingest", {}).get("audio", {}).get("sample_rate", 16000))

    @property
    def audio_channels(self) -> int:
        return int(self.raw.get("ingest", {}).get("audio", {}).get("channels", 1))

    @property
    def pts_tolerance_ms(self) -> float:
        return float(self.raw.get("ingest", {}).get("timebase", {}).get("pts_tolerance_ms", 1.0))

    @property
    def av_sync_warn_ms(self) -> float:
        return float(self.raw.get("ingest", {}).get("av_sync", {}).get("warn_offset_ms", 40.0))

    @property
    def av_sync_fail_ms(self) -> float:
        return float(self.raw.get("ingest", {}).get("av_sync", {}).get("fail_offset_ms", 120.0))

    @property
    def extract_evidence_frames(self) -> bool:
        return bool(self.raw.get("ingest", {}).get("evidence", {}).get("extract_keyframes", True))


def load_config(config_path: Path) -> MehtarConfig:
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Config file must contain a YAML mapping: {config_path}")
    return MehtarConfig(raw=data, source_path=config_path.resolve())
