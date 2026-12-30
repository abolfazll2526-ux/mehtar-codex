"""Pydantic v2 JSON schemas exported to schemas/."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal
from pydantic import BaseModel, Field

from ..core.utils import write_json


class TransformFlagsSchema(BaseModel):
    idt_applied: bool
    odt_applied: bool
    linearized: bool
    rgc_applied: bool
    rgc_mode: str | None = None
    black_offset_normalized: bool
    inverse_odt_applied: bool


class FrameTimingSchema(BaseModel):
    source_path: str
    source_sha256: str | None
    frame_index: int
    pts: int | None
    pts_time_sec: float | None
    time_base: str | None
    fps: str | None
    fps_float: float | None
    width: int
    height: int


class ColorBufferMetadataSchema(BaseModel):
    engine: str
    engine_version: str
    color_space: str
    primaries: str
    transfer_function: str
    encoding_range: Literal["full", "limited", "scene_unbounded", "display_0_1", "raw_code", "unknown"]
    bit_depth: str
    scene_display_state: Literal["SCENE_REFERRED", "DISPLAY_REFERRED", "PERCEPTUAL", "UNKNOWN"]
    transform_version: str
    profile_category: Literal["LOG", "RAW", "HLG", "SDR", "SCENE_LINEAR", "UNKNOWN"]
    pipeline_path: Literal["SCENE_REFERRED", "SAFE_SDR", "BLOCKED_UNKNOWN"]
    raw_encoding_ceiling: float | None
    flags: TransformFlagsSchema
    timing: FrameTimingSchema
    operation_history: list[dict[str, Any]]
    metadata_extra: dict[str, Any]


class ProfileAuditSchema(BaseModel):
    source_path: str
    source_sha256_before: str
    source_sha256_after: str
    input_unmodified: bool
    profile_category: Literal["LOG", "RAW", "HLG", "SDR", "SCENE_LINEAR", "UNKNOWN"]
    detected_profile_name: str | None
    pipeline_path: Literal["SCENE_REFERRED", "SAFE_SDR", "BLOCKED_UNKNOWN"]
    encoding_range: str
    range_contract: dict[str, Any]
    tag_cue: str
    filename_cue: str
    histogram_cue: str | None
    advisories: list[dict[str, Any]]
    destructive_transform_allowed: bool
    inverse_odt_allowed: bool
    confidence_note: str


class ProtectionEntrySchema(BaseModel):
    category: Literal["skin", "product", "logo", "brand_color", "intentional_lighting", "critical_color_info"]
    state: Literal["VERIFIED_PRESENT", "VERIFIED_ABSENT", "UNKNOWN"]
    has_mask: bool
    mask_source: str | None = None
    mask_method: str | None = None
    mask_verifier: str | None = None
    mask_coverage: float = Field(ge=0.0, le=1.0)
    mask_full_protected_pixels: int = Field(ge=0)
    absence_evidence: str | None = None
    absence_verifier: str | None = None
    tracking_quality: Literal["NOT_ASSESSED"] = "NOT_ASSESSED"


class ProtectionBundleSchema(BaseModel):
    entries: dict[str, ProtectionEntrySchema]
    tracking_quality: Literal["NOT_ASSESSED"] = "NOT_ASSESSED"
    tracking_note: str


class TechniqueEntrySchema(BaseModel):
    id: str
    chapter: str
    name: str
    status: Literal["EXECUTED_PASS", "EXECUTED_FAIL", "UNTESTED", "NOT_ASSESSED"]
    implementation_ref: str
    evidence_ref: str
    notes: str


class LimitationEntrySchema(BaseModel):
    id: str
    severity: Literal["CRITICAL", "HIGH", "MEDIUM", "LOW", "SCOPE_DEFERRED"]
    area: str
    description: str
    mitigation_or_next_phase: str


def export_all_schemas(out_dir: str | Path) -> list[str]:
    base = Path(out_dir)
    base.mkdir(parents=True, exist_ok=True)
    models = {
        "color_buffer_metadata.schema.json": ColorBufferMetadataSchema,
        "profile_audit.schema.json": ProfileAuditSchema,
        "protection_bundle.schema.json": ProtectionBundleSchema,
        "technique_entry.schema.json": TechniqueEntrySchema,
        "limitation_entry.schema.json": LimitationEntrySchema,
    }
    paths: list[str] = []
    for fname, model in models.items():
        p = write_json(base / fname, model.model_json_schema())
        paths.append(str(p))
    return paths
