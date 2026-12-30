"""Ingest and color profile auditing module (Phase 1, Section 1)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import json
import re
import subprocess
import numpy as np

from ..core.buffer import (
    EncodingRange,
    PipelinePath,
    ProfileCategory,
    SceneDisplayState,
)
from ..core.exceptions import (
    AggressiveInverseODTBlockedError,
    InputIntegrityError,
    UnknownProfileTransformBlockedError,
)
from ..core.utils import compute_file_sha256


@dataclass(frozen=True)
class RangeScaleContract:
    """Explicit separation between container Full/Limited range and normalized camera code scale."""

    encoding_range: EncodingRange
    bit_depth: int
    luma_min_code: int
    luma_max_code: int
    chroma_center_code: int
    chroma_scale: int
    code_domain_max: int
    valid_sdi_min_code: int | None
    valid_sdi_max_code: int | None
    camera_normalized_scale_note: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "encoding_range": self.encoding_range.value,
            "bit_depth": self.bit_depth,
            "luma_min_code": self.luma_min_code,
            "luma_max_code": self.luma_max_code,
            "chroma_center_code": self.chroma_center_code,
            "chroma_scale": self.chroma_scale,
            "code_domain_max": self.code_domain_max,
            "valid_sdi_min_code": self.valid_sdi_min_code,
            "valid_sdi_max_code": self.valid_sdi_max_code,
            "camera_normalized_scale_note": self.camera_normalized_scale_note,
        }


def build_range_contract(encoding_range: EncodingRange, bit_depth: int) -> RangeScaleContract:
    """Construct explicit Full/Limited integer-code contract separate from camera log domain."""
    if bit_depth not in (8, 10, 12, 16):
        # Fallback for float/unusual bit depths
        return RangeScaleContract(
            encoding_range=encoding_range,
            bit_depth=bit_depth,
            luma_min_code=0,
            luma_max_code=1,
            chroma_center_code=0,
            chroma_scale=1,
            code_domain_max=1,
            valid_sdi_min_code=None,
            valid_sdi_max_code=None,
            camera_normalized_scale_note="Floating-point or non-standard bit depth; camera code normalization must be declared explicitly.",
        )

    shift = bit_depth - 8
    domain_max = (1 << bit_depth) - 1
    if encoding_range == EncodingRange.LIMITED:
        lmin = 16 << shift
        lmax = 235 << shift
        ccenter = 128 << shift
        cscale = 224 << shift  # 10-bit: 896 (64..960 range, center 512)
        sdi_min = 1 << shift if bit_depth >= 10 else 1
        sdi_max = 254 * (1 << shift) + ((1 << shift) - 1) if bit_depth == 8 else (255 << shift) - (1 << shift)
        if bit_depth == 10:
            sdi_min, sdi_max = 4, 1019
        return RangeScaleContract(
            encoding_range=encoding_range,
            bit_depth=bit_depth,
            luma_min_code=lmin,
            luma_max_code=lmax,
            chroma_center_code=ccenter,
            chroma_scale=cscale,
            code_domain_max=domain_max,
            valid_sdi_min_code=sdi_min,
            valid_sdi_max_code=sdi_max,
            camera_normalized_scale_note=(
                f"LIMITED container range [{lmin}..{lmax}] maps legal 0..1. "
                f"Super-whites exist above {lmax} up to {sdi_max if sdi_max else domain_max}. "
                "Do NOT re-normalize camera Log code values (e.g. Sony S-Log3 95/1023) a second time."
            ),
        )
    return RangeScaleContract(
        encoding_range=encoding_range,
        bit_depth=bit_depth,
        luma_min_code=0,
        luma_max_code=domain_max,
        chroma_center_code=1 << (bit_depth - 1),
        chroma_scale=domain_max,
        code_domain_max=domain_max,
        valid_sdi_min_code=4 if bit_depth == 10 else None,
        valid_sdi_max_code=1019 if bit_depth == 10 else None,
        camera_normalized_scale_note=(
            f"FULL container range [0..{domain_max}] divides by {domain_max} directly for normalized [0, 1] code values. "
            "Distinct from camera Log reflectance mapping."
        ),
    )


@dataclass(frozen=True)
class AdvisoryFinding:
    code: str
    severity: str  # "ADVISORY" | "WARNING" | "BLOCKING"
    message: str
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "evidence": dict(self.evidence),
        }


@dataclass(frozen=True)
class ProfileAuditResult:
    source_path: str
    source_sha256_before: str
    source_sha256_after: str
    input_unmodified: bool
    profile_category: ProfileCategory
    detected_profile_name: str | None
    pipeline_path: PipelinePath
    scene_display_state: SceneDisplayState
    color_space_tag: str | None
    color_transfer_tag: str | None
    color_primaries_tag: str | None
    color_range_tag: str | None
    pix_fmt: str | None
    codec_name: str | None
    bit_depth: int
    width: int
    height: int
    r_frame_rate: str | None
    avg_frame_rate: str | None
    time_base: str | None
    duration_sec: float | None
    nb_frames: int | None
    encoding_range: EncodingRange
    range_contract: RangeScaleContract
    raw_camera_metadata: dict[str, Any]
    tag_cue: ProfileCategory
    filename_cue: ProfileCategory
    histogram_cue: ProfileCategory | None
    evidence_sources: list[str]
    advisories: list[AdvisoryFinding]
    destructive_transform_allowed: bool
    inverse_odt_allowed: bool
    confidence_note: str
    ffprobe_raw: dict[str, Any]

    def to_dict(self, include_ffprobe_raw: bool = False) -> dict[str, Any]:
        d = {
            "source_path": self.source_path,
            "source_sha256_before": self.source_sha256_before,
            "source_sha256_after": self.source_sha256_after,
            "input_unmodified": self.input_unmodified,
            "profile_category": self.profile_category.value,
            "detected_profile_name": self.detected_profile_name,
            "pipeline_path": self.pipeline_path.value,
            "scene_display_state": self.scene_display_state.value,
            "color_space_tag": self.color_space_tag,
            "color_transfer_tag": self.color_transfer_tag,
            "color_primaries_tag": self.color_primaries_tag,
            "color_range_tag": self.color_range_tag,
            "pix_fmt": self.pix_fmt,
            "codec_name": self.codec_name,
            "bit_depth": self.bit_depth,
            "width": self.width,
            "height": self.height,
            "r_frame_rate": self.r_frame_rate,
            "avg_frame_rate": self.avg_frame_rate,
            "time_base": self.time_base,
            "duration_sec": self.duration_sec,
            "nb_frames": self.nb_frames,
            "encoding_range": self.encoding_range.value,
            "range_contract": self.range_contract.to_dict(),
            "raw_camera_metadata": self.raw_camera_metadata,
            "tag_cue": self.tag_cue.value,
            "filename_cue": self.filename_cue.value,
            "histogram_cue": self.histogram_cue.value if self.histogram_cue else None,
            "evidence_sources": list(self.evidence_sources),
            "advisories": [a.to_dict() for a in self.advisories],
            "destructive_transform_allowed": self.destructive_transform_allowed,
            "inverse_odt_allowed": self.inverse_odt_allowed,
            "confidence_note": self.confidence_note,
        }
        if include_ffprobe_raw:
            d["ffprobe_raw"] = self.ffprobe_raw
        return d


_RAW_EXTENSIONS = {".dng", ".braw", ".r3d", ".ari", ".arx", ".crm", ".raw", ".nef", ".cr2", ".cr3", ".arw"}
_EXR_EXTENSIONS = {".exr", ".hdr"}

_FILENAME_PATTERNS: list[tuple[re.Pattern[str], ProfileCategory, str]] = [
    (re.compile(r"slog[-_]?3|s[-_]?gamut3", re.I), ProfileCategory.LOG, "S-Log3"),
    (re.compile(r"slog[-_]?2", re.I), ProfileCategory.LOG, "S-Log2"),
    (re.compile(r"logc[-_]?4|awg[-_]?4", re.I), ProfileCategory.LOG, "ARRI LogC4"),
    (re.compile(r"logc[-_]?3|logc|awg[-_]?3", re.I), ProfileCategory.LOG, "ARRI LogC3"),
    (re.compile(r"v[-_]?log|v[-_]?gamut", re.I), ProfileCategory.LOG, "V-Log"),
    (re.compile(r"clog[-_]?[23]|canon[-_]?log", re.I), ProfileCategory.LOG, "Canon Log"),
    (re.compile(r"log3g10|rwg", re.I), ProfileCategory.LOG, "Log3G10"),
    (re.compile(r"bmdfilm|davinci[-_]?int", re.I), ProfileCategory.LOG, "BMDFilm/DaVinci Intermediate"),
    (re.compile(r"apple[-_]?log", re.I), ProfileCategory.LOG, "Apple Log"),
    (re.compile(r"\bhlg\b|arib[-_]?std[-_]?b67", re.I), ProfileCategory.HLG, "HLG"),
    (re.compile(r"\braw\b|bayer|dng", re.I), ProfileCategory.RAW, "RAW"),
    (re.compile(r"rec\.?709|bt\.?709|\bsdr\b|\bsrgb\b", re.I), ProfileCategory.SDR, "Rec.709 SDR"),
    (re.compile(r"acescg|aces2065|linear", re.I), ProfileCategory.SCENE_LINEAR, "Scene-Linear"),
]


def _infer_bit_depth(stream: dict[str, Any]) -> int:
    raw_bits = stream.get("bits_per_raw_sample")
    if raw_bits and str(raw_bits).isdigit():
        return int(raw_bits)
    pix_fmt = (stream.get("pix_fmt") or "").lower()
    if "f32" in pix_fmt or "float" in pix_fmt:
        return 32
    if "16" in pix_fmt or "48" in pix_fmt or "64" in pix_fmt:
        return 16
    if "12" in pix_fmt:
        return 12
    if "10" in pix_fmt:
        return 10
    if "8" in pix_fmt or pix_fmt in ("yuv420p", "yuv422p", "yuv444p", "rgb24", "bgr24"):
        return 8
    return 8


def _infer_range(stream: dict[str, Any]) -> EncodingRange:
    r = (stream.get("color_range") or "").lower()
    if r in ("tv", "mpeg", "limited"):
        return EncodingRange.LIMITED
    if r in ("pc", "jpeg", "full"):
        return EncodingRange.FULL
    pix_fmt = (stream.get("pix_fmt") or "").lower()
    if "f32" in pix_fmt:
        return EncodingRange.SCENE_UNBOUNDED
    return EncodingRange.UNKNOWN


def _infer_filename_cue(path: Path) -> tuple[ProfileCategory, str | None]:
    ext = path.suffix.lower()
    if ext in _RAW_EXTENSIONS:
        return ProfileCategory.RAW, ext.lstrip(".").upper()
    if ext in _EXR_EXTENSIONS:
        return ProfileCategory.SCENE_LINEAR, ext.lstrip(".").upper()
    stem = path.name
    for pat, cat, name in _FILENAME_PATTERNS:
        if pat.search(stem):
            return cat, name
    return ProfileCategory.UNKNOWN, None


def _infer_tag_cue(
    stream: dict[str, Any],
    camera_meta: dict[str, Any],
) -> tuple[ProfileCategory, str | None]:
    trc = (stream.get("color_transfer") or "").lower()
    prim = (stream.get("color_primaries") or "").lower()
    csp = (stream.get("color_space") or "").lower()
    meta_blob = " ".join(str(v) for v in camera_meta.values()).lower()

    if any(k in meta_blob for k in ("slog3", "s-log3", "logc3", "logc4", "v-log", "vlog", "clog2", "clog3", "log3g10", "apple log", "bmdfilm")):
        return ProfileCategory.LOG, f"metadata:{meta_blob[:64]}"
    if trc == "arib-std-b67":
        return ProfileCategory.HLG, "ARIB STD-B67 (HLG)"
    if trc in ("bt709", "iec61966-2-1", "gamma22", "gamma24", "smpte170m"):
        return ProfileCategory.SDR, f"transfer={trc}/primaries={prim or 'unset'}/matrix={csp or 'unset'}"
    if trc == "linear":
        return ProfileCategory.SCENE_LINEAR, "transfer=linear"
    if (stream.get("codec_name") or "").lower() in ("exr",):
        return ProfileCategory.SCENE_LINEAR, "codec=exr"
    return ProfileCategory.UNKNOWN, None


def _infer_histogram_cue(luma_sample: np.ndarray | None) -> tuple[ProfileCategory | None, dict[str, float]]:
    """Heuristic-only histogram cue; NEVER treated as conclusive proof."""
    if luma_sample is None or luma_sample.size == 0:
        return None, {}
    y = np.asarray(luma_sample, dtype=np.float64)
    y = y[np.isfinite(y)]
    if y.size == 0:
        return None, {}
    p01, p05, p50, p95, p99 = (float(v) for v in np.percentile(y, [1, 5, 50, 95, 99]))
    stats = {
        "p01": p01,
        "p05": p05,
        "p50": p50,
        "p95": p95,
        "p99": p99,
        "spread_p05_p95": p95 - p05,
    }
    # Typical camera Log (normalized [0,1]) lifts black (~0.08-0.14) and caps white (~0.58-0.85)
    if p01 >= 0.06 and p99 <= 0.88 and (p95 - p05) < 0.65:
        return ProfileCategory.LOG, stats
    if p01 < 0.05 and p99 > 0.88:
        return ProfileCategory.SDR, stats
    return ProfileCategory.UNKNOWN, stats


def run_ffprobe(media_path: str | Path) -> dict[str, Any]:
    path = Path(media_path)
    if not path.exists():
        raise FileNotFoundError(f"Media file not found: {path}")
    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed (rc={proc.returncode}): {proc.stderr.strip()}")
    return json.loads(proc.stdout or "{}")


def audit_media_profile(
    media_path: str | Path,
    *,
    luma_sample_normalized: np.ndarray | None = None,
    declared_profile: ProfileCategory | None = None,
    declared_profile_name: str | None = None,
    ffprobe_data_override: dict[str, Any] | None = None,
) -> ProfileAuditResult:
    """Audit a media file read-only using ffprobe + metadata + advisory cues.

    Tags, filenames, and histograms are NEVER treated as conclusive proof on their own;
    conflicts are explicitly logged as ADVISORY findings. Unknown profiles block
    destructive transforms.
    """
    path = Path(media_path)
    sha_before = compute_file_sha256(path)
    ffprobe_raw = ffprobe_data_override if ffprobe_data_override is not None else run_ffprobe(path)
    sha_after = compute_file_sha256(path)
    unmodified = sha_before == sha_after
    if not unmodified:
        raise InputIntegrityError(f"Input file changed during read-only audit: {path}")

    streams = ffprobe_raw.get("streams") or []
    vstream = next((s for s in streams if s.get("codec_type") == "video"), {})
    fmt = ffprobe_raw.get("format") or {}

    combined_tags: dict[str, Any] = {}
    if isinstance(fmt.get("tags"), dict):
        combined_tags.update({f"format.{k}": v for k, v in fmt["tags"].items()})
    if isinstance(vstream.get("tags"), dict):
        combined_tags.update({f"stream.{k}": v for k, v in vstream["tags"].items()})

    camera_keys = (
        "make", "model", "camera", "gamma", "log", "profile", "color", "lut",
        "encoder", "software", "com.apple", "com.sony", "arri", "panasonic", "canon",
        "red", "bmd", "blackmagic", "aces", "transfer", "primaries",
    )
    camera_meta = {
        k: v for k, v in combined_tags.items()
        if any(ck in k.lower() or ck in str(v).lower() for ck in camera_keys)
    }

    bit_depth = _infer_bit_depth(vstream)
    enc_range = _infer_range(vstream)
    range_contract = build_range_contract(enc_range, bit_depth)

    tag_cue, tag_name = _infer_tag_cue(vstream, camera_meta)
    fn_cue, fn_name = _infer_filename_cue(path)
    hist_cue, hist_stats = _infer_histogram_cue(luma_sample_normalized)

    advisories: list[AdvisoryFinding] = []
    evidence_sources: list[str] = []

    if tag_cue != ProfileCategory.UNKNOWN:
        evidence_sources.append(f"container/stream metadata tag ({tag_cue.value}: {tag_name})")
    if fn_cue != ProfileCategory.UNKNOWN:
        evidence_sources.append(f"filename heuristic ({fn_cue.value}: {fn_name})")
    if hist_cue is not None:
        evidence_sources.append(f"signal histogram heuristic ({hist_cue.value})")

    # Record explicit advisories for conflicts
    cues_non_unknown = {
        "tag": tag_cue,
        "filename": fn_cue,
    }
    if hist_cue is not None and hist_cue != ProfileCategory.UNKNOWN:
        cues_non_unknown["histogram"] = hist_cue

    distinct_cues = {c for c in cues_non_unknown.values() if c != ProfileCategory.UNKNOWN}
    if len(distinct_cues) > 1:
        advisories.append(
            AdvisoryFinding(
                code="PROFILE_CUE_CONFLICT",
                severity="ADVISORY",
                message=(
                    "Conflicting profile cues detected between metadata tags, filename, and/or histogram. "
                    "None of these cues alone is conclusive proof; manual camera-sheet verification required."
                ),
                evidence={
                    "cues": {k: v.value for k, v in cues_non_unknown.items()},
                    "tag_name": tag_name,
                    "filename_name": fn_name,
                    "histogram_stats": hist_stats,
                },
            )
        )

    # Check primaries vs transfer tag internal conflict
    prim_tag = (vstream.get("color_primaries") or "").lower()
    trc_tag = (vstream.get("color_transfer") or "").lower()
    if prim_tag == "bt2020" and trc_tag == "bt709":
        advisories.append(
            AdvisoryFinding(
                code="TAG_PRIMARIES_TRANSFER_MISMATCH",
                severity="ADVISORY",
                message="Stream reports BT.2020 primaries with BT.709 transfer tag; verify camera output encoding.",
                evidence={"color_primaries": prim_tag, "color_transfer": trc_tag},
            )
        )

    if enc_range == EncodingRange.UNKNOWN:
        advisories.append(
            AdvisoryFinding(
                code="RANGE_TAG_MISSING",
                severity="ADVISORY",
                message="Container color_range tag is missing/unknown; Full vs Limited scaling must not be guessed.",
                evidence={"pix_fmt": vstream.get("pix_fmt")},
            )
        )

    # Check filename claiming Log/RAW while container claims SDR (common camera trap)
    if fn_cue in (ProfileCategory.LOG, ProfileCategory.RAW) and tag_cue == ProfileCategory.SDR:
        advisories.append(
            AdvisoryFinding(
                code="FILENAME_LOG_VS_TAG_SDR",
                severity="ADVISORY",
                message="Filename suggests LOG/RAW while container tags claim SDR; cameras often write BT.709 tags on Log clips.",
                evidence={"filename_cue": fn_cue.value, "tag_cue": tag_cue.value, "tag_detail": tag_name},
            )
        )

    # Resolve profile category conservatively (fail closed when ambiguous!)
    if declared_profile is not None:
        final_cat = declared_profile
        final_name = declared_profile_name or declared_profile.value
        evidence_sources.append(f"explicit caller declaration ({final_cat.value})")
        confidence_note = (
            "Explicit caller-declared profile used; any metadata/filename/histogram discrepancies remain ADVISORY."
        )
    elif len(distinct_cues) > 1:
        # Conflict between cues -> keep UNKNOWN to block destructive transforms!
        final_cat = ProfileCategory.UNKNOWN
        final_name = None
        confidence_note = (
            "Blocked destructive resolution due to conflicting cues. "
            "Provide explicit verified camera profile to proceed with SCENE_REFERRED transforms."
        )
    elif tag_cue != ProfileCategory.UNKNOWN:
        final_cat = tag_cue
        final_name = tag_name
        confidence_note = (
            "Inferred from container/stream tags only (ADVISORY: tags are not conclusive proof without camera provenance)."
        )
        advisories.append(
            AdvisoryFinding(
                code="TAG_ONLY_PROVENANCE",
                severity="ADVISORY",
                message="Profile derived from file tags only; verify against camera recording metadata/sidecar.",
                evidence={"tag_cue": tag_cue.value, "tag_name": tag_name},
            )
        )
    else:
        # Filename or histogram alone MUST NEVER authorize destructive transforms!
        final_cat = ProfileCategory.UNKNOWN
        final_name = None
        confidence_note = (
            "Profile is UNKNOWN (filename and histogram alone cannot establish camera profile). "
            "Destructive transforms are BLOCKED."
        )
        if fn_cue != ProfileCategory.UNKNOWN or (hist_cue is not None and hist_cue != ProfileCategory.UNKNOWN):
            advisories.append(
                AdvisoryFinding(
                    code="NON_CONCLUSIVE_CUE_ONLY",
                    severity="BLOCKING",
                    message="Only filename or histogram cues were found; refusing to assume camera profile.",
                    evidence={"filename_cue": fn_cue.value, "histogram_cue": hist_cue.value if hist_cue else None},
                )
            )

    # Determine pipeline path & strict transform permissions
    if final_cat in (ProfileCategory.LOG, ProfileCategory.RAW, ProfileCategory.HLG, ProfileCategory.SCENE_LINEAR):
        pipeline_path = PipelinePath.SCENE_REFERRED
        sds = SceneDisplayState.SCENE_REFERRED
        destructive_allowed = True
        inverse_odt_allowed = False
    elif final_cat == ProfileCategory.SDR:
        pipeline_path = PipelinePath.SAFE_SDR
        sds = SceneDisplayState.DISPLAY_REFERRED
        destructive_allowed = True
        inverse_odt_allowed = False  # Aggressive Inverse ODT on compressed SDR is ALWAYS forbidden
    else:
        pipeline_path = PipelinePath.BLOCKED_UNKNOWN
        sds = SceneDisplayState.UNKNOWN
        destructive_allowed = False
        inverse_odt_allowed = False
        advisories.append(
            AdvisoryFinding(
                code="UNKNOWN_PROFILE_TRANSFORM_BLOCKED",
                severity="BLOCKING",
                message="Destructive color transforms are blocked because profile_category is UNKNOWN.",
                evidence={"pipeline_path": pipeline_path.value},
            )
        )

    duration = None
    if fmt.get("duration") is not None:
        try:
            duration = float(fmt["duration"])
        except ValueError:
            duration = None

    nb_frames = None
    if vstream.get("nb_frames") is not None and str(vstream["nb_frames"]).isdigit():
        nb_frames = int(vstream["nb_frames"])

    return ProfileAuditResult(
        source_path=str(path),
        source_sha256_before=sha_before,
        source_sha256_after=sha_after,
        input_unmodified=unmodified,
        profile_category=final_cat,
        detected_profile_name=final_name,
        pipeline_path=pipeline_path,
        scene_display_state=sds,
        color_space_tag=vstream.get("color_space"),
        color_transfer_tag=vstream.get("color_transfer"),
        color_primaries_tag=vstream.get("color_primaries"),
        color_range_tag=vstream.get("color_range"),
        pix_fmt=vstream.get("pix_fmt"),
        codec_name=vstream.get("codec_name"),
        bit_depth=bit_depth,
        width=int(vstream.get("width") or 0),
        height=int(vstream.get("height") or 0),
        r_frame_rate=vstream.get("r_frame_rate"),
        avg_frame_rate=vstream.get("avg_frame_rate"),
        time_base=vstream.get("time_base"),
        duration_sec=duration,
        nb_frames=nb_frames,
        encoding_range=enc_range,
        range_contract=range_contract,
        raw_camera_metadata=camera_meta,
        tag_cue=tag_cue,
        filename_cue=fn_cue,
        histogram_cue=hist_cue,
        evidence_sources=evidence_sources,
        advisories=advisories,
        destructive_transform_allowed=destructive_allowed,
        inverse_odt_allowed=inverse_odt_allowed,
        confidence_note=confidence_note,
        ffprobe_raw=ffprobe_raw,
    )


def require_destructive_transform_allowed(audit: ProfileAuditResult) -> None:
    """Block destructive color transforms when profile is UNKNOWN."""
    if not audit.destructive_transform_allowed or audit.profile_category == ProfileCategory.UNKNOWN:
        raise UnknownProfileTransformBlockedError(
            f"Destructive transform blocked for '{audit.source_path}': profile is UNKNOWN. "
            f"Note: {audit.confidence_note}"
        )


def block_aggressive_inverse_odt(audit_or_category: ProfileAuditResult | ProfileCategory) -> None:
    """Forbid aggressive Inverse ODT on compressed SDR files."""
    cat = (
        audit_or_category.profile_category
        if isinstance(audit_or_category, ProfileAuditResult)
        else audit_or_category
    )
    if cat == ProfileCategory.SDR:
        raise AggressiveInverseODTBlockedError(
            "Aggressive Inverse ODT on compressed SDR input is forbidden in MEHTAR. "
            "Use the SAFE_SDR display-referred pipeline instead."
        )
    if cat == ProfileCategory.UNKNOWN:
        raise UnknownProfileTransformBlockedError(
            "Inverse ODT is blocked on UNKNOWN profile input."
        )
