"""Explicit, fail-closed adapter bridge between MEHTAR v1.1.0 ColorBuffer and Chapter 3 v0.1.0 ColorBuffer.

This module intentionally does NOT pretend the two dataclasses are one unified type.
It enforces strict field-by-field mapping, preserves exact rational timestamps (including
negative valid PTS), keeps container SHA-256 (`source_sha256`) strictly distinct from
frame pixel SHA-256 (`ingest_frame_sha256`), never fabricates hard-clip or ingest
attestations, and preserves full audit provenance in both directions.
"""

from __future__ import annotations

from dataclasses import asdict
from fractions import Fraction
import hmac
from typing import Any, Mapping, Optional

import numpy as np

from mehtar_color.core.buffer import (
    ColorBuffer as Ch12ColorBuffer,
    ENGINE_VERSION as CH12_ENGINE_VERSION,
    EncodingRange,
    FrameTiming,
    OperationRecord,
    PipelinePath,
    ProfileCategory,
    SceneDisplayState,
    TransformFlags,
    compute_pre_clamp_stats,
)
from mehtar_color.perceptual_analysis.models import DisplaySpec as Ch2DisplaySpec

from mehtar_ch3_v32_p1_3_core import (
    BufferColorSpace,
    BufferDomain,
    BufferEligibility,
    ColorBuffer as Ch3ColorBuffer,
    ColorSpaceContractError,
    ContractValidationError,
    DisplaySpecV01,
    HardClipEvidence,
    HardClipStatus,
    IngestAttestationRecord,
    MaskIntegrityError,
    TimestampContract,
    compute_array_sha256,
)

# Machine-readable mapping matrix (mirrors Persian report table in reports_p1_5/)
COLOR_BUFFER_FIELD_MAPPING_MATRIX: tuple[dict[str, str], ...] = (
    {
        "dimension": "pixels",
        "v110_field": "data: ndarray (H,W,3)",
        "ch3_field": "data: float32 read-only ndarray (H,W,3)",
        "rule": "Require finite float32 (H,W,3); block silent lossy truncation from other dtypes.",
    },
    {
        "dimension": "color_state",
        "v110_field": "color_space, primaries, transfer_function, scene_display_state",
        "ch3_field": "color_space (BufferColorSpace), domain (BufferDomain)",
        "rule": "Explicit closed mapping; reject UNKNOWN/BLOCKED_UNKNOWN or ambiguous states.",
    },
    {
        "dimension": "odt_and_flags",
        "v110_field": "flags (odt_applied, idt_applied, linearized, rgc_applied, inverse_odt_applied)",
        "ch3_field": "odt_applied: bool",
        "rule": "Preserved verbatim (False for Safe SDR / scene-linear / camera_log; True post-ODT).",
    },
    {
        "dimension": "source_and_frame_id",
        "v110_field": "timing.source_path, timing.frame_index",
        "ch3_field": "source_id, frame_id",
        "rule": "Non-empty source_path and non-bool int frame_index >= 0.",
    },
    {
        "dimension": "pts_and_time_base",
        "v110_field": "timing.pts, timing.time_base (str rational), timing.pts_time_sec",
        "ch3_field": "timestamp: TimestampContract(pts, time_base_num, time_base_den)",
        "rule": "Strict Fraction parse; negative valid PTS preserved; reject missing pts/time_base.",
    },
    {
        "dimension": "ingest_hash",
        "v110_field": "timing.source_sha256 (container/file hash or None)",
        "ch3_field": "ingest_frame_sha256 (pixel <f4 array SHA-256)",
        "rule": "Kept strictly separate; container hash stored in bridge metadata, never substituted for pixel hash.",
    },
    {
        "dimension": "hard_clip_evidence",
        "v110_field": "raw_encoding_ceiling (no signed HardClipEvidence)",
        "ch3_field": "hard_clip_evidence: HardClipEvidence",
        "rule": "Must be supplied explicitly; if omitted, fail-closed status is UNKNOWN (never fake VERIFIED_NONE).",
    },
    {
        "dimension": "ingest_attestation",
        "v110_field": "(absent in v1.1.0)",
        "ch3_field": "ingest_attestation: Optional[IngestAttestationRecord]",
        "rule": "Unattested v1.1.0 imports are forcibly marked DIAGNOSTIC_ONLY_NOT_FOR_PRODUCTION.",
    },
    {
        "dimension": "display_spec",
        "v110_field": "metadata_extra['display_spec'] (Ch2 DisplaySpec dict)",
        "ch3_field": "display_spec: Optional[DisplaySpecV01]",
        "rule": "Explicit conversion; mandatory on DISPLAY_LINEAR/DISPLAY_ENCODED, forbidden on CAMERA_LOG/SCENE_LINEAR.",
    },
    {
        "dimension": "history_provenance",
        "v110_field": "operation_history: tuple[OperationRecord, ...]",
        "ch3_field": "transform_history: tuple[TransformStepRecord, ...]",
        "rule": "Never fabricates OCIO receipts for pre-bridge steps; reverse appends explicit OperationRecord entries.",
    },
)


def parse_time_base_to_timestamp(
    pts: int | None,
    time_base: str | None,
    *,
    pts_time_sec: float | None = None,
) -> TimestampContract:
    """Convert v1.1.0 FrameTiming pts/time_base strictly into TimestampContract."""
    if pts is None or isinstance(pts, bool) or not isinstance(pts, int):
        raise ContractValidationError(f"v1.1.0 FrameTiming.pts must be an int (negative allowed): {pts!r}")
    if not isinstance(time_base, str) or not time_base.strip():
        raise ContractValidationError(f"v1.1.0 FrameTiming.time_base must be a rational string (e.g. '1/24'): {time_base!r}")
    try:
        frac = Fraction(time_base.strip())
    except (ValueError, ZeroDivisionError) as exc:
        raise ContractValidationError(f"Invalid rational time_base string: {time_base!r}") from exc
    if frac <= 0:
        raise ContractValidationError(f"time_base must be positive: {time_base!r}")
    ts = TimestampContract(pts=pts, time_base_num=int(frac.numerator), time_base_den=int(frac.denominator))
    if pts_time_sec is not None:
        if isinstance(pts_time_sec, bool) or not np.isfinite(pts_time_sec):
            raise ContractValidationError(f"Invalid pts_time_sec: {pts_time_sec!r}")
        if abs(float(ts.exact_seconds) - float(pts_time_sec)) > 1e-5:
            raise ContractValidationError(
                f"FrameTiming pts_time_sec ({pts_time_sec}) disagrees with pts*time_base ({float(ts.exact_seconds)})."
            )
    return ts


def ch2_display_spec_to_v01(spec: Ch2DisplaySpec | Mapping[str, Any]) -> DisplaySpecV01:
    """Convert Chapter 2 DisplaySpec (or its to_dict()) explicitly into DisplaySpecV01."""
    if isinstance(spec, Ch2DisplaySpec):
        d = spec.to_dict()
    elif isinstance(spec, Mapping):
        d = dict(spec)
    else:
        raise ContractValidationError(f"Unsupported DisplaySpec object: {type(spec).__name__}")
    prim_raw = str(d.get("primaries", ""))
    prim = "ITU-R BT.709" if prim_raw.strip() in ("BT.709", "ITU-R BT.709") else prim_raw.strip()
    wp = str(d.get("white_point_name", d.get("white_point", ""))).strip()
    gamma = d.get("gamma", 2.4)
    l_w = d.get("l_w_nits", d.get("peak_nits", 100.0))
    l_b = d.get("l_b_nits", d.get("black_nits", 0.0))
    wxyz = d.get("white_xyz_d65", (0.95045593, 1.00000000, 1.08905775))
    return DisplaySpecV01(
        primaries=prim,
        white_point=wp,
        gamma=gamma,
        peak_nits=l_w,
        black_nits=l_b,
        white_xyz_d65=tuple(wxyz),
    )


def v01_display_spec_to_ch2(spec: DisplaySpecV01, *, subtract_black_offset: bool = False) -> Ch2DisplaySpec:
    """Convert DisplaySpecV01 explicitly into Chapter 2 DisplaySpec."""
    if not isinstance(spec, DisplaySpecV01):
        raise ContractValidationError("spec must be DisplaySpecV01.")
    prim_short = "BT.709" if "709" in spec.primaries else spec.primaries
    return Ch2DisplaySpec(
        name=f"BT.1886_{prim_short}_{spec.white_point}_{int(round(spec.peak_nits))}nit",
        primaries=prim_short,
        white_point_name=spec.white_point,
        eotf_name="BT.1886",
        l_w_nits=spec.peak_nits,
        l_b_nits=spec.black_nits,
        gamma=spec.gamma,
        subtract_black_offset=bool(subtract_black_offset),
    )


def _infer_ch3_color_state(buf: Ch12ColorBuffer) -> tuple[BufferColorSpace, BufferDomain]:
    cs_low = buf.color_space.strip().lower()
    prim_low = buf.primaries.strip().lower()
    tf_low = buf.transfer_function.strip().lower()
    sds = buf.scene_display_state

    if buf.pipeline_path == PipelinePath.BLOCKED_UNKNOWN or sds == SceneDisplayState.UNKNOWN:
        raise ColorSpaceContractError(
            f"Refusing to bridge BLOCKED_UNKNOWN / UNKNOWN state buffer ({buf.state_summary()})."
        )
    if sds == SceneDisplayState.SCENE_REFERRED:
        if buf.color_space == "ACEScg" and prim_low == "ap1" and tf_low == "linear":
            return BufferColorSpace.ACESCG, BufferDomain.SCENE_LINEAR
        if "s-log3" in cs_low or "s-log3" in tf_low or buf.profile_category == ProfileCategory.LOG:
            if tf_low == "linear":
                raise ColorSpaceContractError(
                    f"Ambiguous linear LOG state cannot map to CAMERA_LOG: {buf.state_summary()}"
                )
            return BufferColorSpace.CAMERA_NATIVE, BufferDomain.CAMERA_LOG
        raise ColorSpaceContractError(f"Unsupported SCENE_REFERRED state for Ch3 bridge: {buf.state_summary()}")

    if sds == SceneDisplayState.DISPLAY_REFERRED:
        is_709 = ("709" in cs_low) or ("709" in prim_low)
        if not is_709:
            raise ColorSpaceContractError(f"Only Rec.709 display buffers are supported by Ch3 bridge: {buf.state_summary()}")
        if tf_low == "linear":
            return BufferColorSpace.REC709_D65, BufferDomain.DISPLAY_LINEAR
        if tf_low in ("bt.1886", "bt.1886_eotf", "bt.709", "rec709", "srgb"):
            return BufferColorSpace.REC709_D65, BufferDomain.DISPLAY_ENCODED
        raise ColorSpaceContractError(f"Unsupported DISPLAY_REFERRED transfer_function: {buf.transfer_function!r}")

    raise ColorSpaceContractError(f"Unsupported scene_display_state for Ch3 bridge: {sds.value}")


def ch12_to_ch3_buffer(
    buf: Ch12ColorBuffer,
    *,
    hard_clip_evidence: Optional[HardClipEvidence] = None,
    ingest_attestation: Optional[IngestAttestationRecord] = None,
    display_spec: Optional[DisplaySpecV01] = None,
    force_diagnostic: bool = False,
) -> tuple[Ch3ColorBuffer, dict[str, Any]]:
    """Bridge `mehtar_color.core.buffer.ColorBuffer` (v1.1.0) -> Ch3 `ColorBuffer` (v0.1.0).

    - Never truncates non-float32 data silently.
    - Never substitutes `source_sha256` (container hash) for `ingest_frame_sha256` (frame pixel hash).
    - Never fabricates `VERIFIED_NONE` hard-clip evidence or `PRODUCTION_ELIGIBLE` status without attestation.
    """
    if not isinstance(buf, Ch12ColorBuffer):
        raise ContractValidationError(f"Expected mehtar_color.core.buffer.ColorBuffer, got {type(buf).__name__}.")
    if buf.data.dtype != np.float32:
        raise ContractValidationError(
            f"Ch3 bridge requires float32 pixels without silent lossy cast, got {buf.data.dtype}."
        )
    if buf.data.ndim != 3 or buf.data.shape[2] != 3 or not np.isfinite(buf.data).all():
        raise ContractValidationError("v1.1.0 ColorBuffer data is empty, wrong shape, or contains NaN/Inf.")

    ch3_cs, ch3_dom = _infer_ch3_color_state(buf)
    ts = parse_time_base_to_timestamp(buf.timing.pts, buf.timing.time_base, pts_time_sec=buf.timing.pts_time_sec)

    resolved_spec: Optional[DisplaySpecV01] = display_spec
    if resolved_spec is None and "display_spec" in buf.metadata_extra:
        resolved_spec = ch2_display_spec_to_v01(buf.metadata_extra["display_spec"])
    if ch3_dom in (BufferDomain.CAMERA_LOG, BufferDomain.SCENE_LINEAR):
        if resolved_spec is not None or buf.flags.odt_applied:
            raise ColorSpaceContractError(
                "CAMERA_LOG / SCENE_LINEAR buffer cannot carry DisplaySpec or odt_applied=True."
            )
    elif resolved_spec is None:
        raise ColorSpaceContractError(
            f"Display buffer ({ch3_dom.value}) requires an explicit DisplaySpecV01 or metadata_extra['display_spec']."
        )

    arr = np.ascontiguousarray(buf.data, dtype=np.float32)
    frame_hash = compute_array_sha256(arr, "<f4")

    if hard_clip_evidence is None:
        # Fail-closed UNKNOWN when v1.1.0 buffer has no signed HardClipEvidence
        hc_ev = HardClipEvidence(
            status=HardClipStatus.UNKNOWN,
            source_id=buf.timing.source_path,
            frame_id=buf.timing.frame_index,
            timestamp=ts,
            ingest_frame_sha256=frame_hash,
            auditor_id="unattested_ch12_bridge",
            auditor_version=CH12_ENGINE_VERSION,
        )
    else:
        hc_ev = hard_clip_evidence

    if ingest_attestation is None or force_diagnostic:
        elig = BufferEligibility.DIAGNOSTIC_ONLY_NOT_FOR_PRODUCTION
    else:
        elig = BufferEligibility.PRODUCTION_ELIGIBLE

    ch3_buf = Ch3ColorBuffer.from_ingest(
        arr,
        ch3_cs,
        ch3_dom,
        buf.timing.source_path,
        buf.timing.frame_index,
        ts,
        hc_ev,
        odt_applied=bool(buf.flags.odt_applied),
        ingest_attestation=ingest_attestation,
        display_spec=resolved_spec,
        eligibility=elig,
    )
    bridge_meta: dict[str, Any] = {
        "bridge_direction": "v1.1.0_to_ch3_v0.1.0",
        "v110_engine_version": CH12_ENGINE_VERSION,
        "v110_source_sha256": buf.timing.source_sha256,
        "ch3_ingest_frame_sha256": ch3_buf.ingest_frame_sha256,
        "hash_note": "source_sha256 (file/container) and ingest_frame_sha256 (float32 frame pixels) are distinct.",
        "v110_prior_flags": buf.flags.to_dict(),
        "v110_prior_history_len": len(buf.operation_history),
        "v110_prior_ops": [r.op_name for r in buf.operation_history],
        "v110_profile_category": buf.profile_category.value,
        "v110_pipeline_path": buf.pipeline_path.value,
        "v110_fps": buf.timing.fps,
        "v110_raw_encoding_ceiling": buf.raw_encoding_ceiling,
        "v110_metadata_extra": dict(buf.metadata_extra),
        "ch3_hard_clip_status": hc_ev.status.value,
        "ch3_eligibility": ch3_buf.eligibility.value,
    }
    return ch3_buf, bridge_meta


def ch3_to_ch12_buffer(
    ch3_buf: Ch3ColorBuffer,
    *,
    bridge_meta: Optional[Mapping[str, Any]] = None,
    subtract_black_offset: bool = False,
) -> Ch12ColorBuffer:
    """Bridge Ch3 `ColorBuffer` (v0.1.0) -> `mehtar_color.core.buffer.ColorBuffer` (v1.1.0).

    Verifies `current_data_sha256` before converting and records every Ch3 `TransformStepRecord`
    (including verified `OCIOExecutionReceipt` metadata when present) inside `operation_history`.
    """
    if not isinstance(ch3_buf, Ch3ColorBuffer):
        raise ContractValidationError(f"Expected Ch3 ColorBuffer, got {type(ch3_buf).__name__}.")
    actual_hash = compute_array_sha256(ch3_buf.data, "<f4")
    if not hmac.compare_digest(actual_hash, ch3_buf.current_data_sha256):
        raise MaskIntegrityError("Ch3 ColorBuffer pixel hash disagrees with current_data_sha256 during bridge export.")

    meta = dict(bridge_meta or {})
    prior_flags_d = dict(meta.get("v110_prior_flags") or {})
    saw_idt = any(r.transform_kind.value == "OCIO_IDT" for r in ch3_buf.transform_history)
    saw_odt = any(r.transform_kind.value == "OCIO_ODT_RENDER" for r in ch3_buf.transform_history)
    idt_applied = bool(prior_flags_d.get("idt_applied", False) or saw_idt)
    odt_applied = bool(ch3_buf.odt_applied)
    if saw_odt and not odt_applied:
        raise ColorSpaceContractError("Transform history contains OCIO_ODT_RENDER but odt_applied is False.")

    if ch3_buf.domain == BufferDomain.CAMERA_LOG:
        cs_name, prim, tf, sds, erng = "CameraNative", "CameraNative", "Log", SceneDisplayState.SCENE_REFERRED, EncodingRange.FULL
        lin_flag = False
        prof_cat = ProfileCategory(meta.get("v110_profile_category", ProfileCategory.LOG.value))
        pipe_path = PipelinePath.SCENE_REFERRED
    elif ch3_buf.domain == BufferDomain.SCENE_LINEAR:
        cs_name, prim, tf, sds, erng = "ACEScg", "AP1", "linear", SceneDisplayState.SCENE_REFERRED, EncodingRange.SCENE_UNBOUNDED
        lin_flag = True
        prof_cat = ProfileCategory(meta.get("v110_profile_category", ProfileCategory.SCENE_LINEAR.value))
        pipe_path = PipelinePath.SCENE_REFERRED
    elif ch3_buf.domain == BufferDomain.DISPLAY_LINEAR:
        cs_name, prim, tf, sds, erng = "Rec.1886 Rec.709 - Display", "BT.709", "linear", SceneDisplayState.DISPLAY_REFERRED, EncodingRange.DISPLAY_0_1
        lin_flag = True
        prof_cat = ProfileCategory(meta.get("v110_profile_category", ProfileCategory.SDR.value))
        pipe_path = PipelinePath.SCENE_REFERRED if odt_applied else PipelinePath.SAFE_SDR
    elif ch3_buf.domain == BufferDomain.DISPLAY_ENCODED:
        cs_name, prim, tf, sds, erng = "Rec.1886 Rec.709 - Display", "BT.709", "BT.1886_EOTF", SceneDisplayState.DISPLAY_REFERRED, EncodingRange.DISPLAY_0_1
        lin_flag = False
        prof_cat = ProfileCategory(meta.get("v110_profile_category", ProfileCategory.SDR.value))
        pipe_path = PipelinePath.SCENE_REFERRED if odt_applied else PipelinePath.SAFE_SDR
    else:
        raise ColorSpaceContractError(f"Unsupported Ch3 domain: {ch3_buf.domain}")

    ts = ch3_buf.timestamp
    tb_str = f"{ts.time_base_num}/{ts.time_base_den}"
    h, w, _ = ch3_buf.data.shape
    timing = FrameTiming(
        source_path=ch3_buf.source_id,
        source_sha256=meta.get("v110_source_sha256"),
        frame_index=ch3_buf.frame_id,
        pts=ts.pts,
        pts_time_sec=float(ts.exact_seconds),
        time_base=tb_str,
        fps=meta.get("v110_fps"),
        width=w,
        height=h,
    )
    flags = TransformFlags(
        idt_applied=idt_applied,
        odt_applied=odt_applied,
        linearized=lin_flag,
        rgc_applied=bool(prior_flags_d.get("rgc_applied", False)),
        rgc_mode=prior_flags_d.get("rgc_mode"),
        black_offset_normalized=bool(subtract_black_offset),
        inverse_odt_applied=bool(prior_flags_d.get("inverse_odt_applied", False)),
    )

    extra = dict(meta.get("v110_metadata_extra") or {})
    extra.update({
        "ch3_contract_version": ch3_buf.contract_version,
        "ch3_eligibility": ch3_buf.eligibility.value,
        "ch3_ingest_frame_sha256": ch3_buf.ingest_frame_sha256,
        "ch3_current_data_sha256": ch3_buf.current_data_sha256,
        "ch3_hard_clip_status": ch3_buf.hard_clip_evidence.status.value,
        "ch3_bridge_prior_ops": meta.get("v110_prior_ops", []),
    })
    if ch3_buf.display_spec is not None:
        extra["display_spec"] = v01_display_spec_to_ch2(
            ch3_buf.display_spec, subtract_black_offset=subtract_black_offset
        ).to_dict()

    history: list[OperationRecord] = []
    for rec in ch3_buf.transform_history:
        params: dict[str, Any] = {
            "transform_kind": rec.transform_kind.value,
            "execution_mode": rec.execution_mode.value,
            "prev_data_sha256": rec.prev_data_sha256,
            "next_data_sha256": rec.next_data_sha256,
            "prev_odt_applied": rec.prev_odt_applied,
            "next_odt_applied": rec.next_odt_applied,
            "ocio_receipt": None if rec.ocio_receipt is None else asdict(rec.ocio_receipt),
        }
        history.append(
            OperationRecord(
                step_index=rec.step_index,
                op_name=f"ch3:{rec.operator_name}",
                transform_version=f"ch3_v{ch3_buf.contract_version}|p1.5",
                parameters=params,
                input_state=f"{rec.prev_color_space.value}|{rec.prev_domain.value}|odt={rec.prev_odt_applied}",
                output_state=f"{rec.next_color_space.value}|{rec.next_domain.value}|odt={rec.next_odt_applied}",
                pre_clamp_stats=None,
                notes=["Exported from explicit Ch3 v0.1.0 -> v1.1.0 ColorBuffer bridge."],
            )
        )
    history.append(
        OperationRecord(
            step_index=len(history),
            op_name="ch3_bridge_export_to_v110",
            transform_version=f"mehtar_v{CH12_ENGINE_VERSION}",
            parameters={"ch3_eligibility": ch3_buf.eligibility.value, "frame_sha256": actual_hash},
            input_state=f"{ch3_buf.color_space.value}|{ch3_buf.domain.value}|odt={ch3_buf.odt_applied}",
            output_state=f"{cs_name} | primaries={prim} | tf={tf} | range={erng.value} | depth=32f | state={sds.value}",
            pre_clamp_stats=compute_pre_clamp_stats(ch3_buf.data),
            notes=["Bridge never substitutes container source_sha256 for pixel ingest_frame_sha256."],
        )
    )

    arr_out = ch3_buf.data.copy()
    arr_out.setflags(write=False)
    return Ch12ColorBuffer(
        data=arr_out,
        color_space=cs_name,
        primaries=prim,
        transfer_function=tf,
        encoding_range=erng,
        bit_depth="32f",
        scene_display_state=sds,
        transform_version=f"mehtar_v{CH12_ENGINE_VERSION}|ch3_p1.5",
        timing=timing,
        flags=flags,
        operation_history=tuple(history),
        profile_category=prof_cat,
        pipeline_path=pipe_path,
        raw_encoding_ceiling=meta.get("v110_raw_encoding_ceiling"),
        metadata_extra=extra,
    )
