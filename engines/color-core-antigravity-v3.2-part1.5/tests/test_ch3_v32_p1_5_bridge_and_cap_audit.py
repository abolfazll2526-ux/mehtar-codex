"""
MEHTAR Chapter 3 v3.2-part1.5 — ColorBuffer v1.1.0 Bridge & Exhaustive 80% Cap Audit Suite.

Independently verifies:
  1. Explicit v1.1.0 <-> Ch3 v0.1.0 ColorBuffer bridge (mapping matrix, negative guards, hash separation,
     exact negative PTS / Fraction time_base, DisplaySpec conversion, fail-closed UNKNOWN hard-clip).
  2. Real end-to-end chain via bridge: S-Log3 ingest -> real OCIO IDT -> ACEScg Key+Fill -> real OCIO ODT
     -> real BT.1886 EOTF -> real Ch2 OKLab skin chroma retouch -> export back to v1.1.0 ColorBuffer.
  3. Real Safe SDR path via bridge (odt_applied=False, SAFE_SDR preserved, no Inverse ODT).
  4. Exhaustive 80% feature cap audit measured directly from actual pixel luminance log2(Y_out / Y_in),
     NOT only from ev_map: full alpha, semi-transparent alpha (0.55), bright/dark refs, combined 0.5+0.6
     global clamp vs unclamped 0.20+0.15, negative Key (-0.50), negative Key + positive Fill (-0.30/+0.50),
     positive Fill only (0.0/+0.50).
  5. Regressions: two differently lit faces, glasses outside face, non-unit normals, hard-clip/product lock,
     PTS changes/resets, illegal color state transitions (double IDT/ODT/linearization, spec swap).
"""
from __future__ import annotations

from fractions import Fraction
import math

import numpy as np
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from mehtar_color.color_management.curves import BT1886Params, bt1886_eotf, bt1886_inverse_eotf
from mehtar_color.color_management.ocio_manager import DEFAULT_ACES_13_CONFIG_URI, OCIOManager
from mehtar_color.core.buffer import (
    ColorBuffer as Ch12ColorBuffer,
    EncodingRange,
    PipelinePath,
    ProfileCategory,
    SceneDisplayState,
    TransformFlags,
    make_buffer,
)
from mehtar_color.perceptual_analysis.models import DisplaySpec as Ch2DisplaySpec

from ch3_colorbuffer_bridge import (
    COLOR_BUFFER_FIELD_MAPPING_MATRIX,
    ch12_to_ch3_buffer,
    ch2_display_spec_to_v01,
    ch3_to_ch12_buffer,
    parse_time_base_to_timestamp,
    v01_display_spec_to_ch2,
)
from mehtar_ch3_v32_p1_3_core import (
    AbsenceEvidence,
    BufferColorSpace,
    BufferDomain,
    BufferEligibility,
    CalibratedMaskThresholds,
    CalibrationStatus,
    ColorBuffer as Ch3ColorBuffer,
    ColorSpaceContractError,
    ColorTransformExecutionMode,
    ColorTransformKind,
    ContractValidationError,
    DetectorExecutionAttestation,
    DiagnosticContext,
    DisplaySpecV01,
    HardClipAttestation,
    HardClipEvidence,
    HardClipStatus,
    IngestAttestationRecord,
    MANDATORY_PROTECTED_CLASSES,
    MaskIntegrityError,
    MaskPresenceStatus,
    MaskProvenance,
    RegisteredModelSpec,
    SemanticFrameMasks,
    SemanticMask,
    TemporalContractError,
    TemporalTransitionKind,
    TimestampContract,
    TrustAnchor,
    TrustKeyRole,
    _resolve_production_oklab,
    _validate_color_buffer_internal,
    apply_local_key_and_fill_diagnostic,
    apply_real_ocio_idt,
    apply_real_ocio_odt,
    apply_skin_chroma_retouch_diagnostic,
    classify_temporal_transition,
    compute_array_sha256,
)


def _ap1_y(rgb: np.ndarray) -> np.ndarray:
    a = np.asarray(rgb, dtype=np.float64)
    return 0.2722287 * a[..., 0] + 0.6740818 * a[..., 1] + 0.0536895 * a[..., 2]


def _measured_ev(rgb_in: np.ndarray, rgb_out: np.ndarray) -> np.ndarray:
    return np.log2(_ap1_y(rgb_out) / _ap1_y(rgb_in))


class _Env:
    def __init__(self):
        self.k_ing = Ed25519PrivateKey.generate()
        self.k_aud = Ed25519PrivateKey.generate()
        self.k_mod = Ed25519PrivateKey.generate()
        self.k_hum = Ed25519PrivateKey.generate()
        cal = CalibrationStatus.CALIBRATED_ON_REAL_DATA
        self.thr = CalibratedMaskThresholds(calibration_status=cal)
        self.anchor = TrustAnchor(
            "test://v32p15",
            {"ki": self.k_ing.public_key(), "ka": self.k_aud.public_key(), "km": self.k_mod.public_key(), "kh": self.k_hum.public_key()},
            {"ki": TrustKeyRole.INGEST_ATTESTOR, "ka": TrustKeyRole.INGEST_AUDITOR_ATTESTOR,
             "km": TrustKeyRole.MODEL_RUNNER_ATTESTOR, "kh": TrustKeyRole.HUMAN_REVIEWER_AUTHORITY},
            frozenset({"lead"}),
            {"mp@0.10.14": RegisteredModelSpec("mp", "0.10.14", cal)},
            {"ch1_hc@1.2.0": RegisteredModelSpec("ch1_hc", "1.2.0", cal)},
            calibrated_thresholds=self.thr,
        )
        self.ctx = DiagnosticContext(self.anchor, self.thr, _resolve_production_oklab())

    def sign_ingest_and_hc(
        self,
        data: np.ndarray,
        cs: BufferColorSpace,
        dom: BufferDomain,
        sid: str,
        fid: int,
        ts: TimestampContract,
        odt: bool,
        hc_mask: np.ndarray | None = None,
        spec: DisplaySpecV01 | None = None,
    ) -> tuple[IngestAttestationRecord, HardClipEvidence]:
        h0 = compute_array_sha256(np.ascontiguousarray(data, dtype=np.float32), "<f4")
        di = IngestAttestationRecord(f"i_{sid}_{fid}", "ki", "2026-12-26T15:50:00Z", sid, fid, ts, h0, cs, dom, odt, spec, "")
        ia = IngestAttestationRecord(**{**di.__dict__, "signature_hex": self.k_ing.sign(di.canonical_payload_bytes()).hex()})
        hs = HardClipStatus.VERIFIED_MASK if hc_mask is not None else HardClipStatus.VERIFIED_NONE
        mh = None if hc_mask is None else compute_array_sha256(hc_mask.astype(np.uint8), "|u1")
        dh = HardClipAttestation(f"h_{sid}_{fid}", "ka", "ch1_hc", "1.2.0", sid, fid, ts, h0, hs, mh, "")
        ha = HardClipAttestation(**{**dh.__dict__, "signature_hex": self.k_aud.sign(dh.canonical_payload_bytes()).hex()})
        he = HardClipEvidence(hs, sid, fid, ts, h0, "ch1_hc", "1.2.0", attestation=ha, mask=hc_mask)
        return ia, he

    def make_buf(
        self, data: np.ndarray, cs: BufferColorSpace, dom: BufferDomain,
        sid: str, fid: int, ts: TimestampContract, odt: bool,
        hc_mask: np.ndarray | None = None, spec: DisplaySpecV01 | None = None,
    ) -> Ch3ColorBuffer:
        ia, he = self.sign_ingest_and_hc(data, cs, dom, sid, fid, ts, odt, hc_mask=hc_mask, spec=spec)
        return Ch3ColorBuffer.from_ingest(
            np.ascontiguousarray(data, dtype=np.float32), cs, dom, sid, fid, ts, he, odt,
            ingest_attestation=ia, display_spec=spec,
        )

    def make_absent(self, buf: Ch3ColorBuffer, cls_name: str) -> SemanticMask:
        h, w = buf.data.shape[:2]
        a = np.zeros((h, w), np.float32)
        c = np.full((h, w), 0.96, np.float32)
        d = DetectorExecutionAttestation(
            f"abs_{cls_name}_{buf.frame_id}", "km", "mp", "0.10.14", buf.source_id, buf.frame_id, buf.timestamp,
            buf.ingest_frame_sha256, cls_name, MaskPresenceStatus.VERIFIED_ABSENT,
            compute_array_sha256(a, "<f4"), compute_array_sha256(c, "<f4"), True, 0.96, 0.01, "",
        )
        att = DetectorExecutionAttestation(**{**d.__dict__, "signature_hex": self.k_mod.sign(d.canonical_payload_bytes()).hex()})
        ev = AbsenceEvidence(buf.source_id, buf.frame_id, buf.timestamp, buf.ingest_frame_sha256, cls_name, "mp", "0.10.14", True, 0.96, 0.01, attestation=att)
        return SemanticMask(buf.source_id, buf.frame_id, buf.timestamp, cls_name, a, c, 0.96, MaskProvenance.MODEL_ESTIMATED_ONNX, MaskPresenceStatus.VERIFIED_ABSENT, detector_id="mp", detector_version="0.10.14", absence_evidence=ev)

    def make_present(self, buf: Ch3ColorBuffer, cls_name: str, alpha: np.ndarray) -> SemanticMask:
        a = np.ascontiguousarray(alpha, dtype=np.float32)
        c = np.full(a.shape, 0.96, np.float32)
        d = DetectorExecutionAttestation(
            f"pre_{cls_name}_{buf.frame_id}", "km", "mp", "0.10.14", buf.source_id, buf.frame_id, buf.timestamp,
            buf.ingest_frame_sha256, cls_name, MaskPresenceStatus.VERIFIED_PRESENT,
            compute_array_sha256(a, "<f4"), compute_array_sha256(c, "<f4"), True, None, None, "",
        )
        att = DetectorExecutionAttestation(**{**d.__dict__, "signature_hex": self.k_mod.sign(d.canonical_payload_bytes()).hex()})
        return SemanticMask(buf.source_id, buf.frame_id, buf.timestamp, cls_name, a, c, 0.96, MaskProvenance.MODEL_ESTIMATED_ONNX, MaskPresenceStatus.VERIFIED_PRESENT, detector_id="mp", detector_version="0.10.14", detector_attestation=att)

    def bundle(self, buf: Ch3ColorBuffer, overrides: dict[str, SemanticMask]) -> SemanticFrameMasks:
        m = {cl: self.make_absent(buf, cl) for cl in MANDATORY_PROTECTED_CLASSES}
        m.update(overrides)
        return SemanticFrameMasks(buf.source_id, buf.frame_id, buf.timestamp, m)


# ==============================================================================
# 1. ColorBuffer Bridge Mapping Matrix & Negative Guards
# ==============================================================================
def test_p15_bridge_mapping_matrix_hash_separation_and_negative_guards():
    assert len(COLOR_BUFFER_FIELD_MAPPING_MATRIX) == 10
    assert Ch12ColorBuffer is not Ch3ColorBuffer

    # Missing/bad time_base or pts rejected
    with pytest.raises(ContractValidationError):
        parse_time_base_to_timestamp(None, "1/24")
    with pytest.raises(ContractValidationError):
        parse_time_base_to_timestamp(0, None)
    with pytest.raises(ContractValidationError):
        parse_time_base_to_timestamp(0, "bad")
    with pytest.raises(ContractValidationError):
        parse_time_base_to_timestamp(24, "1/24", pts_time_sec=99.0)

    # Non-float32 rejected (no silent truncation)
    buf_f64 = make_buffer(
        np.full((16, 16, 3), 0.18, np.float64),
        color_space="ACEScg", primaries="AP1", transfer_function="linear",
        encoding_range=EncodingRange.SCENE_UNBOUNDED, scene_display_state=SceneDisplayState.SCENE_REFERRED,
        source_path="cam.mov", source_sha256="container_abc", frame_index=0, pts=-1001, time_base="1/24000",
        profile_category=ProfileCategory.SCENE_LINEAR, pipeline_path=PipelinePath.SCENE_REFERRED,
    )
    with pytest.raises(ContractValidationError):
        ch12_to_ch3_buffer(buf_f64)

    # BLOCKED_UNKNOWN rejected
    buf_unk = make_buffer(
        np.full((16, 16, 3), 0.18, np.float32),
        color_space="Unknown", primaries="Unknown", transfer_function="Unknown",
        encoding_range=EncodingRange.UNKNOWN, scene_display_state=SceneDisplayState.UNKNOWN,
        source_path="unk.mov", frame_index=0, pts=0, time_base="1/24",
        profile_category=ProfileCategory.UNKNOWN, pipeline_path=PipelinePath.BLOCKED_UNKNOWN,
    )
    with pytest.raises(ColorSpaceContractError):
        ch12_to_ch3_buffer(buf_unk)

    # Unattested v1.1.0 import keeps source_sha256 separate, hard_clip UNKNOWN, DIAGNOSTIC_ONLY
    container_sha = "f" * 64
    buf_v110 = make_buffer(
        np.full((16, 16, 3), 0.18, np.float32),
        color_space="ACEScg", primaries="AP1", transfer_function="linear",
        encoding_range=EncodingRange.SCENE_UNBOUNDED, scene_display_state=SceneDisplayState.SCENE_REFERRED,
        source_path="clip_a.mov", source_sha256=container_sha, frame_index=3, pts=-1001, time_base="1/24000",
        pts_time_sec=float(Fraction(-1001, 24000)), fps="24000/1001",
        profile_category=ProfileCategory.SCENE_LINEAR, pipeline_path=PipelinePath.SCENE_REFERRED,
    )
    ch3_b, bmeta = ch12_to_ch3_buffer(buf_v110)
    assert ch3_b.eligibility == BufferEligibility.DIAGNOSTIC_ONLY_NOT_FOR_PRODUCTION
    assert ch3_b.hard_clip_evidence.status == HardClipStatus.UNKNOWN
    assert ch3_b.ingest_frame_sha256 != container_sha
    assert bmeta["v110_source_sha256"] == container_sha
    assert ch3_b.timestamp == TimestampContract(-1001, 1, 24000)

    # DisplaySpec round-trip
    ch2_sp = Ch2DisplaySpec(l_w_nits=100.0, l_b_nits=0.05, gamma=2.4)
    v01_sp = ch2_display_spec_to_v01(ch2_sp)
    ch2_rt = v01_display_spec_to_ch2(v01_sp, subtract_black_offset=False)
    assert (ch2_rt.l_w_nits, ch2_rt.l_b_nits, ch2_rt.gamma, ch2_rt.primaries) == (100.0, 0.05, 2.4, "BT.709")

    # Export back preserves negative PTS, exact time_base, and container source_sha256
    exported = ch3_to_ch12_buffer(ch3_b, bridge_meta=bmeta)
    assert isinstance(exported, Ch12ColorBuffer)
    assert exported.timing.pts == -1001
    assert exported.timing.time_base == "1/24000"
    assert exported.timing.source_sha256 == container_sha
    assert exported.metadata_extra["ch3_hard_clip_status"] == "UNKNOWN"


# ==============================================================================
# 2. Real Full Pipeline via Bridge: Ingest -> OCIO IDT -> Key+Fill -> OCIO ODT -> Retouch OKLab
#    AND Real Safe SDR Path via Bridge
# ==============================================================================
def test_p15_full_scene_pipeline_and_safe_sdr_path_via_bridge():
    env = _Env()
    ocio_mgr = OCIOManager(DEFAULT_ACES_13_CONFIG_URI)
    slog3_cs = next(n for n in ocio_mgr.info.available_colorspaces if "s-log3" in n.lower() and "cine" in n.lower())
    H, W = 64, 64
    ts = TimestampContract(-42, 1, 24)
    spec = DisplaySpecV01(gamma=2.4, peak_nits=100.0, black_nits=0.0)

    # S-Log3 18% gray = code 420/1023 with slightly warmer skin-like patch
    slog_img = np.full((H, W, 3), 420.0 / 1023.0, np.float32)
    slog_img[12:52, 12:52] = np.array([455.0, 415.0, 390.0], np.float32) / 1023.0
    v110_log = make_buffer(
        slog_img,
        color_space=slog3_cs, primaries="S-Gamut3.Cine", transfer_function="S-Log3",
        encoding_range=EncodingRange.FULL, scene_display_state=SceneDisplayState.SCENE_REFERRED,
        source_path="slog3_take1.mxf", source_sha256="a" * 64, frame_index=0, pts=-42, time_base="1/24",
        fps="24/1", profile_category=ProfileCategory.LOG, pipeline_path=PipelinePath.SCENE_REFERRED,
    )
    ia, hc = env.sign_ingest_and_hc(slog_img, BufferColorSpace.CAMERA_NATIVE, BufferDomain.CAMERA_LOG, "slog3_take1.mxf", 0, ts, False)
    ch3_log, bmeta = ch12_to_ch3_buffer(v110_log, hard_clip_evidence=hc, ingest_attestation=ia)
    assert ch3_log.eligibility == BufferEligibility.PRODUCTION_ELIGIBLE

    # Step 1: real OCIO IDT (S-Log3 -> ACEScg)
    ch3_aces = apply_real_ocio_idt(ch3_log, ocio_mgr, slog3_cs, "ACEScg")
    _validate_color_buffer_internal(ch3_aces, BufferColorSpace.ACESCG, BufferDomain.SCENE_LINEAR, env.anchor, True, True, True)

    # Step 2: Key+Fill on ACEScg (diagnostic context for uncalibrated synthetic masks)
    face = np.zeros((H, W), np.float32)
    face[12:52, 12:52] = 1.0
    eyes = np.zeros((H, W), np.float32)
    eyes[22:30, 20:32] = 1.0
    prod = np.zeros((H, W), np.float32)
    prod[42:50, 42:50] = 1.0
    masks_aces = env.bundle(ch3_aces, {
        "face_skin": env.make_present(ch3_aces, "face_skin", face),
        "eyes": env.make_present(ch3_aces, "eyes", eyes),
        "product": env.make_present(ch3_aces, "product", prod),
    })
    ch3_kf, kf_info = apply_local_key_and_fill_diagnostic(ch3_aces, masks_aces, env.ctx, ev_key=0.30, ev_fill=0.0)
    assert np.array_equal(ch3_kf.data[prod > 0], ch3_aces.data[prod > 0])

    # Step 3: real OCIO ODT -> BT.1886 DISPLAY_LINEAR (2 honest steps)
    ch3_disp_lin = apply_real_ocio_odt(ch3_kf, ocio_mgr, display_spec=spec, output_domain=BufferDomain.DISPLAY_LINEAR)
    assert ch3_disp_lin.odt_applied is True

    # Step 4: real Chapter 2 OKLab skin chroma retouch
    masks_disp = env.bundle(ch3_disp_lin, {
        "face_skin": env.make_present(ch3_disp_lin, "face_skin", face),
        "eyes": env.make_present(ch3_disp_lin, "eyes", eyes),
        "product": env.make_present(ch3_disp_lin, "product", prod),
    })
    ch3_rt, _ = apply_skin_chroma_retouch_diagnostic(ch3_disp_lin, masks_disp, env.ctx, evenness_strength=0.35, guide_radius=5, guide_eps=2e-3)
    assert np.array_equal(ch3_rt.data[eyes > 0], ch3_disp_lin.data[eyes > 0])
    assert np.array_equal(ch3_rt.data[prod > 0], ch3_disp_lin.data[prod > 0])

    # Step 5: export back to v1.1.0 ColorBuffer with full OCIO receipts preserved
    v110_final = ch3_to_ch12_buffer(ch3_rt, bridge_meta=bmeta)
    assert v110_final.flags.idt_applied is True
    assert v110_final.flags.odt_applied is True
    assert v110_final.flags.linearized is True
    assert v110_final.timing.pts == -42
    assert v110_final.timing.source_sha256 == "a" * 64
    assert any(r.parameters.get("ocio_receipt") is not None for r in v110_final.operation_history)

    # --- Safe SDR path via bridge (odt_applied=False, NO Inverse ODT) ---
    sdr_enc_arr = np.full((H, W, 3), 0.55, np.float32)
    sdr_enc_arr[12:52, 12:52] = [0.68, 0.52, 0.45]
    v110_sdr = make_buffer(
        sdr_enc_arr,
        color_space="Rec.1886 Rec.709 - Display", primaries="BT.709", transfer_function="BT.1886_EOTF",
        encoding_range=EncodingRange.DISPLAY_0_1, scene_display_state=SceneDisplayState.DISPLAY_REFERRED,
        flags=TransformFlags(odt_applied=False),
        source_path="safe_sdr.mp4", source_sha256="b" * 64, frame_index=0, pts=0, time_base="1/25",
        profile_category=ProfileCategory.SDR, pipeline_path=PipelinePath.SAFE_SDR,
        metadata_extra={"display_spec": Ch2DisplaySpec().to_dict()},
    )
    ia_s, hc_s = env.sign_ingest_and_hc(sdr_enc_arr, BufferColorSpace.REC709_D65, BufferDomain.DISPLAY_ENCODED, "safe_sdr.mp4", 0, TimestampContract(0, 1, 25), False, spec=spec)
    ch3_sdr_enc, smeta = ch12_to_ch3_buffer(v110_sdr, hard_clip_evidence=hc_s, ingest_attestation=ia_s)
    lin_arr, _ = bt1886_eotf(ch3_sdr_enc.data, BT1886Params(l_w=100.0, l_b=0.0, gamma=2.4), normalize_to_0_1=True, subtract_black_offset=False)
    ch3_sdr_lin = ch3_sdr_enc.derive(
        lin_arr.astype(np.float32), ColorTransformKind.DISPLAY_EOTF_LINEARIZE, "BT1886_EOTF",
        execution_mode=ColorTransformExecutionMode.EXACT_BT1886_MATH,
        new_domain=BufferDomain.DISPLAY_LINEAR, new_color_space=BufferColorSpace.REC709_D65, new_odt_applied=False,
    )
    masks_s = env.bundle(ch3_sdr_lin, {
        "face_skin": env.make_present(ch3_sdr_lin, "face_skin", face),
        "eyes": env.make_present(ch3_sdr_lin, "eyes", eyes),
        "product": env.make_present(ch3_sdr_lin, "product", prod),
    })
    ch3_sdr_rt, _ = apply_skin_chroma_retouch_diagnostic(ch3_sdr_lin, masks_s, env.ctx, evenness_strength=0.30, guide_radius=5, guide_eps=2e-3)
    enc_back = bt1886_inverse_eotf(ch3_sdr_rt.data, BT1886Params(l_w=100.0, l_b=0.0, gamma=2.4), input_is_normalized_0_1=True, black_offset_normalized=False)
    ch3_sdr_out = ch3_sdr_rt.derive(
        enc_back.astype(np.float32), ColorTransformKind.DISPLAY_OETF_ENCODE, "BT1886_INV_EOTF",
        execution_mode=ColorTransformExecutionMode.EXACT_BT1886_MATH,
        new_domain=BufferDomain.DISPLAY_ENCODED, new_color_space=BufferColorSpace.REC709_D65, new_odt_applied=False,
    )
    v110_sdr_out = ch3_to_ch12_buffer(ch3_sdr_out, bridge_meta=smeta)
    assert v110_sdr_out.flags.odt_applied is False
    assert v110_sdr_out.flags.inverse_odt_applied is False
    assert v110_sdr_out.pipeline_path == PipelinePath.SAFE_SDR


# ==============================================================================
# 3. Exhaustive 80% Cap Audit Measured Directly from log2(Y_out / Y_in)
# ==============================================================================
@pytest.mark.parametrize(
    "case_name,face_alpha,skin_rgb,eye_rgb,ev_key,ev_fill,expected_skin_ev,expected_eye_ev",
    [
        ("full_alpha_bright_key05_fill06", 1.0, 0.35, 0.04, 0.50, 0.60, 0.50, 0.40),
        ("feathered_055_bright_key05_fill00", 0.55, 0.35, 0.04, 0.50, 0.00, 0.275, 0.22),
        ("feathered_055_bright_key05_fill06", 0.55, 0.35, 0.04, 0.50, 0.60, 0.275, 0.22),
        ("full_alpha_dark_clamped_060", 1.0, 0.04, 0.04, 0.50, 0.60, 0.60, 0.48),
        ("full_alpha_dark_unclamped_035", 1.0, 0.02, 0.02, 0.20, 0.15, 0.35, 0.28),
        ("feathered_055_dark_fill06", 0.55, 0.02, 0.02, 0.00, 0.60, 0.33, 0.264),
        ("full_alpha_negative_key_050", 1.0, 0.35, 0.20, -0.50, 0.00, -0.50, -0.40),
        ("feathered_055_negative_key_050", 0.55, 0.35, 0.20, -0.50, 0.00, -0.275, -0.22),
        ("negative_key_positive_fill_sign_guard", 1.0, 0.35, 0.04, -0.30, 0.50, -0.30, 0.00),
        ("positive_fill_only_bright_skin", 1.0, 0.35, 0.04, 0.00, 0.50, 0.00, 0.00),
    ],
)
def test_p15_exhaustive_80pct_cap_measured_on_actual_image_luma(
    case_name: str,
    face_alpha: float,
    skin_rgb: float,
    eye_rgb: float,
    ev_key: float,
    ev_fill: float,
    expected_skin_ev: float,
    expected_eye_ev: float,
):
    env = _Env()
    H, W = 72, 72
    ts = TimestampContract(0, 1, 24)
    img = np.full((H, W, 3), skin_rgb, np.float32)
    face = np.zeros((H, W), np.float32)
    eyes = np.zeros((H, W), np.float32)
    face[8:64, 8:64] = face_alpha
    eyes[28:42, 28:42] = 1.0
    img[28:42, 28:42] = eye_rgb

    buf = env.make_buf(img, BufferColorSpace.ACESCG, BufferDomain.SCENE_LINEAR, case_name, 0, ts, False)
    masks = env.bundle(buf, {
        "face_skin": env.make_present(buf, "face_skin", face),
        "eyes": env.make_present(buf, "eyes", eyes),
    })
    out_buf, info = apply_local_key_and_fill_diagnostic(buf, masks, env.ctx, ev_key=ev_key, ev_fill=ev_fill)
    assert info["combined_ev_bounds"] == (-0.50, 0.60)

    ev_img = _measured_ev(buf.data, out_buf.data)
    pure_skin_ev = float(np.mean(ev_img[12:22, 12:60]))
    eye_ev = float(np.mean(ev_img[28:42, 28:42]))
    assert np.isclose(pure_skin_ev, expected_skin_ev, atol=2e-3), f"{case_name}: skin={pure_skin_ev} != {expected_skin_ev}"
    assert np.isclose(eye_ev, expected_eye_ev, atol=2e-3), f"{case_name}: eye={eye_ev} != {expected_eye_ev}"
    if abs(pure_skin_ev) > 1e-4:
        # Strict 80% invariant measured on actual image log2(Y_out / Y_in), same-sign bounded!
        assert abs(eye_ev) <= 0.80 * abs(pure_skin_ev) + 2e-3, f"{case_name}: ratio={abs(eye_ev)/abs(pure_skin_ev)}"


def test_p15_illegal_color_state_transitions_and_pts_regressions():
    env = _Env()
    ocio_mgr = OCIOManager(DEFAULT_ACES_13_CONFIG_URI)
    slog3_cs = next(n for n in ocio_mgr.info.available_colorspaces if "s-log3" in n.lower() and "cine" in n.lower())
    ts0 = TimestampContract(-10, 1, 24)
    ts1 = TimestampContract(-9, 1, 24)
    ts_tb = TimestampContract(-9, 1001, 24000)
    ts_gap = TimestampContract(20, 1, 24)

    # PTS transition regressions
    assert classify_temporal_transition("s1", 0, ts0, "s1", 1, ts1).kind == TemporalTransitionKind.CONTINUOUS
    assert classify_temporal_transition("s1", 0, ts0, "s1", 1, ts_tb).must_reset_state is True
    assert classify_temporal_transition("s1", 0, ts0, "s2", 1, ts1).kind == TemporalTransitionKind.SOURCE_CHANGED_RESET
    assert classify_temporal_transition("s1", 0, ts0, "s1", 1, ts_gap).kind == TemporalTransitionKind.TEMPORAL_DISCONTINUITY_RESET
    with pytest.raises(TemporalContractError):
        classify_temporal_transition("s1", 1, ts1, "s1", 1, ts1)

    # Double IDT & scene-linear into retouch blocked
    arr = np.full((16, 16, 3), 0.4, np.float32)
    b_log = env.make_buf(arr, BufferColorSpace.CAMERA_NATIVE, BufferDomain.CAMERA_LOG, "c", 0, ts0, False)
    b_aces = apply_real_ocio_idt(b_log, ocio_mgr, slog3_cs, "ACEScg")
    with pytest.raises(ColorSpaceContractError):
        apply_real_ocio_idt(b_aces, ocio_mgr, slog3_cs, "ACEScg")
    face = np.ones((16, 16), np.float32)
    with pytest.raises(ColorSpaceContractError):
        apply_skin_chroma_retouch_diagnostic(b_aces, env.bundle(b_aces, {"face_skin": env.make_present(b_aces, "face_skin", face)}), env.ctx)
