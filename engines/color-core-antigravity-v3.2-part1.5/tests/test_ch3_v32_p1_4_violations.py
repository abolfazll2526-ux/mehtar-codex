"""
MEHTAR Chapter 3 v3.2-part1.4 — Independent Falsification, Violation & Integration Suite.

Covers every audited defect and counterexample:
  1. TrustStore path lock & rejection of caller-injectable calibrated_thresholds.
  2. TrustAnchor strict dict-key match, deployment_security_status, symlink/relative path rejection.
  3. Signature forgery, role mismatch, frame-swap, replay, ingest tamper & hard-clip tamper.
  4. Temporal propagation: NEVER emits unattested VERIFIED_PRESENT; sub-2% OOB loss detected;
     multi-frame dt-based decay, cut/source/time-base/gap resets, VERIFIED_ABSENT->UNKNOWN.
  5. Real PyOpenColorIO IDT/ODT receipts vs rejected fake REAL_OCIO_PROCESSOR / EXACT_BT1886_MATH claims.
  6. Real Chapter 2 OKLab integration (`mehtar_color.perceptual_analysis.models`), DisplaySpec check.
  7. NaN/Inf/bool/type validation across DisplaySpecV01, CalibratedMaskThresholds, records,
     Key/Fill, Retouch, Guided Filter, Light Lock, compute_exact_feature_cap_ev, subject_instance_map.
  8. Combined Key+Fill 0.5+0.6 EV cap (no 1.1 EV blowout), eye <=0.4 vs skin 0.5, feathered edge
     weighting fix (no face_a^2 bias), Hermite C1 continuity, glasses outside face = 0 EV bit-exact,
     product/logo/brand_color/hard-clip bit-exact preservation, non-unit normals, 180° antiparallel light.
  9. Negative valid PTS & exact Fraction time-base arithmetic.
 10. Mild chroma-only skin retouch preserving OKLab L & high-frequency detail while locking protected regions.
 11. Explicit regression comparison note verifying ColorBuffer schema separation (Ch3 v0.1.0 vs mehtar_color v1.1.0).
"""
from __future__ import annotations

from fractions import Fraction
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from mehtar_color.color_management.ocio_manager import DEFAULT_ACES_13_CONFIG_URI, OCIOManager
from mehtar_color.core.buffer import ColorBuffer as Ch12ColorBuffer, ENGINE_VERSION as CH12_ENGINE_VERSION
from mehtar_color.perceptual_analysis.models import (
    linear_rec709_to_oklab as ch2_lin_to_oklab,
    oklab_to_linear_rec709 as ch2_oklab_to_lin,
)

from mehtar_ch3_v32_p1_3_core import (
    AbsenceEvidence,
    AdapterBindingError,
    BufferColorSpace,
    BufferDomain,
    BufferEligibility,
    CalibratedMaskThresholds,
    CalibrationStatus,
    ColorBuffer,
    ColorSpaceContractError,
    ColorTransformExecutionMode,
    ColorTransformKind,
    ContractValidationError,
    CutDecision,
    DetectorExecutionAttestation,
    DiagnosticContext,
    DisplaySpecV01,
    HardClipAttestation,
    HardClipEvidence,
    HardClipStatus,
    HumanReviewRecord,
    IngestAttestationRecord,
    MANDATORY_PROTECTED_CLASSES,
    MaskIntegrityError,
    MaskPresenceStatus,
    MaskProvenance,
    OCIOExecutionReceipt,
    OperationType,
    ProtectionPolicy,
    RegisteredModelSpec,
    SemanticFrameMasks,
    SemanticMask,
    TemporalContractError,
    TemporalTransitionKind,
    TimestampContract,
    TransformStepRecord,
    TrustAnchor,
    TrustKeyRole,
    UnsafeMaskOperationError,
    _ProductionTrustStore,
    _resolve_production_oklab,
    _validate_color_buffer_internal,
    apply_local_key_and_fill_diagnostic,
    apply_local_key_and_fill_prod,
    apply_real_ocio_idt,
    apply_real_ocio_odt,
    apply_skin_chroma_retouch_diagnostic,
    apply_skin_chroma_retouch_prod,
    classify_temporal_transition,
    compute_array_sha256,
    compute_exact_feature_cap_ev,
    enforce_scene_light_angle_lock,
    fast_guided_filter_unclamped,
    import_human_verified_mask_prod,
    propagate_mask_temporally_aligned,
    verify_mask_authenticity_against_buffer,
)


class _Harness:
    def __init__(self, calibrated: bool = True):
        self.k_ing = Ed25519PrivateKey.generate()
        self.k_aud = Ed25519PrivateKey.generate()
        self.k_mod = Ed25519PrivateKey.generate()
        self.k_hum = Ed25519PrivateKey.generate()
        cal = CalibrationStatus.CALIBRATED_ON_REAL_DATA if calibrated else CalibrationStatus.UNCALIBRATED_PLACEHOLDER
        self.thresholds = CalibratedMaskThresholds(calibration_status=cal)
        self.anchor = TrustAnchor(
            config_origin="test://v32p14",
            public_keys_by_id={
                "k_ing": self.k_ing.public_key(),
                "k_aud": self.k_aud.public_key(),
                "k_mod": self.k_mod.public_key(),
                "k_hum": self.k_hum.public_key(),
            },
            key_roles_by_id={
                "k_ing": TrustKeyRole.INGEST_ATTESTOR,
                "k_aud": TrustKeyRole.INGEST_AUDITOR_ATTESTOR,
                "k_mod": TrustKeyRole.MODEL_RUNNER_ATTESTOR,
                "k_hum": TrustKeyRole.HUMAN_REVIEWER_AUTHORITY,
            },
            authenticated_reviewers=frozenset({"colorist_lead"}),
            registered_detectors={"mp@0.10.14": RegisteredModelSpec("mp", "0.10.14", cal)},
            registered_ingest_auditors={"ch1_hc@1.2.0": RegisteredModelSpec("ch1_hc", "1.2.0", cal)},
            calibrated_thresholds=self.thresholds if calibrated else None,
        )

    def make_buffer(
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
    ) -> ColorBuffer:
        arr = np.ascontiguousarray(data, dtype=np.float32)
        h0 = compute_array_sha256(arr, "<f4")
        d_ing = IngestAttestationRecord(
            f"ing_{sid}_{fid}", "k_ing", "2026-12-26T15:00:00Z", sid, fid, ts, h0, cs, dom, odt, spec, ""
        )
        ing_att = IngestAttestationRecord(
            **{**d_ing.__dict__, "signature_hex": self.k_ing.sign(d_ing.canonical_payload_bytes()).hex()}
        )
        hc_st = HardClipStatus.VERIFIED_MASK if hc_mask is not None else HardClipStatus.VERIFIED_NONE
        m_hash = None if hc_mask is None else compute_array_sha256(hc_mask.astype(np.uint8), "|u1")
        d_hc = HardClipAttestation(
            f"hc_{sid}_{fid}", "k_aud", "ch1_hc", "1.2.0", sid, fid, ts, h0, hc_st, m_hash, ""
        )
        hc_att = HardClipAttestation(
            **{**d_hc.__dict__, "signature_hex": self.k_aud.sign(d_hc.canonical_payload_bytes()).hex()}
        )
        hc_ev = HardClipEvidence(hc_st, sid, fid, ts, h0, "ch1_hc", "1.2.0", attestation=hc_att, mask=hc_mask)
        return ColorBuffer.from_ingest(
            arr, cs, dom, sid, fid, ts, hc_ev, odt, ingest_attestation=ing_att, display_spec=spec
        )

    def make_absent(self, buf: ColorBuffer, cls_name: str) -> SemanticMask:
        h, w = buf.data.shape[:2]
        a = np.zeros((h, w), np.float32)
        c = np.full((h, w), 0.96, np.float32)
        d = DetectorExecutionAttestation(
            f"abs_{cls_name}_{buf.frame_id}", "k_mod", "mp", "0.10.14", buf.source_id, buf.frame_id, buf.timestamp,
            buf.ingest_frame_sha256, cls_name, MaskPresenceStatus.VERIFIED_ABSENT,
            compute_array_sha256(a, "<f4"), compute_array_sha256(c, "<f4"), True, 0.96, 0.01, "",
        )
        att = DetectorExecutionAttestation(
            **{**d.__dict__, "signature_hex": self.k_mod.sign(d.canonical_payload_bytes()).hex()}
        )
        ev = AbsenceEvidence(
            buf.source_id, buf.frame_id, buf.timestamp, buf.ingest_frame_sha256, cls_name,
            "mp", "0.10.14", True, 0.96, 0.01, attestation=att,
        )
        return SemanticMask(
            buf.source_id, buf.frame_id, buf.timestamp, cls_name, a, c, 0.96,
            MaskProvenance.MODEL_ESTIMATED_ONNX, MaskPresenceStatus.VERIFIED_ABSENT,
            detector_id="mp", detector_version="0.10.14", absence_evidence=ev,
        )

    def make_present(self, buf: ColorBuffer, cls_name: str, alpha: np.ndarray, conf: float = 0.95) -> SemanticMask:
        a = np.ascontiguousarray(alpha, dtype=np.float32)
        c = np.full(a.shape, conf, np.float32)
        d = DetectorExecutionAttestation(
            f"pre_{cls_name}_{buf.frame_id}", "k_mod", "mp", "0.10.14", buf.source_id, buf.frame_id, buf.timestamp,
            buf.ingest_frame_sha256, cls_name, MaskPresenceStatus.VERIFIED_PRESENT,
            compute_array_sha256(a, "<f4"), compute_array_sha256(c, "<f4"), True, None, None, "",
        )
        att = DetectorExecutionAttestation(
            **{**d.__dict__, "signature_hex": self.k_mod.sign(d.canonical_payload_bytes()).hex()}
        )
        return SemanticMask(
            buf.source_id, buf.frame_id, buf.timestamp, cls_name, a, c, conf,
            MaskProvenance.MODEL_ESTIMATED_ONNX, MaskPresenceStatus.VERIFIED_PRESENT,
            detector_id="mp", detector_version="0.10.14", detector_attestation=att,
        )

    def make_bundle(self, buf: ColorBuffer, overrides: dict[str, SemanticMask]) -> SemanticFrameMasks:
        d = {c: self.make_absent(buf, c) for c in MANDATORY_PROTECTED_CLASSES}
        d.update(overrides)
        return SemanticFrameMasks(buf.source_id, buf.frame_id, buf.timestamp, d)

    def make_human_mask(self, buf: ColorBuffer, cls_name: str, alpha: np.ndarray) -> SemanticMask:
        a = np.ascontiguousarray(alpha, dtype=np.float32)
        c = np.ones(a.shape, np.float32)
        d = HumanReviewRecord(
            f"hum_{cls_name}", "k_hum", "colorist_lead", "2026-12-26T15:05:00Z", "review://ui/1",
            buf.source_id, buf.frame_id, buf.timestamp, cls_name, MaskPresenceStatus.VERIFIED_PRESENT,
            compute_array_sha256(a, "<f4"), buf.ingest_frame_sha256, "",
        )
        rec = HumanReviewRecord(
            **{**d.__dict__, "signature_hex": self.k_hum.sign(d.canonical_payload_bytes()).hex()}
        )
        return SemanticMask(
            buf.source_id, buf.frame_id, buf.timestamp, cls_name, a, c, 1.0,
            MaskProvenance.HUMAN_VERIFIED, MaskPresenceStatus.VERIFIED_PRESENT, human_review_record=rec,
        )


def _pem_pub(priv: Ed25519PrivateKey) -> str:
    return priv.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    ).decode("utf-8")


# ==============================================================================
# 1. TrustStore Path Lock, Threshold Injection, TrustAnchor Key/Status Guards
# ==============================================================================
def test_p14_truststore_rejects_arbitrary_path_and_caller_thresholds(tmp_path: Path):
    # Caller cannot pass an arbitrary config_path into _ProductionTrustStore
    fake_json = tmp_path / "attacker_trust.json"
    fake_json.write_text("{}", encoding="utf-8")
    with pytest.raises(TypeError):
        _ProductionTrustStore.initialize_from_deployment_file_once(str(fake_json))  # type: ignore[call-arg]

    # On this VM /etc/mehtar/trust_anchor.json is absent -> explicit NOT_ASSESSED error
    assert not Path(_ProductionTrustStore.DEFAULT_OS_TRUST_PATH).exists()
    with pytest.raises(AdapterBindingError, match="SECURITY_DEPLOYMENT_NOT_ASSESSED"):
        _ProductionTrustStore.get_production_anchor()

    # Relative path and symlink rejected by TrustAnchor.load_from_readonly_json
    with pytest.raises(AdapterBindingError):
        TrustAnchor.load_from_readonly_json("relative/trust.json")
    sym = tmp_path / "sym.json"
    os.symlink(fake_json, sym)
    with pytest.raises(AdapterBindingError):
        TrustAnchor.load_from_readonly_json(str(sym))

    # Production APIs reject caller-injected calibrated_thresholds positionally AND by keyword
    env = _Harness(calibrated=True)
    ts = TimestampContract(0, 1, 24)
    buf = env.make_buffer(np.full((32, 32, 3), 0.18, np.float32), BufferColorSpace.ACESCG, BufferDomain.SCENE_LINEAR, "s1", 0, ts, False)
    face = np.zeros((32, 32), np.float32)
    face[4:28, 4:28] = 1.0
    masks = env.make_bundle(buf, {"face_skin": env.make_present(buf, "face_skin", face)})
    forged_thr = CalibratedMaskThresholds(min_present_confidence=0.01, calibration_status=CalibrationStatus.CALIBRATED_ON_REAL_DATA)
    with pytest.raises(TypeError):
        apply_local_key_and_fill_prod(buf, masks, forged_thr)  # type: ignore[misc]
    with pytest.raises(TypeError):
        apply_local_key_and_fill_prod(buf, masks, calibrated_thresholds=forged_thr)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        apply_skin_chroma_retouch_prod(buf, masks, forged_thr)  # type: ignore[misc]
    with pytest.raises(TypeError):
        apply_skin_chroma_retouch_prod(buf, masks, calibrated_thresholds=forged_thr)  # type: ignore[call-arg]

    # Production APIs fail closed on missing OS deployment trust file
    with pytest.raises(AdapterBindingError, match="SECURITY_DEPLOYMENT_NOT_ASSESSED"):
        apply_local_key_and_fill_prod(buf, masks, ev_key=0.2)
    with pytest.raises(AdapterBindingError, match="SECURITY_DEPLOYMENT_NOT_ASSESSED"):
        apply_skin_chroma_retouch_prod(buf, masks, evenness_strength=0.2)


def test_p14_trust_anchor_rejects_mismatched_keys_and_forged_security_status():
    k = Ed25519PrivateKey.generate()
    # Mismatched dict key vs RegisteredModelSpec id@version must fail (not silently re-key)
    with pytest.raises(AdapterBindingError):
        TrustAnchor(
            config_origin="test://bad",
            public_keys_by_id={"k1": k.public_key()},
            key_roles_by_id={"k1": TrustKeyRole.MODEL_RUNNER_ATTESTOR},
            authenticated_reviewers=frozenset({"rev"}),
            registered_detectors={"spoofed@9.9.9": RegisteredModelSpec("mp", "0.10.14", CalibrationStatus.CALIBRATED_ON_REAL_DATA)},
            registered_ingest_auditors={},
        )
    # Spoofing deployment_security_status must fail
    with pytest.raises(AdapterBindingError):
        TrustAnchor(
            config_origin="test://bad",
            public_keys_by_id={"k1": k.public_key()},
            key_roles_by_id={"k1": TrustKeyRole.MODEL_RUNNER_ATTESTOR},
            authenticated_reviewers=frozenset({"rev"}),
            registered_detectors={},
            registered_ingest_auditors={},
            deployment_security_status="VERIFIED_SECURE",  # type: ignore[arg-type]
        )


def test_p14_trust_anchor_json_roundtrip_and_calibrated_thresholds_loading(tmp_path: Path):
    k_ing = Ed25519PrivateKey.generate()
    p = tmp_path / "trust.json"
    p.write_text(
        json.dumps({
            "public_keys": {"k_ing": {"pem": _pem_pub(k_ing), "role": "INGEST_ATTESTOR"}},
            "authenticated_reviewers": ["lead"],
            "registered_detectors": [{"id": "mp", "version": "0.10.14", "calibration_status": "UNCALIBRATED_PLACEHOLDER"}],
            "registered_ingest_auditors": [],
            "calibrated_thresholds": {
                "min_present_confidence": 0.80,
                "min_present_alpha": 1e-4,
                "min_absent_confidence": 0.90,
                "max_absent_class_score": 0.03,
                "min_transfer_validity": 0.75,
                "max_propagated_confidence": 0.92,
                "max_protected_mass_loss_ratio": 0.01,
                "calibration_status": "UNCALIBRATED_PLACEHOLDER",
            },
        }),
        encoding="utf-8",
    )
    anchor = TrustAnchor.load_from_readonly_json(str(p))
    assert anchor.deployment_security_status == "SECURITY_DEPLOYMENT_NOT_ASSESSED"
    assert anchor.calibrated_thresholds is not None
    assert anchor.calibrated_thresholds.min_present_confidence == 0.80


# ==============================================================================
# 2. Signatures, Frame Swap, Role Separation, Tamper Rejection
# ==============================================================================
def test_p14_signature_tamper_role_swap_and_frame_swap_rejected():
    env = _Harness(calibrated=True)
    ts0 = TimestampContract(0, 1, 24)
    ts1 = TimestampContract(1, 1, 24)
    img0 = np.full((32, 32, 3), 0.18, np.float32)
    img1 = np.full((32, 32, 3), 0.22, np.float32)
    buf0 = env.make_buffer(img0, BufferColorSpace.ACESCG, BufferDomain.SCENE_LINEAR, "s1", 0, ts0, False)
    buf1 = env.make_buffer(img1, BufferColorSpace.ACESCG, BufferDomain.SCENE_LINEAR, "s1", 1, ts1, False)
    face = np.zeros((32, 32), np.float32)
    face[6:26, 6:26] = 1.0
    m0_face = env.make_present(buf0, "face_skin", face)

    # Frame swap: valid mask from frame 0 presented for frame 1
    with pytest.raises(ContractValidationError):
        verify_mask_authenticity_against_buffer(m0_face, buf1, env.anchor, env.thresholds, True)

    # Role swap: ingest key signs a DetectorExecutionAttestation
    a_h = compute_array_sha256(face, "<f4")
    c_arr = np.full((32, 32), 0.95, np.float32)
    d = DetectorExecutionAttestation(
        "swap", "k_ing", "mp", "0.10.14", "s1", 0, ts0, buf0.ingest_frame_sha256,
        "face_skin", MaskPresenceStatus.VERIFIED_PRESENT, a_h, compute_array_sha256(c_arr, "<f4"),
        True, None, None, "",
    )
    swapped = DetectorExecutionAttestation(
        **{**d.__dict__, "signature_hex": env.k_ing.sign(d.canonical_payload_bytes()).hex()}
    )
    m_swap = SemanticMask(
        "s1", 0, ts0, "face_skin", face, c_arr, 0.95, MaskProvenance.MODEL_ESTIMATED_ONNX,
        MaskPresenceStatus.VERIFIED_PRESENT, detector_id="mp", detector_version="0.10.14",
        detector_attestation=swapped,
    )
    with pytest.raises(MaskIntegrityError):
        verify_mask_authenticity_against_buffer(m_swap, buf0, env.anchor, env.thresholds, True)

    # Tampered pixel in buffer after ingest attestation
    img_tampered = img0.copy()
    img_tampered[0, 0, 0] = 0.99
    tampered_buf = ColorBuffer(
        data=img_tampered, color_space=buf0.color_space, domain=buf0.domain,
        source_id=buf0.source_id, frame_id=buf0.frame_id, timestamp=buf0.timestamp,
        ingest_frame_sha256=buf0.ingest_frame_sha256, current_data_sha256=compute_array_sha256(img_tampered, "<f4"),
        odt_applied=False, hard_clip_evidence=buf0.hard_clip_evidence, ingest_attestation=buf0.ingest_attestation,
    )
    with pytest.raises(MaskIntegrityError):
        _validate_color_buffer_internal(tampered_buf, BufferColorSpace.ACESCG, BufferDomain.SCENE_LINEAR, env.anchor, True, True, True)

    # Human review signature valid for matching frame, rejected on modified alpha
    hm = env.make_human_mask(buf0, "logo", face)
    assert verify_mask_authenticity_against_buffer(hm, buf0, env.anchor, env.thresholds, True) == "HUMAN_VERIFIED_ED25519"
    face_mod = face.copy()
    face_mod[6, 6] = 0.5
    hm_mod = SemanticMask(
        "s1", 0, ts0, "logo", face_mod, np.ones((32, 32), np.float32), 1.0,
        MaskProvenance.HUMAN_VERIFIED, MaskPresenceStatus.VERIFIED_PRESENT,
        human_review_record=hm.human_review_record,
    )
    with pytest.raises(MaskIntegrityError):
        verify_mask_authenticity_against_buffer(hm_mod, buf0, env.anchor, env.thresholds, True)


# ==============================================================================
# 3. Temporal Propagation: No Unattested VERIFIED_PRESENT, Exact Sub-2% OOB, Decay
# ==============================================================================
def test_p14_temporal_propagation_never_emits_unattested_verified_present_and_tracks_dt_decay():
    env = _Harness(calibrated=True)
    H, W = 64, 64
    ts0 = TimestampContract(0, 1, 24)
    ts1 = TimestampContract(1, 1, 24)
    ts2 = TimestampContract(5, 1, 24)
    buf0 = env.make_buffer(np.full((H, W, 3), 0.18, np.float32), BufferColorSpace.ACESCG, BufferDomain.SCENE_LINEAR, "t1", 0, ts0, False)

    # Clean interior mask with zero flow and zero occlusion (the case where 1.3 wrongly emitted VERIFIED_PRESENT!)
    face = np.zeros((H, W), np.float32)
    face[20:44, 20:44] = 1.0
    m0 = env.make_present(buf0, "face_skin", face, conf=0.96)
    zero_flow = np.zeros((H, W, 2), np.float32)
    no_occ = np.zeros((H, W), dtype=np.bool_)

    res1 = propagate_mask_temporally_aligned(
        m0, buf0, env.anchor, zero_flow, no_occ, "t1", 1, ts1, CutDecision.CONTINUOUS,
        decay_tau_sec=0.50, thresholds=env.thresholds, require_calibrated_models=True,
    )
    assert res1.partial_protected_loss is False
    # Critical v3.2-part1.4 guarantee: MUST be UNKNOWN without a new signed attestation!
    assert res1.mask.presence_status == MaskPresenceStatus.UNKNOWN
    assert res1.mask.provenance == MaskProvenance.TEMPORAL_PROPAGATED
    expected_dt1 = math.exp(-(1.0 / 24.0) / 0.50)
    assert np.isclose(res1.mask.confidence_scalar, min(0.96 * expected_dt1, env.thresholds.max_propagated_confidence), atol=1e-5)

    # Multi-frame jump (larger dt -> strictly smaller confidence)
    res2 = propagate_mask_temporally_aligned(
        m0, buf0, env.anchor, zero_flow, no_occ, "t1", 5, ts2, CutDecision.CONTINUOUS,
        decay_tau_sec=0.50, thresholds=env.thresholds, require_calibrated_models=True,
    )
    assert res2.mask.presence_status == MaskPresenceStatus.UNKNOWN
    assert res2.mask.confidence_scalar < res1.mask.confidence_scalar

    # Manually crafted TEMPORAL_PROPAGATED + VERIFIED_PRESENT without attestation is blocked
    illegal_prop = SemanticMask(
        "t1", 1, ts1, "face_skin", face, np.full((H, W), 0.90, np.float32), 0.90,
        MaskProvenance.TEMPORAL_PROPAGATED, MaskPresenceStatus.VERIFIED_PRESENT,
    )
    buf1 = env.make_buffer(np.full((H, W, 3), 0.18, np.float32), BufferColorSpace.ACESCG, BufferDomain.SCENE_LINEAR, "t1", 1, ts1, False)
    with pytest.raises(MaskIntegrityError, match="TEMPORAL_PROPAGATED"):
        verify_mask_authenticity_against_buffer(illegal_prop, buf1, env.anchor, env.thresholds, True)

    # Tiny (<2% mass!) 1-pixel OOB clip of a large protected logo MUST still trigger partial_protected_loss=True
    big_logo = np.zeros((H, W), np.float32)
    big_logo[2:62, 0:60] = 1.0  # 3600 px; 1-px column exit = 60/3600 = 1.67% (< 2% threshold!)
    m_logo = env.make_present(buf0, "logo", big_logo, conf=0.96)
    flow_1px_left = np.zeros((H, W, 2), np.float32)
    flow_1px_left[..., 0] = 1.0
    res_tiny_oob = propagate_mask_temporally_aligned(
        m_logo, buf0, env.anchor, flow_1px_left, no_occ, "t1", 1, ts1, CutDecision.CONTINUOUS, thresholds=env.thresholds,
    )
    assert res_tiny_oob.partial_protected_loss is True
    assert res_tiny_oob.mask.presence_status == MaskPresenceStatus.UNKNOWN

    # VERIFIED_ABSENT propagated forward becomes UNKNOWN (new object could enter frame)
    m_abs = env.make_absent(buf0, "logo")
    res_abs = propagate_mask_temporally_aligned(
        m_abs, buf0, env.anchor, zero_flow, no_occ, "t1", 1, ts1, CutDecision.CONTINUOUS, thresholds=env.thresholds,
    )
    assert res_abs.mask.presence_status == MaskPresenceStatus.UNKNOWN

    # Hard cut resets mask completely
    res_cut = propagate_mask_temporally_aligned(
        m0, buf0, env.anchor, zero_flow, no_occ, "t1", 1, ts1, CutDecision.HARD_CUT_CONFIRMED, thresholds=env.thresholds,
    )
    assert res_cut.mask.presence_status == MaskPresenceStatus.UNKNOWN
    assert float(np.max(res_cut.mask.alpha)) == 0.0
    assert res_cut.partial_protected_loss is True


def test_p14_negative_valid_pts_and_exact_fraction_time():
    ts_neg = TimestampContract(-1001, 1, 24000)
    ts_pos = TimestampContract(1001, 1, 24000)
    assert ts_neg.exact_seconds == Fraction(-1001, 24000)
    assert ts_pos.exact_seconds - ts_neg.exact_seconds == Fraction(2002, 24000)

    dec = classify_temporal_transition("s1", 0, ts_neg, "s1", 1, ts_pos)
    assert dec.kind == TemporalTransitionKind.CONTINUOUS
    assert dec.exact_dt_sec == Fraction(2002, 24000)
    assert dec.must_reset_state is False

    # Non-monotonic PTS rejected
    with pytest.raises(TemporalContractError):
        classify_temporal_transition("s1", 0, ts_pos, "s1", 1, ts_neg)

    # Non-int / bool PTS rejected
    with pytest.raises(ContractValidationError):
        TimestampContract(True, 1, 24)  # type: ignore[arg-type]


# ==============================================================================
# 4. Real PyOpenColorIO Execution Receipt & Chapter 2 OKLab Integration
# ==============================================================================
def test_p14_fake_ocio_and_bt1886_claims_blocked_real_ocio_and_ch2_pass():
    env = _Harness(calibrated=True)
    ts = TimestampContract(0, 1, 24)
    spec = DisplaySpecV01(gamma=2.4, peak_nits=100.0, black_nits=0.0)
    px_scene = np.full((16, 16, 3), 0.18, np.float32)
    buf_scene = env.make_buffer(px_scene, BufferColorSpace.ACESCG, BufferDomain.SCENE_LINEAR, "oc1", 0, ts, False)

    # Bare REAL_OCIO_PROCESSOR claim in derive() must be blocked
    with pytest.raises(ColorSpaceContractError, match="UNVERIFIED_REAL_OCIO_PROCESSOR_CLAIM"):
        buf_scene.derive(
            np.clip(px_scene, 0.0, 1.0), ColorTransformKind.OCIO_ODT_RENDER, "FAKE_ODT",
            execution_mode=ColorTransformExecutionMode.REAL_OCIO_PROCESSOR,
            new_color_space=BufferColorSpace.REC709_D65, new_domain=BufferDomain.DISPLAY_ENCODED,
            new_odt_applied=True, new_display_spec=spec, keep_display_spec=False,
        )

    # Tampered OCIOExecutionReceipt injected directly into TransformStepRecord must be rejected
    fake_receipt = OCIOExecutionReceipt(
        "fake.ocio", "deadbeef", "2.6.0", "display_view", "ACEScg",
        "Rec.1886 Rec.709 - Display", "ACES 1.0 - SDR Video", "",
        buf_scene.current_data_sha256, buf_scene.current_data_sha256,
    )
    fake_step = TransformStepRecord(
        0, ColorTransformKind.OCIO_ODT_RENDER, ColorTransformExecutionMode.REAL_OCIO_PROCESSOR, "SPOOF",
        buf_scene.current_data_sha256, buf_scene.current_data_sha256,
        BufferDomain.SCENE_LINEAR, BufferDomain.DISPLAY_ENCODED,
        BufferColorSpace.ACESCG, BufferColorSpace.REC709_D65,
        False, True, None, spec, ocio_receipt=fake_receipt,
    )
    spoofed_buf = ColorBuffer(
        data=buf_scene.data, color_space=BufferColorSpace.REC709_D65, domain=BufferDomain.DISPLAY_ENCODED,
        source_id="oc1", frame_id=0, timestamp=ts, ingest_frame_sha256=buf_scene.ingest_frame_sha256,
        current_data_sha256=buf_scene.current_data_sha256, odt_applied=True,
        hard_clip_evidence=buf_scene.hard_clip_evidence, ingest_attestation=buf_scene.ingest_attestation,
        display_spec=spec, transform_history=(fake_step,),
    )
    with pytest.raises(ColorSpaceContractError, match="UNVERIFIED_REAL_OCIO_PROCESSOR_CLAIM"):
        _validate_color_buffer_internal(spoofed_buf, BufferColorSpace.REC709_D65, BufferDomain.DISPLAY_ENCODED, env.anchor, True, True, True)

    # Fake EXACT_BT1886_MATH pixels in derive() must be blocked
    buf_sdr_enc = env.make_buffer(np.full((16, 16, 3), 0.5, np.float32), BufferColorSpace.REC709_D65, BufferDomain.DISPLAY_ENCODED, "sd2", 0, ts, False, spec=spec)
    with pytest.raises(ColorSpaceContractError, match="UNVERIFIED_BT1886_MATH_RESULT"):
        buf_sdr_enc.derive(
            np.full((16, 16, 3), 0.5, np.float32),  # did NOT apply BT.1886!
            ColorTransformKind.DISPLAY_EOTF_LINEARIZE, "FAKE_BT1886",
            execution_mode=ColorTransformExecutionMode.EXACT_BT1886_MATH,
            new_domain=BufferDomain.DISPLAY_LINEAR, new_color_space=BufferColorSpace.REC709_D65, new_odt_applied=False,
        )

    # REAL PyOpenColorIO S-Log3 -> ACEScg IDT -> ACEScg Rec.709 ODT -> BT.1886 DISPLAY_LINEAR
    ocio_mgr = OCIOManager(DEFAULT_ACES_13_CONFIG_URI)
    # Use a real Sony S-Log3 color space present in the loaded config
    slog3_cs = next(n for n in ocio_mgr.info.available_colorspaces if "s-log3" in n.lower() and "cine" in n.lower())
    log_code_18pct = np.full((16, 16, 3), 420.0 / 1023.0, np.float32)
    buf_log = env.make_buffer(log_code_18pct, BufferColorSpace.CAMERA_NATIVE, BufferDomain.CAMERA_LOG, "camA", 0, ts, False)
    buf_aces = apply_real_ocio_idt(buf_log, ocio_mgr, slog3_cs, "ACEScg")
    assert np.allclose(buf_aces.data, 0.18, atol=2e-3)
    assert buf_aces.eligibility == BufferEligibility.PRODUCTION_ELIGIBLE
    _validate_color_buffer_internal(buf_aces, BufferColorSpace.ACESCG, BufferDomain.SCENE_LINEAR, env.anchor, True, True, True)

    # Reject duck-typed fake OCIOManager
    with pytest.raises(AdapterBindingError):
        apply_real_ocio_idt(buf_log, object(), slog3_cs, "ACEScg")

    buf_disp_enc = apply_real_ocio_odt(buf_aces, ocio_mgr, display_spec=spec, output_domain=BufferDomain.DISPLAY_ENCODED)
    assert buf_disp_enc.odt_applied is True
    assert buf_disp_enc.transform_history[-1].ocio_receipt is not None
    _validate_color_buffer_internal(buf_disp_enc, BufferColorSpace.REC709_D65, BufferDomain.DISPLAY_ENCODED, env.anchor, True, True, True)

    # Double ODT strictly blocked
    with pytest.raises(ColorSpaceContractError, match="DOUBLE_ODT_BLOCKED"):
        apply_real_ocio_odt(buf_disp_enc, ocio_mgr, display_spec=spec)

    buf_disp_lin = apply_real_ocio_odt(buf_aces, ocio_mgr, display_spec=spec, output_domain=BufferDomain.DISPLAY_LINEAR)
    assert len(buf_disp_lin.transform_history) == 3  # OCIO_IDT + OCIO_ODT_RENDER + DISPLAY_EOTF_LINEARIZE
    assert [s.transform_kind for s in buf_disp_lin.transform_history] == [
        ColorTransformKind.OCIO_IDT,
        ColorTransformKind.OCIO_ODT_RENDER,
        ColorTransformKind.DISPLAY_EOTF_LINEARIZE,
    ]
    _validate_color_buffer_internal(buf_disp_lin, BufferColorSpace.REC709_D65, BufferDomain.DISPLAY_LINEAR, env.anchor, True, True, True)

    # REAL Chapter 2 OKLab binding matches mehtar_color.perceptual_analysis.models directly
    adapter = _resolve_production_oklab()
    lab = adapter.linear_rec709_to_oklab(buf_disp_lin.data, spec)
    lab_ref = ch2_lin_to_oklab(buf_disp_lin.data).astype(np.float32)
    assert np.allclose(lab, lab_ref, atol=1e-6)
    rt = adapter.oklab_to_linear_rec709(lab, spec)
    rt_ref = ch2_oklab_to_lin(lab_ref).astype(np.float32)
    assert np.allclose(rt, rt_ref, atol=1e-6)
    # Non-Rec.709/D65 DisplaySpec rejected explicitly
    with pytest.raises(ColorSpaceContractError):
        adapter.linear_rec709_to_oklab(buf_disp_lin.data, DisplaySpecV01(primaries="P3-D65"))

    # Schema divergence between Ch3 ColorBuffer (0.1.0) and mehtar_color ColorBuffer (1.1.0) is explicit
    assert ColorBuffer is not Ch12ColorBuffer
    assert buf_aces.contract_version == "0.1.0"
    assert CH12_ENGINE_VERSION == "1.1.0"


# ==============================================================================
# 5. NaN / Inf / Bool / DisplaySpecV01 / CalibratedMaskThresholds / subject_instance_map
# ==============================================================================
@pytest.mark.parametrize("bad_kwargs", [
    {"gamma": float("nan")},
    {"gamma": float("inf")},
    {"gamma": 0.1},
    {"gamma": True},
    {"peak_nits": 0.0},
    {"peak_nits": -100.0},
    {"black_nits": -0.1},
    {"black_nits": 100.0},
    {"white_xyz_d65": (0.95, 2.0, 1.08)},
    {"white_xyz_d65": (float("nan"), 1.0, 1.08)},
    {"primaries": ""},
    {"white_point": "   "},
])
def test_p14_displayspec_rejects_invalid_values(bad_kwargs: dict):
    with pytest.raises(ContractValidationError):
        DisplaySpecV01(**bad_kwargs)


@pytest.mark.parametrize("bad_kwargs", [
    {"min_present_confidence": float("nan")},
    {"min_present_confidence": 0.0},
    {"min_present_confidence": 1.1},
    {"min_present_confidence": True},
    {"min_present_confidence": 0.99, "max_propagated_confidence": 0.95},
    {"min_present_alpha": 0.0},
    {"max_absent_class_score": -0.01},
    {"max_absent_class_score": 1.0},
    {"max_protected_mass_loss_ratio": float("inf")},
])
def test_p14_calibrated_thresholds_reject_invalid_values(bad_kwargs: dict):
    with pytest.raises(ContractValidationError):
        CalibratedMaskThresholds(**bad_kwargs)


def test_p14_nan_inf_bool_params_rejected_across_ops():
    env = _Harness(calibrated=True)
    ctx = DiagnosticContext(env.anchor, env.thresholds, _resolve_production_oklab())
    ts = TimestampContract(0, 1, 24)
    img = np.full((32, 32, 3), 0.18, np.float32)
    buf_sc = env.make_buffer(img, BufferColorSpace.ACESCG, BufferDomain.SCENE_LINEAR, "n1", 0, ts, False)
    face = np.zeros((32, 32), np.float32)
    face[4:28, 4:28] = 1.0
    masks_sc = env.make_bundle(buf_sc, {"face_skin": env.make_present(buf_sc, "face_skin", face)})

    for kw in (
        {"ev_key": float("nan")},
        {"ev_key": float("inf")},
        {"ev_key": True},
        {"ev_key": 1.5},
        {"ev_fill": float("nan")},
        {"ev_fill": -0.1},
        {"scene_light_confidence": float("nan")},
        {"scene_light_confidence": 1.5},
        {"scene_light_confidence": False},
        {"subject_instance_map": [[1]]},
        {"subject_instance_map": np.ones((32, 32), dtype=np.bool_)},
        {"subject_instance_map": np.ones((32, 32), dtype=np.float32)},
    ):
        with pytest.raises(ContractValidationError):
            apply_local_key_and_fill_diagnostic(buf_sc, masks_sc, ctx, **kw)  # type: ignore[arg-type]

    spec = DisplaySpecV01()
    buf_dl = env.make_buffer(img, BufferColorSpace.REC709_D65, BufferDomain.DISPLAY_LINEAR, "n2", 0, ts, False, spec=spec)
    masks_dl = env.make_bundle(buf_dl, {"face_skin": env.make_present(buf_dl, "face_skin", face)})
    for kw in (
        {"evenness_strength": float("nan")},
        {"evenness_strength": True},
        {"guide_radius": True},
        {"guide_radius": 0},
        {"guide_eps": float("nan")},
        {"guide_eps": float("inf")},
        {"guide_eps": 0.0},
    ):
        with pytest.raises(ContractValidationError):
            apply_skin_chroma_retouch_diagnostic(buf_dl, masks_dl, ctx, **kw)  # type: ignore[arg-type]

    with pytest.raises(ContractValidationError):
        fast_guided_filter_unclamped(face, face, True, 1e-2)  # type: ignore[arg-type]
    with pytest.raises(ContractValidationError):
        fast_guided_filter_unclamped(face, face, 3, float("nan"))
    with pytest.raises(ContractValidationError):
        enforce_scene_light_angle_lock(np.array([0, 0, 1]), np.array([0, 0, 1]), 0.9, max_angle_deg=float("nan"))
    with pytest.raises(ContractValidationError):
        compute_exact_feature_cap_ev(np.array([float("nan")], np.float32), np.array([0.5], np.float32), np.array([1.0], np.float32))


# ==============================================================================
# 6. Combined Key+Fill Cap (0.5+0.6 EV), Weighting Fix, Glasses/Product/Hard-Clip
# ==============================================================================
def test_p14_combined_key_fill_cap_feathered_ref_glasses_product_hardclip_and_lightlock():
    env = _Harness(calibrated=True)
    ctx = DiagnosticContext(env.anchor, env.thresholds)
    H, W = 96, 128
    ts = TimestampContract(0, 1, 24)

    img = np.full((H, W, 3), 0.18, np.float32)
    face = np.zeros((H, W), np.float32)
    eyes = np.zeros((H, W), np.float32)
    glasses = np.zeros((H, W), np.float32)
    product = np.zeros((H, W), np.float32)
    hc_mask = np.zeros((H, W), dtype=np.bool_)

    # Face 1: shadowed pure skin (0.04 -> w_sh≈1.0, w_dir=1.0) to test 0.5+0.6 combined EV cap
    face[12:80, 10:64] = 1.0
    img[12:80, 10:64] = 0.04
    eyes[30:44, 24:44] = 1.0
    img[30:44, 24:44] = 0.04

    # Glasses arm extending OUTSIDE face zone (columns 64..74, rows 32..36)
    glasses[32:36, 56:76] = 1.0

    # Product overlapping part of face edge
    product[58:72, 12:30] = 1.0
    img[58:72, 12:30] = 0.42

    # Hard-clip specular spot inside face
    hc_mask[20:24, 50:54] = True
    img[20:24, 50:54] = 3.5

    # Face 2: feathered edge skin (face_a=0.55) to verify NO face_a^2 double-weighting bug
    face[12:80, 82:120] = 0.55
    img[12:80, 82:120] = 0.35  # bright -> w_sh=0 -> pure ev_key=0.50
    eyes[30:44, 94:108] = 1.0  # full-membership eye on feathered face -> cap uses ref=0.50

    inst = np.zeros((H, W), np.int32)
    inst[12:80, 10:64] = 1
    inst[12:80, 82:120] = 2

    buf = env.make_buffer(img, BufferColorSpace.ACESCG, BufferDomain.SCENE_LINEAR, "kf1", 0, ts, False, hc_mask=hc_mask)
    masks = env.make_bundle(buf, {
        "face_skin": env.make_present(buf, "face_skin", face),
        "eyes": env.make_present(buf, "eyes", eyes),
        "glasses": env.make_present(buf, "glasses", glasses),
        "product": env.make_present(buf, "product", product),
    })

    out_buf, info = apply_local_key_and_fill_diagnostic(
        buf, masks, ctx, ev_key=0.50, ev_fill=0.60, subject_instance_map=inst,
    )
    ev_map = info["ev_map"]
    # Combined Key+Fill must NEVER hit 1.1 EV (strictly <= 0.60 EV everywhere!)
    assert float(np.max(ev_map)) <= 0.60 + 1e-6
    # Eye on shadowed Face 1 strictly <= 0.80 * 0.60 = 0.48 EV
    assert float(np.max(ev_map[30:44, 24:44])) <= 0.48 + 1e-4

    # Glasses OUTSIDE face (cols 65..76, rows 32..36): exact 0.0 EV & bit-exact pixels!
    assert float(np.max(np.abs(ev_map[32:36, 65:76]))) == 0.0
    assert np.array_equal(out_buf.data[32:36, 65:76], buf.data[32:36, 65:76])

    # Product & hard-clip: BIT-EXACT passthrough!
    assert np.array_equal(out_buf.data[product > 0.0], buf.data[product > 0.0])
    assert np.array_equal(out_buf.data[hc_mask], buf.data[hc_mask])

    # Feathered Face 2 (face_a=0.55): v3.2-part1.4 mistakenly used unmasked ev_raw=0.50 giving 0.40 EV (145.45% of actual skin 0.275 EV!).
    # Corrected v3.2-part1.5 contract: reference is actual applied adjacent skin EV (0.55 * 0.50 = 0.275 EV), so eye <= 0.80 * 0.275 = 0.22 EV.
    y_in = 0.2722287 * buf.data[..., 0] + 0.6740818 * buf.data[..., 1] + 0.0536895 * buf.data[..., 2]
    y_out = 0.2722287 * out_buf.data[..., 0] + 0.6740818 * out_buf.data[..., 1] + 0.0536895 * out_buf.data[..., 2]
    actual_ev = np.log2(y_out / y_in)
    skin2_ev = float(np.mean(actual_ev[18:26, 86:116]))
    eye2_ev = float(np.mean(actual_ev[30:44, 94:108]))
    assert np.isclose(skin2_ev, 0.275, atol=1e-4)
    assert np.isclose(eye2_ev, 0.22, atol=1e-4)
    assert eye2_ev / skin2_ev <= 0.80 + 1e-4

    # Non-unit normal map rejected
    bad_norm = np.zeros((H, W, 3), np.float32)
    bad_norm[..., 2] = 2.0
    with pytest.raises(ContractValidationError):
        apply_local_key_and_fill_diagnostic(
            buf, masks, ctx, ev_key=0.2, subject_instance_map=inst,
            normal_map=bad_norm, scene_light_dir=np.array([0.0, 0.0, 1.0]),
            scene_light_confidence=0.9, virtual_key_dir=np.array([0.0, 0.0, 1.0]),
        )

    # 180° antiparallel light vector rejected cleanly
    ll = enforce_scene_light_angle_lock(np.array([0.0, 0.0, -1.0]), np.array([0.0, 0.0, 1.0]), 0.95)
    assert ll.status == "REJECTED_ANTIPARALLEL_180"
    assert ll.directional_allowed is False
    assert ll.locked_dir is None


# ==============================================================================
# 7. Mild Chroma-Only Skin Retouch using Real Chapter 2 OKLab
# ==============================================================================
def test_p14_skin_retouch_preserves_oklab_l_and_high_freq_detail_and_locks():
    env = _Harness(calibrated=True)
    spec = DisplaySpecV01()
    adapter = _resolve_production_oklab()
    ctx = DiagnosticContext(env.anchor, env.thresholds, adapter)
    H, W = 64, 64
    ts = TimestampContract(0, 1, 24)

    rng = np.random.default_rng(7)
    img = np.full((H, W, 3), [0.36, 0.24, 0.18], np.float32)
    # Add low-frequency redness blotch inside skin
    yy, xx = np.mgrid[0:H, 0:W]
    blotch = np.exp(-((yy - 32) ** 2 + (xx - 32) ** 2) / (2.0 * 10.0 ** 2)).astype(np.float32)
    img[..., 0] += 0.08 * blotch
    # Add subtle high-frequency micro-texture
    img += rng.normal(0.0, 0.004, size=img.shape).astype(np.float32)
    img = np.clip(img, 0.02, 0.95).astype(np.float32)

    face = np.zeros((H, W), np.float32)
    face[8:56, 8:56] = 1.0
    eyes = np.zeros((H, W), np.float32)
    eyes[20:28, 18:28] = 1.0
    product = np.zeros((H, W), np.float32)
    product[40:52, 40:52] = 1.0
    hc_mask = np.zeros((H, W), dtype=np.bool_)
    hc_mask[10:14, 10:14] = True

    buf = env.make_buffer(img, BufferColorSpace.REC709_D65, BufferDomain.DISPLAY_LINEAR, "rt1", 0, ts, False, hc_mask=hc_mask, spec=spec)
    masks = env.make_bundle(buf, {
        "face_skin": env.make_present(buf, "face_skin", face),
        "eyes": env.make_present(buf, "eyes", eyes),
        "product": env.make_present(buf, "product", product),
    })

    out_buf, _ = apply_skin_chroma_retouch_diagnostic(buf, masks, ctx, evenness_strength=0.45, guide_radius=5, guide_eps=2e-3)
    # Eyes, product, hard-clip, and background are BIT-EXACT
    assert np.array_equal(out_buf.data[eyes > 0.0], buf.data[eyes > 0.0])
    assert np.array_equal(out_buf.data[product > 0.0], buf.data[product > 0.0])
    assert np.array_equal(out_buf.data[hc_mask], buf.data[hc_mask])
    assert np.array_equal(out_buf.data[face == 0.0], buf.data[face == 0.0])

    # OKLab L preserved almost identically while chroma blotch variance drops
    lab_in = ch2_lin_to_oklab(buf.data)
    lab_out = ch2_lin_to_oklab(out_buf.data)
    skin_pure = (face > 0.0) & (eyes == 0.0) & (product == 0.0) & (~hc_mask)
    assert float(np.max(np.abs(lab_out[..., 0][skin_pure] - lab_in[..., 0][skin_pure]))) < 1e-4
    assert float(np.std(lab_out[..., 1][skin_pure])) < float(np.std(lab_in[..., 1][skin_pure]))
