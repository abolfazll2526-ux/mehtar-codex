"""
MEHTAR Chapter 3 v3.2-part1.3 — Complete Independent Positive & Negative Audit Suite
Execution Status: IMPLEMENTED_UNTESTED (No test executed in this session; do NOT report PASS).
Every bug from v3.2-part1.2 has a dedicated regression/violation test here.
"""
from dataclasses import FrozenInstanceError
from fractions import Fraction
import numpy as np
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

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
    OperationType,
    PRODUCTION_POLICIES,
    RegisteredModelSpec,
    SemanticFrameMasks,
    SemanticMask,
    TimestampContract,
    TransformStepRecord,
    TrustAnchor,
    TrustKeyRole,
    UnsafeMaskOperationError,
    _validate_color_buffer_internal,
    apply_local_key_and_fill_diagnostic,
    apply_local_key_and_fill_prod,
    apply_skin_chroma_retouch_diagnostic,
    apply_skin_chroma_retouch_prod,
    compute_array_sha256,
    compute_exact_feature_cap_ev,
    propagate_mask_temporally_aligned,
)


# ==============================================================================
# Fixture کاملاً ایزوله با ۴ نقش کلید جداگانه (فقط در کد تست)
# ==============================================================================
class _IsolatedServicesHarness:
    def __init__(self, calibrated: bool = True):
        self._k_ingest = Ed25519PrivateKey.generate()
        self._k_auditor = Ed25519PrivateKey.generate()
        self._k_model = Ed25519PrivateKey.generate()
        self._k_human = Ed25519PrivateKey.generate()
        cal = CalibrationStatus.CALIBRATED_ON_REAL_DATA if calibrated else CalibrationStatus.UNCALIBRATED_PLACEHOLDER
        self.anchor = TrustAnchor(
            config_origin="test://isolated",
            public_keys_by_id={
                "k_ing": self._k_ingest.public_key(),
                "k_aud": self._k_auditor.public_key(),
                "k_mod": self._k_model.public_key(),
                "k_hum": self._k_human.public_key(),
            },
            key_roles_by_id={
                "k_ing": TrustKeyRole.INGEST_ATTESTOR,
                "k_aud": TrustKeyRole.INGEST_AUDITOR_ATTESTOR,
                "k_mod": TrustKeyRole.MODEL_RUNNER_ATTESTOR,
                "k_hum": TrustKeyRole.HUMAN_REVIEWER_AUTHORITY,
            },
            authenticated_reviewers=frozenset({"senior_colorist_01"}),
            registered_detectors={"mp@0.10.14": RegisteredModelSpec("mp", "0.10.14", cal)},
            registered_ingest_auditors={"ch1_hc@1.2.0": RegisteredModelSpec("ch1_hc", "1.2.0", cal)},
        )
        self.thresholds = CalibratedMaskThresholds(calibration_status=cal)

    def make_buffer(self, data: np.ndarray, cs: BufferColorSpace, dom: BufferDomain,
                    sid: str, fid: int, ts: TimestampContract, odt: bool,
                    hc_mask: np.ndarray | None = None, spec: DisplaySpecV01 | None = None) -> ColorBuffer:
        h0 = compute_array_sha256(data.astype(np.float32), "<f4")
        d_ing = IngestAttestationRecord(
            f"ing_{sid}_{fid}", "k_ing", "2026-12-26T10:00:00Z", sid, fid, ts, h0, cs, dom, odt, spec, ""
        )
        ing_att = IngestAttestationRecord(**{**d_ing.__dict__, "signature_hex": self._k_ingest.sign(d_ing.canonical_payload_bytes()).hex()})

        hc_st = HardClipStatus.VERIFIED_MASK if hc_mask is not None else HardClipStatus.VERIFIED_NONE
        m_hash = None if hc_mask is None else compute_array_sha256(hc_mask.astype(np.uint8), "|u1")
        d_hc = HardClipAttestation(f"hc_{sid}_{fid}", "k_aud", "ch1_hc", "1.2.0", sid, fid, ts, h0, hc_st, m_hash, "")
        hc_att = HardClipAttestation(**{**d_hc.__dict__, "signature_hex": self._k_auditor.sign(d_hc.canonical_payload_bytes()).hex()})
        hc_ev = HardClipEvidence(hc_st, sid, fid, ts, h0, "ch1_hc", "1.2.0", attestation=hc_att, mask=hc_mask)
        return ColorBuffer.from_ingest(data, cs, dom, sid, fid, ts, hc_ev, odt, ingest_attestation=ing_att, display_spec=spec)

    def make_attested_absent(self, buf: ColorBuffer, cls_name: str) -> SemanticMask:
        H, W = buf.data.shape[:2]
        a = np.zeros((H, W), np.float32)
        c = np.full((H, W), 0.96, np.float32)
        d = DetectorExecutionAttestation(
            f"det_abs_{cls_name}", "k_mod", "mp", "0.10.14", buf.source_id, buf.frame_id, buf.timestamp,
            buf.ingest_frame_sha256, cls_name, MaskPresenceStatus.VERIFIED_ABSENT,
            compute_array_sha256(a, "<f4"), compute_array_sha256(c, "<f4"), True, 0.96, 0.01, "",
        )
        att = DetectorExecutionAttestation(**{**d.__dict__, "signature_hex": self._k_model.sign(d.canonical_payload_bytes()).hex()})
        ev = AbsenceEvidence(buf.source_id, buf.frame_id, buf.timestamp, buf.ingest_frame_sha256, cls_name,
                             "mp", "0.10.14", True, 0.96, 0.01, attestation=att)
        return SemanticMask(buf.source_id, buf.frame_id, buf.timestamp, cls_name, a, c, 0.96,
                            MaskProvenance.MODEL_ESTIMATED_ONNX, MaskPresenceStatus.VERIFIED_ABSENT,
                            detector_id="mp", detector_version="0.10.14", absence_evidence=ev)

    def make_attested_present(self, buf: ColorBuffer, cls_name: str, alpha: np.ndarray, conf: float = 0.95) -> SemanticMask:
        a = alpha.astype(np.float32)
        c = np.full(a.shape, conf, np.float32)
        d = DetectorExecutionAttestation(
            f"det_pre_{cls_name}", "k_mod", "mp", "0.10.14", buf.source_id, buf.frame_id, buf.timestamp,
            buf.ingest_frame_sha256, cls_name, MaskPresenceStatus.VERIFIED_PRESENT,
            compute_array_sha256(a, "<f4"), compute_array_sha256(c, "<f4"), True, None, None, "",
        )
        att = DetectorExecutionAttestation(**{**d.__dict__, "signature_hex": self._k_model.sign(d.canonical_payload_bytes()).hex()})
        return SemanticMask(buf.source_id, buf.frame_id, buf.timestamp, cls_name, a, c, conf,
                            MaskProvenance.MODEL_ESTIMATED_ONNX, MaskPresenceStatus.VERIFIED_PRESENT,
                            detector_id="mp", detector_version="0.10.14", detector_attestation=att)

    def make_bundle(self, buf: ColorBuffer, overrides: dict) -> SemanticFrameMasks:
        d = {c: self.make_attested_absent(buf, c) for c in MANDATORY_PROTECTED_CLASSES}
        d.update(overrides)
        return SemanticFrameMasks(buf.source_id, buf.frame_id, buf.timestamp, d)


class _DiagOKLabStub:
    _M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                    [0.2119034982, 0.6806995451, 0.1073969566],
                    [0.0883024619, 0.2817188376, 0.6299787005]], np.float32)
    _M2 = np.array([[0.2104542553,  0.7936177850, -0.0040720468],
                    [1.9779984951, -2.4285922050,  0.4505937099],
                    [0.0259040371,  0.7827717662, -0.8086757660]], np.float32)
    _I1 = np.array([[1.0,  0.3963377774,  0.2158037573],
                    [1.0, -0.1055613458, -0.0638541728],
                    [1.0, -0.0894841775, -1.2914855480]], np.float32)
    _I2 = np.array([[ 4.0767416621, -3.3077115913,  0.2309699292],
                    [-1.2684380046,  2.6097574011, -0.3413193965],
                    [-0.0041960863, -0.7034186147,  1.7076147010]], np.float32)
    def linear_rec709_to_oklab(self, rgb_lin: np.ndarray, spec: DisplaySpecV01) -> np.ndarray:
        return np.tensordot(np.cbrt(np.tensordot(rgb_lin, self._M1.T, axes=([-1], [0]))), self._M2.T, axes=([-1], [0])).astype(np.float32)
    def oklab_to_linear_rec709(self, oklab: np.ndarray, spec: DisplaySpecV01) -> np.ndarray:
        c = np.tensordot(oklab, self._I1.T, axes=([-1], [0]))
        return np.tensordot(c * c * c, self._I2.T, axes=([-1], [0])).astype(np.float32)


# ==============================================================================
# ۱ و ۲. تست‌های نقض دورزدن TrustAnchor و قفل حالت تولید (بند ۱ و ۲)
# ==============================================================================
def test_01_prod_api_rejects_caller_trust_anchor_and_all_bypass_flags():
    """[IMPLEMENTED_UNTESTED] در API تولید، تزریق trust_anchor یا هر ۳ پرچم دورزننده باید با TypeError رد شود."""
    env = _IsolatedServicesHarness(calibrated=True)
    ts = TimestampContract(0, 1, 24)
    buf = env.make_buffer(np.full((32, 32, 3), 0.18, np.float32), BufferColorSpace.ACESCG, BufferDomain.SCENE_LINEAR, "c1", 0, ts, False)
    face = np.zeros((32, 32), np.float32); face[6:26, 6:26] = 1.0
    masks = env.make_bundle(buf, {"face_skin": env.make_attested_present(buf, "face_skin", face)})

    # نقض ۱: تزریق trust_anchor خودساخته به API تولید غیرممکن است
    with pytest.raises(TypeError):
        apply_local_key_and_fill_prod(buf, masks, env.thresholds, trust_anchor=env.anchor)  # type: ignore

    # نقض ۲: هر سه پرچم دورزننده در API تولید وجود ندارند و با TypeError رد می‌شوند
    with pytest.raises(TypeError):
        apply_local_key_and_fill_prod(buf, masks, env.thresholds, require_attested_ingest=False)  # type: ignore
    with pytest.raises(TypeError):
        apply_local_key_and_fill_prod(buf, masks, env.thresholds, require_calibrated_models=False)  # type: ignore
    with pytest.raises(TypeError):
        apply_skin_chroma_retouch_prod(buf, masks, env.thresholds, allow_unverified_test_adapter=True)  # type: ignore

    # نقض ۳: خروجی مسیر تشخیصی DIAGNOSTIC_ONLY_NOT_FOR_PRODUCTION است و در اعتبارسنجی تولید رد می‌شود
    ctx = DiagnosticContext(env.anchor, env.thresholds, _DiagOKLabStub())
    diag_out, _ = apply_local_key_and_fill_diagnostic(buf, masks, ctx, ev_key=0.20)
    assert diag_out.eligibility == BufferEligibility.DIAGNOSTIC_ONLY_NOT_FOR_PRODUCTION
    with pytest.raises(MaskIntegrityError):
        _validate_color_buffer_internal(
            diag_out, BufferColorSpace.ACESCG, BufferDomain.SCENE_LINEAR, env.anchor,
            require_production_eligible=True, require_calibrated_auditor=True, require_real_color_transforms=True,
        )


# ==============================================================================
# ۳. تست‌های نقض جعل شواهد مدل/ممیز و نبود detector_id در VERIFIED_PRESENT (بند ۳)
# ==============================================================================
def test_02_forged_evidence_without_attestation_missing_detector_and_uncalibrated_blocked():
    """[IMPLEMENTED_UNTESTED] جعل Absence/HardClip صرفاً با نام ثبت‌شده، PRESENT بی‌مدل و مدل کالیبره‌نشده مسدودند."""
    env = _IsolatedServicesHarness(calibrated=True)
    ts = TimestampContract(0, 1, 24)
    img = np.full((32, 32, 3), 0.18, np.float32)
    buf = env.make_buffer(img, BufferColorSpace.ACESCG, BufferDomain.SCENE_LINEAR, "c1", 0, ts, False)
    ctx = DiagnosticContext(env.anchor, env.thresholds)
    face = np.zeros((32, 32), np.float32); face[6:26, 6:26] = 1.0

    # الف) جعل HardClipEvidence صرفاً با نام ثبت‌شده "ch1_hc@1.2.0" اما بدون HardClipAttestation امضاشده
    forged_hc = HardClipEvidence(HardClipStatus.VERIFIED_NONE, "c1", 0, ts, buf.ingest_frame_sha256, "ch1_hc", "1.2.0", attestation=None)
    buf_forged_hc = ColorBuffer.from_ingest(
        img, BufferColorSpace.ACESCG, BufferDomain.SCENE_LINEAR, "c1", 0, ts, forged_hc, False, ingest_attestation=buf.ingest_attestation
    )
    masks_ok = env.make_bundle(buf_forged_hc, {"face_skin": env.make_attested_present(buf_forged_hc, "face_skin", face)})
    with pytest.raises(MaskIntegrityError):
        apply_local_key_and_fill_diagnostic(buf_forged_hc, masks_ok, ctx, ev_key=0.20)

    # ب) جعل AbsenceEvidence صرفاً با نام ثبت‌شده "mp@0.10.14" اما بدون DetectorExecutionAttestation
    forged_abs_ev = AbsenceEvidence("c1", 0, ts, buf.ingest_frame_sha256, "logo", "mp", "0.10.14", True, 0.99, 0.0, attestation=None)
    forged_abs_m = SemanticMask(
        "c1", 0, ts, "logo", np.zeros((32, 32), np.float32), np.full((32, 32), 0.99, np.float32), 0.99,
        MaskProvenance.MODEL_ESTIMATED_ONNX, MaskPresenceStatus.VERIFIED_ABSENT,
        detector_id="mp", detector_version="0.10.14", absence_evidence=forged_abs_ev,
    )
    with pytest.raises(MaskIntegrityError):
        apply_local_key_and_fill_diagnostic(buf, env.make_bundle(buf, {"face_skin": env.make_attested_present(buf, "face_skin", face), "logo": forged_abs_m}), ctx, ev_key=0.20)

    # ج) VERIFIED_PRESENT بدون detector_id/version باید مسدود شود (در 3.2-part1.2 از else رد می‌شد!)
    no_det_present = SemanticMask(
        "c1", 0, ts, "face_skin", face, np.full((32, 32), 0.95, np.float32), 0.95,
        MaskProvenance.MODEL_ESTIMATED_ONNX, MaskPresenceStatus.VERIFIED_PRESENT,
        detector_id=None, detector_version=None, detector_attestation=None,
    )
    with pytest.raises(MaskIntegrityError):
        apply_local_key_and_fill_diagnostic(buf, env.make_bundle(buf, {"face_skin": no_det_present}), ctx, ev_key=0.20)

    # د) وضعیت UNCALIBRATED در حالت require_calibrated_auditor/models=True (تولید) مسدود است
    env_uncl = _IsolatedServicesHarness(calibrated=False)
    buf_u = env_uncl.make_buffer(img, BufferColorSpace.ACESCG, BufferDomain.SCENE_LINEAR, "c1", 0, ts, False)
    with pytest.raises(UnsafeMaskOperationError):
        _validate_color_buffer_internal(
            buf_u, BufferColorSpace.ACESCG, BufferDomain.SCENE_LINEAR, env_uncl.anchor,
            require_production_eligible=True, require_calibrated_auditor=True, require_real_color_transforms=True,
        )


# ==============================================================================
# ۴ و ۵. تست نقض subject_instance_map تمام‌صفر/مشترک + تست عددی دقیق M(f) روی f=0, 1e-4, 0.25, 0.5, 1.0 (بند ۴ و ۵)
# ==============================================================================
def test_03_subject_instance_map_zero_or_shared_blocked_and_exact_cap_math():
    """[IMPLEMENTED_UNTESTED] بازتولید باگ 1.1 EV در نقشه صفر 3.2-part1.2 + راستی‌آزمایی عددی دقیق M(f)."""
    env = _IsolatedServicesHarness(calibrated=True)
    ctx = DiagnosticContext(env.anchor, env.thresholds)
    H, W = 96, 144
    ts = TimestampContract(0, 1, 24)

    img = np.full((H, W, 3), 0.10, np.float32)
    face = np.zeros((H, W), np.float32)
    eyes = np.zeros((H, W), np.float32)
    # دو چهره گسسته
    face[16:80, 12:64] = 1.0; img[16:80, 12:64] = 0.35
    eyes[36:48, 24:48] = 1.0; img[36:48, 24:48] = 0.04
    face[16:80, 80:132] = 1.0; img[16:80, 80:132] = 0.05
    eyes[36:48, 94:118] = 1.0; img[36:48, 94:118] = 0.04

    buf = env.make_buffer(img, BufferColorSpace.ACESCG, BufferDomain.SCENE_LINEAR, "mf", 0, ts, False)
    masks = env.make_bundle(buf, {
        "face_skin": env.make_attested_present(buf, "face_skin", face),
        "eyes": env.make_attested_present(buf, "eyes", eyes),
    })

    # الف) بازتولید باگ نسخه 3.2-part1.2: subject_instance_map کاملاً صفر باید Fail-Closed شود (نه 1.1 EV!)
    zero_inst = np.zeros((H, W), dtype=np.int32)
    with pytest.raises(UnsafeMaskOperationError):
        apply_local_key_and_fill_diagnostic(buf, masks, ctx, ev_key=0.50, ev_fill=0.60, subject_instance_map=zero_inst)

    # ب) پوشش ناقص: چشم بدون شناسه (0) در حالی که پوست شناسه 1 دارد -> Fail-Closed
    partial_inst = np.where(face > 0, 1, 0).astype(np.int32)
    partial_inst[36:48, 24:48] = 0
    with pytest.raises(UnsafeMaskOperationError):
        apply_local_key_and_fill_diagnostic(buf, masks, ctx, ev_key=0.50, ev_fill=0.60, subject_instance_map=partial_inst)

    # ج) اختلاط دو چهره گسسته با یک شناسه مشترک (هر دو id=1) -> مسدودسازی
    shared_inst = np.where(face > 0, 1, 0).astype(np.int32)
    with pytest.raises(UnsafeMaskOperationError):
        apply_local_key_and_fill_diagnostic(buf, masks, ctx, ev_key=0.50, ev_fill=0.60, subject_instance_map=shared_inst)

    # د) انتساب درست (چهره ۱ = 1، چهره ۲ = 2) -> چشم چهره ۱ دقیقاً <= 0.40 EV (نه 1.1 EV و نه آلوده از چهره ۲)
    valid_inst = np.zeros((H, W), dtype=np.int32)
    valid_inst[16:80, 12:64] = 1
    valid_inst[16:80, 80:132] = 2
    out_ok, _ = apply_local_key_and_fill_diagnostic(buf, masks, ctx, ev_key=0.50, ev_fill=0.60, subject_instance_map=valid_inst)
    ev_actual = np.log2(out_ok.data[..., 0] / buf.data[..., 0])
    assert float(np.max(ev_actual[36:48, 24:48])) <= 0.40 + 1e-4

    # هـ) آزمون عددی دقیق فرمول M(f) روی f = [0.0, 1e-4, 0.25, 0.50, 1.0] (بدون پرش و بدون ادعای غلط 80% در f=0.25)
    f_pts = np.array([0.0, 1e-4, 0.25, 0.50, 1.0], dtype=np.float32)
    ev_u = np.full(f_pts.shape, 0.50, dtype=np.float32)
    res_u = compute_exact_feature_cap_ev(ev_u, ev_u, f_pts, full_membership_cap_q=0.80)
    assert np.isclose(res_u[0], 0.50, atol=1e-6)
    assert abs(float(res_u[1]) - 0.50) < 1e-6                   # بدون پرش در f = 1e-4
    assert np.isclose(res_u[2], 0.96875 * 0.50, atol=1e-5)      # در f=0.25 دقیقاً 96.875% (نه 80%!)
    assert np.isclose(res_u[3], 0.90000 * 0.50, atol=1e-5)      # در f=0.50 دقیقاً 90%
    assert np.isclose(res_u[4], 0.80000 * 0.50, atol=1e-5)      # در f=1.00 دقیقاً 80% (0.40 EV)

    # و) تست عدم تغییر علامت در نور منفی (ev_ref=-0.40، ev_cand=+0.20 -> در f=1.0 دقیقاً 0.0)
    res_sign = compute_exact_feature_cap_ev(np.array([0.20], np.float32), np.array([-0.40], np.float32), np.array([1.0], np.float32), 0.80)
    assert float(res_sign[0]) == 0.0


# ==============================================================================
# ۶. تست ماشین حالت رنگ: Safe SDR، بررسی تک‌تک گام‌های تاریخچه، DisplaySpec و OCIO ساختگی (بند ۶)
# ==============================================================================
def test_04_safe_sdr_path_history_step_audit_displayspec_and_synthetic_odt_blocked():
    """[IMPLEMENTED_UNTESTED] تست مسیر Safe SDR (odt=False)، رد گذار غیرمجاز در تاریخچه، تغییر DisplaySpec و ODT ساختگی."""
    env = _IsolatedServicesHarness(calibrated=True)
    ts = TimestampContract(0, 1, 24)
    spec_a = DisplaySpecV01(gamma=2.4, peak_nits=100.0)
    spec_b = DisplaySpecV01(gamma=2.2, peak_nits=200.0)
    px = np.full((16, 16, 3), 0.40, np.float32)

    # الف) مسیر Safe SDR (odt_applied=False): DISPLAY_ENCODED -> DISPLAY_LINEAR -> IN_PLACE -> DISPLAY_ENCODED
    buf_sdr_enc = env.make_buffer(px, BufferColorSpace.REC709_D65, BufferDomain.DISPLAY_ENCODED, "sdr1", 0, ts, odt=False, spec=spec_a)
    buf_sdr_lin = buf_sdr_enc.derive(
        np.power(px, 2.4).astype(np.float32), ColorTransformKind.DISPLAY_EOTF_LINEARIZE, "BT1886_EOTF",
        execution_mode=ColorTransformExecutionMode.EXACT_BT1886_MATH,
        new_domain=BufferDomain.DISPLAY_LINEAR, new_color_space=BufferColorSpace.REC709_D65, new_odt_applied=False,
    )
    assert buf_sdr_lin.odt_applied is False and buf_sdr_lin.eligibility == BufferEligibility.PRODUCTION_ELIGIBLE
    _validate_color_buffer_internal(buf_sdr_lin, BufferColorSpace.REC709_D65, BufferDomain.DISPLAY_LINEAR, env.anchor, True, True, True)

    # ب) تغییر DisplaySpec در IN_PLACE_GRADE باید رد شود
    with pytest.raises(ColorSpaceContractError):
        buf_sdr_lin.derive(
            buf_sdr_lin.data.copy(), ColorTransformKind.IN_PLACE_GRADE, "SNEAKY_SPEC_CHANGE",
            new_display_spec=spec_b, keep_display_spec=False,
        )

    # ج) ODT با حالت SYNTHETIC_FIXTURE_ONLY باید در اعتبارسنجی تولید مسدود شود
    buf_scene = env.make_buffer(px, BufferColorSpace.ACESCG, BufferDomain.SCENE_LINEAR, "log1", 0, ts, odt=False)
    buf_synth_odt = buf_scene.derive(
        np.clip(px, 0.0, 1.0), ColorTransformKind.OCIO_ODT_RENDER, "SYNTH_CLIP_ODT",
        execution_mode=ColorTransformExecutionMode.SYNTHETIC_FIXTURE_ONLY,
        new_color_space=BufferColorSpace.REC709_D65, new_domain=BufferDomain.DISPLAY_LINEAR,
        new_odt_applied=True, new_display_spec=spec_a, keep_display_spec=False,
    )
    assert buf_synth_odt.eligibility == BufferEligibility.DIAGNOSTIC_ONLY_NOT_FOR_PRODUCTION
    with pytest.raises(MaskIntegrityError):
        _validate_color_buffer_internal(buf_synth_odt, BufferColorSpace.REC709_D65, BufferDomain.DISPLAY_LINEAR, env.anchor, True, True, True)

    # د) تزریق گذار غیرمجاز (مثلاً Double Linearization) در تاریخچه دستکاری‌شده باید در validate کشف و رد شود
    h0 = buf_sdr_enc.ingest_frame_sha256
    h1 = buf_sdr_lin.current_data_sha256
    illegal_step2 = TransformStepRecord(
        1, ColorTransformKind.DISPLAY_EOTF_LINEARIZE, ColorTransformExecutionMode.EXACT_BT1886_MATH, "DOUBLE_LIN",
        h1, h1, BufferDomain.DISPLAY_LINEAR, BufferDomain.DISPLAY_LINEAR,
        BufferColorSpace.REC709_D65, BufferColorSpace.REC709_D65, False, False, spec_a, spec_a,
    )
    tampered_hist_buf = ColorBuffer(
        data=buf_sdr_lin.data, color_space=BufferColorSpace.REC709_D65, domain=BufferDomain.DISPLAY_LINEAR,
        source_id="sdr1", frame_id=0, timestamp=ts, ingest_frame_sha256=h0, current_data_sha256=h1,
        odt_applied=False, hard_clip_evidence=buf_sdr_enc.hard_clip_evidence,
        ingest_attestation=buf_sdr_enc.ingest_attestation, display_spec=spec_a,
        transform_history=buf_sdr_lin.transform_history + (illegal_step2,),
    )
    with pytest.raises(ColorSpaceContractError):
        _validate_color_buffer_internal(tampered_hist_buf, BufferColorSpace.REC709_D65, BufferDomain.DISPLAY_LINEAR, env.anchor, True, True, True)


# ==============================================================================
# ۷. تست انتقال زمانی: اعتبارسنجی شواهد prev_mask + از دست رفتن جزئی چشم/لوگو/محصول (بند ۷ و ۸)
# ==============================================================================
def test_05_propagation_validates_prev_evidence_and_fails_closed_on_partial_protected_loss():
    """[IMPLEMENTED_UNTESTED] رد prev_mask جعلی + تنزل قطعی به UNKNOWN هنگام پوشیدگی/OOB بخشی از لوگو/چشم/محصول."""
    env = _IsolatedServicesHarness(calibrated=True)
    H, W = 48, 48
    ts0 = TimestampContract(0, 1, 24)
    ts1 = TimestampContract(1, 1, 24)
    buf0 = env.make_buffer(np.full((H, W, 3), 0.18, np.float32), BufferColorSpace.ACESCG, BufferDomain.SCENE_LINEAR, "p1", 0, ts0, False)

    # الف) قفل TrustAnchor (بند ۱/۳ تکمیل‌شده از تست قبلی قطع‌شده)
    evil_pub = Ed25519PrivateKey.generate().public_key()
    with pytest.raises(TypeError):
        env.anchor.public_keys_by_id["evil_key"] = evil_pub  # type: ignore
    with pytest.raises(FrozenInstanceError):
        env.anchor.authenticated_reviewers = frozenset({"bot"})  # type: ignore

    # ب) prev_mask بدون گواهی اجرای مدل باید در ورودی propagate رد شود
    logo_a = np.zeros((H, W), np.float32); logo_a[16:32, 16:32] = 1.0
    unattested_logo = SemanticMask(
        "p1", 0, ts0, "logo", logo_a, np.full((H, W), 0.95, np.float32), 0.95,
        MaskProvenance.MODEL_ESTIMATED_ONNX, MaskPresenceStatus.VERIFIED_PRESENT,
        detector_id="mp", detector_version="0.10.14", detector_attestation=None,
    )
    zero_flow = np.zeros((H, W, 2), np.float32)
    no_occ = np.zeros((H, W), dtype=np.bool_)
    with pytest.raises(MaskIntegrityError):
        propagate_mask_temporally_aligned(
            unattested_logo, buf0, env.anchor, zero_flow, no_occ, "p1", 1, ts1, CutDecision.CONTINUOUS, thresholds=env.thresholds
        )

    # ج) از دست رفتن بخشی از لوگو/چشم/محصول در پوشیدگی (در حالی که نیمی از آن هنوز PRESENT است!)
    # نباید وضعیت VERIFIED_PRESENT بدهد و ناحیه پوشیده با conf=0 را «آزاد برای ویرایش» تلقی کند -> UNKNOWN اجباری!
    for cls_name in ("eyes", "logo", "product"):
        m_valid = env.make_attested_present(buf0, cls_name, logo_a, conf=0.96)
        half_occ = np.zeros((H, W), dtype=np.bool_)
        half_occ[16:32, 16:24] = True  # دقیقاً نیمی از شیء حفاظتی پشت دست قرار گرفته؛ نیم دیگر دیده می‌شود
        res_occ = propagate_mask_temporally_aligned(
            m_valid, buf0, env.anchor, zero_flow, half_occ, "p1", 1, ts1, CutDecision.CONTINUOUS, thresholds=env.thresholds
        )
        assert res_occ.partial_protected_loss is True
        assert res_occ.mask.presence_status == MaskPresenceStatus.UNKNOWN
        assert float(np.max(res_occ.mask.confidence_map[half_occ])) == 0.0

    # د) خروج جزئی محصول به خارج از کادر (OOB) در حالی که بخش دیگر هنوز درون کادر است -> UNKNOWN اجباری
    edge_prod = np.zeros((H, W), np.float32); edge_prod[16:32, 0:16] = 1.0
    m_prod = env.make_attested_present(buf0, "product", edge_prod, conf=0.96)
    flow_shift_left = np.zeros((H, W, 2), np.float32); flow_shift_left[..., 0] = 6.0  # 6 پیکسل از چپ خارج از قاب می‌رود
    res_oob = propagate_mask_temporally_aligned(
        m_prod, buf0, env.anchor, flow_shift_left, no_occ, "p1", 1, ts1, CutDecision.CONTINUOUS, thresholds=env.thresholds
    )
    assert res_oob.partial_protected_loss is True
    assert res_oob.mask.presence_status == MaskPresenceStatus.UNKNOWN
