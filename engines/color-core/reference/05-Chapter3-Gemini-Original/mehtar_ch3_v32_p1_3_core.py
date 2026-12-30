"""
MEHTAR Color Core — Chapter 3 v3.2-part1.3 (Audited Core)
Execution Status: IMPLEMENTED_UNTESTED
External Repo Binding (ColorBuffer v0.1.0, PyOpenColorIO, Chapter 2 OKLab): NOT_ASSESSED
Deployment Security Posture: SECURITY_DEPLOYMENT_NOT_ASSESSED
"""
from __future__ import annotations

import hashlib
import hmac
import importlib
import json
import math
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from types import MappingProxyType
from typing import Dict, FrozenSet, Literal, Mapping, Optional, Protocol, Tuple, Type, TypeVar, runtime_checkable

import cv2
import numpy as np
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey


# ==============================================================================
# ۰. خطاهای قراردادی و Enumهای زمان‌اجرا
# ==============================================================================
class ContractValidationError(ValueError):
    """نقض قرارداد ورودی، Enum، ابعاد، بازه، پارامتر، سیاست یا ساختار."""


class ColorSpaceContractError(RuntimeError):
    """نقض ماشین حالت مدیریت رنگ (Double ODT/Linearization، تغییر DisplaySpec، تبدیل ساختگی در تولید)."""


class UnsafeMaskOperationError(RuntimeError):
    """مسدودسازی Fail-Closed هنگام UNKNOWN، مدل کالیبره‌نشده، پوشش ناقص سوژه یا نبود مرجع پوست."""


class MaskIntegrityError(PermissionError):
    """نقض اصالت رمزنگارانه، جعل شاهد مدل/ممیز/بازبین، تعویض منبع یا بافر غیرتولیدی."""


class TemporalContractError(RuntimeError):
    """نقض یکنوایی زمانی، فریم تکراری یا قرارداد انتقال زمانی."""


class AdapterBindingError(RuntimeError):
    """نبود اتصال معتبر به هسته فصل ۲ یا لنگر اعتماد استقرار."""


_E = TypeVar("_E", bound=Enum)


def _req_enum(val: object, cls: Type[_E], name: str) -> _E:
    if not isinstance(val, cls):
        raise ContractValidationError(f"مقدار نامعتبر برای '{name}': {val!r} (باید عضو {cls.__name__} باشد).")
    return val


class BufferDomain(str, Enum):
    CAMERA_LOG = "camera_log"
    SCENE_LINEAR = "scene_linear"
    DISPLAY_LINEAR = "display_linear"
    DISPLAY_ENCODED = "display_encoded"


class BufferColorSpace(str, Enum):
    CAMERA_NATIVE = "CameraNative"
    ACESCG = "ACEScg"
    REC709_D65 = "Rec709_D65"
    OKLAB = "OKLab"


class ColorTransformKind(str, Enum):
    IN_PLACE_GRADE = "IN_PLACE_GRADE"
    OCIO_IDT = "OCIO_IDT"
    OCIO_ODT_RENDER = "OCIO_ODT_RENDER"
    DISPLAY_EOTF_LINEARIZE = "DISPLAY_EOTF_LINEARIZE"
    DISPLAY_OETF_ENCODE = "DISPLAY_OETF_ENCODE"


class ColorTransformExecutionMode(str, Enum):
    IN_PLACE_CORE = "IN_PLACE_CORE"
    REAL_OCIO_PROCESSOR = "REAL_OCIO_PROCESSOR"
    EXACT_BT1886_MATH = "EXACT_BT1886_MATH"
    SYNTHETIC_FIXTURE_ONLY = "SYNTHETIC_FIXTURE_ONLY"


class BufferEligibility(str, Enum):
    PRODUCTION_ELIGIBLE = "PRODUCTION_ELIGIBLE"
    DIAGNOSTIC_ONLY_NOT_FOR_PRODUCTION = "DIAGNOSTIC_ONLY_NOT_FOR_PRODUCTION"


class HardClipStatus(str, Enum):
    VERIFIED_MASK = "VERIFIED_MASK"
    VERIFIED_NONE = "VERIFIED_NONE"
    UNKNOWN = "UNKNOWN"


class MaskProvenance(str, Enum):
    MODEL_ESTIMATED_ONNX = "MODEL_ESTIMATED_ONNX"
    CLASSICAL_HEURISTIC = "CLASSICAL_HEURISTIC"
    TEMPORAL_PROPAGATED = "TEMPORAL_PROPAGATED"
    HUMAN_VERIFIED = "HUMAN_VERIFIED"


class MaskPresenceStatus(str, Enum):
    VERIFIED_PRESENT = "VERIFIED_PRESENT"
    VERIFIED_ABSENT = "VERIFIED_ABSENT"
    UNKNOWN = "UNKNOWN"


class OperationType(str, Enum):
    LIGHTING_LOCAL = "LIGHTING_LOCAL"
    SKIN_RETOUCH = "SKIN_RETOUCH"


class EyesLipsMode(str, Enum):
    BINARY_LOCK = "BINARY_LOCK"
    PROPORTIONAL_CAP = "PROPORTIONAL_CAP"


class CalibrationStatus(str, Enum):
    UNCALIBRATED_PLACEHOLDER = "UNCALIBRATED_PLACEHOLDER"
    CALIBRATED_ON_REAL_DATA = "CALIBRATED_ON_REAL_DATA"


class CutDecision(str, Enum):
    CONTINUOUS = "CONTINUOUS"
    POSSIBLE_FAST_MOTION = "POSSIBLE_FAST_MOTION"
    HARD_CUT_CONFIRMED = "HARD_CUT_CONFIRMED"


class TrustKeyRole(str, Enum):
    INGEST_ATTESTOR = "INGEST_ATTESTOR"
    INGEST_AUDITOR_ATTESTOR = "INGEST_AUDITOR_ATTESTOR"
    MODEL_RUNNER_ATTESTOR = "MODEL_RUNNER_ATTESTOR"
    HUMAN_REVIEWER_AUTHORITY = "HUMAN_REVIEWER_AUTHORITY"


class TemporalTransitionKind(str, Enum):
    INITIAL_FRAME = "INITIAL_FRAME"
    CONTINUOUS = "CONTINUOUS"
    SOURCE_CHANGED_RESET = "SOURCE_CHANGED_RESET"
    TIME_BASE_CHANGED_RESET = "TIME_BASE_CHANGED_RESET"
    TEMPORAL_DISCONTINUITY_RESET = "TEMPORAL_DISCONTINUITY_RESET"


# ==============================================================================
# ۱. زمان کسری دقیق و سیاست گذار زمانی
# ==============================================================================
@dataclass(frozen=True)
class TimestampContract:
    pts: int
    time_base_num: int
    time_base_den: int

    def __post_init__(self):
        if not isinstance(self.pts, int) or isinstance(self.pts, bool):
            raise ContractValidationError(f"pts باید صحیح باشد: {self.pts!r}")
        if not isinstance(self.time_base_num, int) or isinstance(self.time_base_num, bool) or self.time_base_num <= 0:
            raise ContractValidationError(f"time_base_num نامعتبر است: {self.time_base_num!r}")
        if not isinstance(self.time_base_den, int) or isinstance(self.time_base_den, bool) or self.time_base_den <= 0:
            raise ContractValidationError(f"time_base_den نامعتبر است: {self.time_base_den!r}")

    @property
    def exact_seconds(self) -> Fraction:
        return Fraction(self.pts * self.time_base_num, self.time_base_den)


@dataclass(frozen=True)
class TemporalTransitionDecision:
    kind: TemporalTransitionKind
    exact_dt_sec: Optional[Fraction]
    must_reset_state: bool
    reason: str


def classify_temporal_transition(prev_source_id: Optional[str],
                                 prev_frame_id: Optional[int],
                                 prev_ts: Optional[TimestampContract],
                                 cur_source_id: str,
                                 cur_frame_id: int,
                                 cur_ts: TimestampContract,
                                 max_continuous_gap_sec: Fraction = Fraction(1, 2)) -> TemporalTransitionDecision:
    if not isinstance(cur_source_id, str) or not cur_source_id.strip():
        raise ContractValidationError("cur_source_id خالی است.")
    if not isinstance(cur_frame_id, int) or isinstance(cur_frame_id, bool) or cur_frame_id < 0:
        raise ContractValidationError("cur_frame_id نامعتبر است.")
    if not isinstance(cur_ts, TimestampContract):
        raise ContractValidationError("cur_ts نامعتبر است.")
    if not isinstance(max_continuous_gap_sec, Fraction) or max_continuous_gap_sec <= 0:
        raise ContractValidationError("max_continuous_gap_sec باید Fraction مثبت باشد.")

    if prev_source_id is None or prev_frame_id is None or prev_ts is None:
        return TemporalTransitionDecision(TemporalTransitionKind.INITIAL_FRAME, None, True, "اولین فریم")
    if prev_source_id != cur_source_id:
        return TemporalTransitionDecision(TemporalTransitionKind.SOURCE_CHANGED_RESET, None, True, "تغییر منبع")
    if cur_frame_id <= prev_frame_id:
        raise TemporalContractError(f"فریم تکراری یا عقب‌گرد: {prev_frame_id} -> {cur_frame_id}")

    dt = cur_ts.exact_seconds - prev_ts.exact_seconds
    if dt <= 0:
        raise TemporalContractError(f"PTS غیریکنوا: {prev_ts.exact_seconds}s -> {cur_ts.exact_seconds}s")
    if (prev_ts.time_base_num, prev_ts.time_base_den) != (cur_ts.time_base_num, cur_ts.time_base_den):
        return TemporalTransitionDecision(TemporalTransitionKind.TIME_BASE_CHANGED_RESET, dt, True, "تغییر time_base")
    if dt > max_continuous_gap_sec:
        return TemporalTransitionDecision(TemporalTransitionKind.TEMPORAL_DISCONTINUITY_RESET, dt, True, "وقفه زمانی")
    return TemporalTransitionDecision(TemporalTransitionKind.CONTINUOUS, dt, False, "استمرار معتبر")


# ==============================================================================
# ۲. لنگر اعتماد و انبار قفل‌شده تولید (بدون امکان تزریق توسط فراخواننده تولید)
# ==============================================================================
@dataclass(frozen=True)
class RegisteredModelSpec:
    component_id: str
    version: str
    calibration_status: CalibrationStatus

    def __post_init__(self):
        if not isinstance(self.component_id, str) or not self.component_id.strip():
            raise ContractValidationError("component_id خالی است.")
        if not isinstance(self.version, str) or not self.version.strip():
            raise ContractValidationError("version خالی است.")
        _req_enum(self.calibration_status, CalibrationStatus, "calibration_status")


@dataclass(frozen=True)
class TrustAnchor:
    config_origin: str
    public_keys_by_id: Mapping[str, Ed25519PublicKey]
    key_roles_by_id: Mapping[str, TrustKeyRole]
    authenticated_reviewers: FrozenSet[str]
    registered_detectors: Mapping[str, RegisteredModelSpec]
    registered_ingest_auditors: Mapping[str, RegisteredModelSpec]
    deployment_security_status: Literal["SECURITY_DEPLOYMENT_NOT_ASSESSED"] = "SECURITY_DEPLOYMENT_NOT_ASSESSED"

    def __post_init__(self):
        if not isinstance(self.config_origin, str) or not self.config_origin.strip():
            raise AdapterBindingError("config_origin نامعتبر است.")
        keys: Dict[str, Ed25519PublicKey] = {}
        roles: Dict[str, TrustKeyRole] = {}
        for kid, pub in self.public_keys_by_id.items():
            if not isinstance(pub, Ed25519PublicKey) or kid not in self.key_roles_by_id:
                raise AdapterBindingError(f"تعریف کلید عمومی '{kid}' ناقص/نامعتبر است.")
            keys[str(kid)] = pub
            roles[str(kid)] = _req_enum(self.key_roles_by_id[kid], TrustKeyRole, "key_role")

        dets = {f"{s.component_id}@{s.version}": s for s in self.registered_detectors.values()}
        auds = {f"{s.component_id}@{s.version}": s for s in self.registered_ingest_auditors.values()}
        revs = frozenset(r.strip() for r in self.authenticated_reviewers if isinstance(r, str) and r.strip())
        if not keys or not revs:
            raise AdapterBindingError("TrustAnchor باید کلید عمومی و بازبین معتبر داشته باشد.")

        object.__setattr__(self, "public_keys_by_id", MappingProxyType(keys))
        object.__setattr__(self, "key_roles_by_id", MappingProxyType(roles))
        object.__setattr__(self, "authenticated_reviewers", revs)
        object.__setattr__(self, "registered_detectors", MappingProxyType(dets))
        object.__setattr__(self, "registered_ingest_auditors", MappingProxyType(auds))

    @classmethod
    def load_from_readonly_json(cls, config_path: str) -> "TrustAnchor":
        with open(config_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        keys: Dict[str, Ed25519PublicKey] = {}
        roles: Dict[str, TrustKeyRole] = {}
        for kid, entry in raw.get("public_keys", {}).items():
            pub = serialization.load_pem_public_key(entry["pem"].encode("utf-8"))
            if not isinstance(pub, Ed25519PublicKey):
                raise AdapterBindingError(f"کلید '{kid}' از نوع Ed25519 نیست.")
            keys[str(kid)] = pub
            roles[str(kid)] = TrustKeyRole(entry["role"])
        dets = {
            f"{d['id']}@{d['version']}": RegisteredModelSpec(d["id"], d["version"], CalibrationStatus(d["calibration_status"]))
            for d in raw.get("registered_detectors", [])
        }
        auds = {
            f"{a['id']}@{a['version']}": RegisteredModelSpec(a["id"], a["version"], CalibrationStatus(a["calibration_status"]))
            for a in raw.get("registered_ingest_auditors", [])
        }
        return cls(
            config_origin=config_path, public_keys_by_id=keys, key_roles_by_id=roles,
            authenticated_reviewers=frozenset(raw.get("authenticated_reviewers", [])),
            registered_detectors=dets, registered_ingest_auditors=auds,
        )

    def verify_ed25519(self, key_id: str, expected_role: TrustKeyRole, payload: bytes, signature_hex: str) -> None:
        pub = self.public_keys_by_id.get(key_id)
        role = self.key_roles_by_id.get(key_id)
        if pub is None or role != expected_role:
            raise MaskIntegrityError(f"کلید '{key_id}' برای نقش {expected_role.value} در TrustAnchor معتبر نیست.")
        try:
            pub.verify(bytes.fromhex(signature_hex), payload)
        except (ValueError, InvalidSignature) as exc:
            raise MaskIntegrityError("امضای Ed25519 نامعتبر یا جعلی است.") from exc

    def lookup_detector(self, detector_id: str, detector_version: str) -> RegisteredModelSpec:
        spec = self.registered_detectors.get(f"{detector_id}@{detector_version}")
        if spec is None:
            raise UnsafeMaskOperationError(f"مدل '{detector_id}@{detector_version}' در TrustAnchor ثبت نشده است.")
        return spec

    def lookup_auditor(self, auditor_id: str, auditor_version: str) -> RegisteredModelSpec:
        spec = self.registered_ingest_auditors.get(f"{auditor_id}@{auditor_version}")
        if spec is None:
            raise UnsafeMaskOperationError(f"ممیز '{auditor_id}@{auditor_version}' در TrustAnchor ثبت نشده است.")
        return spec


class _ProductionTrustStore:
    """
    انبار قفل‌شده لنگر اعتماد در محیط استقرار تولید (بدون متد ریست و بدون تزریق شیء دلخواه).
    تذکر امنیتی: ایزولاسیون واقعی در برابر کد دلخواه در سطح OS/پردازه است (SECURITY_DEPLOYMENT_NOT_ASSESSED).
    """
    DEFAULT_OS_TRUST_PATH: str = "/etc/mehtar/trust_anchor.json"
    _anchor: Optional[TrustAnchor] = None
    _sealed: bool = False

    @classmethod
    def initialize_from_deployment_file_once(cls, config_path: str) -> None:
        if cls._sealed:
            raise MaskIntegrityError("لنگر اعتماد تولید قفل (Sealed) شده و قابل تعویض نیست.")
        cls._anchor = TrustAnchor.load_from_readonly_json(config_path)
        cls._sealed = True

    @classmethod
    def get_production_anchor(cls) -> TrustAnchor:
        if cls._anchor is None:
            try:
                cls.initialize_from_deployment_file_once(cls.DEFAULT_OS_TRUST_PATH)
            except OSError as exc:
                raise AdapterBindingError(
                    "SECURITY_DEPLOYMENT_NOT_ASSESSED: فایل لنگر اعتماد استقرار در دسترس نیست."
                ) from exc
        assert cls._anchor is not None
        return cls._anchor


# ==============================================================================
# ۳. اثرانگشت منبع، گواهی‌های امضاشده Ingest / Auditor / Detector و ماشین حالت رنگ
# ==============================================================================
@dataclass(frozen=True)
class DisplaySpecV01:
    primaries: str = "ITU-R BT.709"
    white_point: str = "D65"
    gamma: float = 2.4
    peak_nits: float = 100.0
    black_nits: float = 0.0
    white_xyz_d65: Tuple[float, float, float] = (0.95045593, 1.00000000, 1.08905775)

    def to_canonical_dict(self) -> Dict[str, object]:
        return {
            "primaries": self.primaries, "white_point": self.white_point,
            "gamma": self.gamma, "peak_nits": self.peak_nits,
            "black_nits": self.black_nits, "white_xyz_d65": list(self.white_xyz_d65),
        }


def compute_array_sha256(arr: np.ndarray, expected_dtype: str = "<f4") -> str:
    c = np.ascontiguousarray(arr, dtype=expected_dtype)
    h = hashlib.sha256()
    h.update(f"shape={c.shape};dtype={expected_dtype};".encode("utf-8"))
    h.update(c.tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class IngestAttestationRecord:
    attestation_id: str
    key_id: str
    issued_at_utc: str
    source_id: str
    frame_id: int
    timestamp: TimestampContract
    ingest_frame_sha256: str
    initial_color_space: BufferColorSpace
    initial_domain: BufferDomain
    initial_odt_applied: bool
    initial_display_spec: Optional[DisplaySpecV01]
    signature_hex: str

    def __post_init__(self):
        _req_enum(self.initial_color_space, BufferColorSpace, "initial_color_space")
        _req_enum(self.initial_domain, BufferDomain, "initial_domain")
        if not isinstance(self.initial_odt_applied, bool):
            raise ContractValidationError("initial_odt_applied باید bool باشد.")

    def canonical_payload_bytes(self) -> bytes:
        payload = {
            "attestation_id": self.attestation_id, "key_id": self.key_id,
            "issued_at_utc": self.issued_at_utc, "source_id": self.source_id,
            "frame_id": self.frame_id, "pts": self.timestamp.pts,
            "time_base_num": self.timestamp.time_base_num, "time_base_den": self.timestamp.time_base_den,
            "ingest_frame_sha256": self.ingest_frame_sha256,
            "initial_color_space": self.initial_color_space.value,
            "initial_domain": self.initial_domain.value,
            "initial_odt_applied": self.initial_odt_applied,
            "initial_display_spec": None if self.initial_display_spec is None else self.initial_display_spec.to_canonical_dict(),
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


@dataclass(frozen=True)
class HardClipAttestation:
    """گواهی امضاشده اجرای واقعی ممیز Hard-Clip (نقش INGEST_AUDITOR_ATTESTOR)."""
    attestation_id: str
    key_id: str
    auditor_id: str
    auditor_version: str
    source_id: str
    frame_id: int
    timestamp: TimestampContract
    ingest_frame_sha256: str
    status: HardClipStatus
    mask_sha256: Optional[str]
    signature_hex: str

    def __post_init__(self):
        _req_enum(self.status, HardClipStatus, "HardClipAttestation.status")

    def canonical_payload_bytes(self) -> bytes:
        payload = {
            "attestation_id": self.attestation_id, "key_id": self.key_id,
            "auditor_id": self.auditor_id, "auditor_version": self.auditor_version,
            "source_id": self.source_id, "frame_id": self.frame_id,
            "pts": self.timestamp.pts, "time_base_num": self.timestamp.time_base_num,
            "time_base_den": self.timestamp.time_base_den,
            "ingest_frame_sha256": self.ingest_frame_sha256,
            "status": self.status.value, "mask_sha256": self.mask_sha256,
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


@dataclass(frozen=True)
class HardClipEvidence:
    status: HardClipStatus
    source_id: str
    frame_id: int
    timestamp: TimestampContract
    ingest_frame_sha256: str
    auditor_id: str
    auditor_version: str
    attestation: Optional[HardClipAttestation] = None
    mask: Optional[np.ndarray] = None

    def __post_init__(self):
        _req_enum(self.status, HardClipStatus, "HardClipEvidence.status")
        if self.status == HardClipStatus.VERIFIED_MASK:
            if self.mask is None or self.mask.ndim != 2 or self.mask.dtype != np.bool_:
                raise ContractValidationError("VERIFIED_MASK نیازمند ماسک بولی دوبعدی است.")
            ro = np.ascontiguousarray(self.mask, dtype=np.bool_).copy()
            ro.setflags(write=False)
            object.__setattr__(self, "mask", ro)
        elif self.status == HardClipStatus.VERIFIED_NONE:
            if self.mask is not None and (self.mask.ndim != 2 or self.mask.dtype != np.bool_ or bool(np.any(self.mask))):
                raise ContractValidationError("VERIFIED_NONE نمی‌تواند پیکسل True داشته باشد.")
            object.__setattr__(self, "mask", None)
        else:
            object.__setattr__(self, "mask", None)


@dataclass(frozen=True)
class DetectorExecutionAttestation:
    """گواهی امضاشده اجرای واقعی مدل سگمنتیشن/غیاب (نقش MODEL_RUNNER_ATTESTOR)."""
    attestation_id: str
    key_id: str
    detector_id: str
    detector_version: str
    source_id: str
    frame_id: int
    timestamp: TimestampContract
    ingest_frame_sha256: str
    class_name: str
    presence_status: MaskPresenceStatus
    alpha_sha256: str
    confidence_map_sha256: str
    evaluated_full_frame: bool
    absence_confidence: Optional[float]
    max_class_score: Optional[float]
    signature_hex: str

    def __post_init__(self):
        st = _req_enum(self.presence_status, MaskPresenceStatus, "DetectorExecutionAttestation.presence_status")
        if st == MaskPresenceStatus.UNKNOWN:
            raise ContractValidationError("گواهی اجرا برای وضعیت UNKNOWN صادر نمی‌شود.")
        if not isinstance(self.evaluated_full_frame, bool):
            raise ContractValidationError("evaluated_full_frame باید bool باشد.")

    def canonical_payload_bytes(self) -> bytes:
        payload = {
            "attestation_id": self.attestation_id, "key_id": self.key_id,
            "detector_id": self.detector_id, "detector_version": self.detector_version,
            "source_id": self.source_id, "frame_id": self.frame_id,
            "pts": self.timestamp.pts, "time_base_num": self.timestamp.time_base_num,
            "time_base_den": self.timestamp.time_base_den,
            "ingest_frame_sha256": self.ingest_frame_sha256, "class_name": self.class_name,
            "presence_status": self.presence_status.value, "alpha_sha256": self.alpha_sha256,
            "confidence_map_sha256": self.confidence_map_sha256,
            "evaluated_full_frame": self.evaluated_full_frame,
            "absence_confidence": self.absence_confidence, "max_class_score": self.max_class_score,
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


@dataclass(frozen=True)
class TransformStepRecord:
    step_index: int
    transform_kind: ColorTransformKind
    execution_mode: ColorTransformExecutionMode
    operator_name: str
    prev_data_sha256: str
    next_data_sha256: str
    prev_domain: BufferDomain
    next_domain: BufferDomain
    prev_color_space: BufferColorSpace
    next_color_space: BufferColorSpace
    prev_odt_applied: bool
    next_odt_applied: bool
    prev_display_spec: Optional[DisplaySpecV01]
    next_display_spec: Optional[DisplaySpecV01]


# ماشین حالت رسمی مدیریت رنگ (شامل مسیر Safe SDR با odt_applied=False و مسیر ACES با odt_applied=True)
_ALLOWED_TRANSITIONS: Mapping[
    Tuple[ColorTransformKind, BufferDomain, BufferColorSpace, bool],
    FrozenSet[Tuple[BufferDomain, BufferColorSpace, bool]],
] = MappingProxyType({
    (ColorTransformKind.OCIO_IDT, BufferDomain.CAMERA_LOG, BufferColorSpace.CAMERA_NATIVE, False): frozenset({
        (BufferDomain.SCENE_LINEAR, BufferColorSpace.ACESCG, False),
    }),
    (ColorTransformKind.OCIO_ODT_RENDER, BufferDomain.SCENE_LINEAR, BufferColorSpace.ACESCG, False): frozenset({
        (BufferDomain.DISPLAY_LINEAR, BufferColorSpace.REC709_D65, True),
        (BufferDomain.DISPLAY_ENCODED, BufferColorSpace.REC709_D65, True),
    }),
    # مسیر پس از ODT (odt_applied=True)
    (ColorTransformKind.DISPLAY_EOTF_LINEARIZE, BufferDomain.DISPLAY_ENCODED, BufferColorSpace.REC709_D65, True): frozenset({
        (BufferDomain.DISPLAY_LINEAR, BufferColorSpace.REC709_D65, True),
    }),
    (ColorTransformKind.DISPLAY_OETF_ENCODE, BufferDomain.DISPLAY_LINEAR, BufferColorSpace.REC709_D65, True): frozenset({
        (BufferDomain.DISPLAY_ENCODED, BufferColorSpace.REC709_D65, True),
    }),
    # مسیر Safe SDR (odt_applied=False؛ بدون Inverse ODT اجباری و بدون تغییر odt_applied)
    (ColorTransformKind.DISPLAY_EOTF_LINEARIZE, BufferDomain.DISPLAY_ENCODED, BufferColorSpace.REC709_D65, False): frozenset({
        (BufferDomain.DISPLAY_LINEAR, BufferColorSpace.REC709_D65, False),
    }),
    (ColorTransformKind.DISPLAY_OETF_ENCODE, BufferDomain.DISPLAY_LINEAR, BufferColorSpace.REC709_D65, False): frozenset({
        (BufferDomain.DISPLAY_ENCODED, BufferColorSpace.REC709_D65, False),
    }),
})


def _assert_legal_color_transition(transform_kind: ColorTransformKind,
                                   execution_mode: ColorTransformExecutionMode,
                                   prev_dom: BufferDomain, prev_cs: BufferColorSpace, prev_odt: bool,
                                   prev_spec: Optional[DisplaySpecV01],
                                   next_dom: BufferDomain, next_cs: BufferColorSpace, next_odt: bool,
                                   next_spec: Optional[DisplaySpecV01],
                                   require_real_color_transforms: bool) -> None:
    _req_enum(transform_kind, ColorTransformKind, "transform_kind")
    _req_enum(execution_mode, ColorTransformExecutionMode, "execution_mode")
    if require_real_color_transforms and execution_mode == ColorTransformExecutionMode.SYNTHETIC_FIXTURE_ONLY:
        raise ColorSpaceContractError("SYNTHETIC_FIXTURE_ONLY در مسیر تولید مجاز نیست؛ تبدیل واقعی لازم است.")

    if transform_kind == ColorTransformKind.IN_PLACE_GRADE:
        if (next_dom, next_cs, next_odt, next_spec) != (prev_dom, prev_cs, prev_odt, prev_spec):
            raise ColorSpaceContractError(
                "IN_PLACE_GRADE حق تغییر domain، color_space، odt_applied یا DisplaySpec را ندارد."
            )
        return

    allowed = _ALLOWED_TRANSITIONS.get((transform_kind, prev_dom, prev_cs, prev_odt), frozenset())
    if (next_dom, next_cs, next_odt) not in allowed:
        if transform_kind == ColorTransformKind.OCIO_ODT_RENDER and prev_odt:
            raise ColorSpaceContractError("DOUBLE_ODT_BLOCKED: ODT پیش‌تر اعمال شده است.")
        if transform_kind == ColorTransformKind.DISPLAY_EOTF_LINEARIZE and prev_dom in (
            BufferDomain.DISPLAY_LINEAR, BufferDomain.SCENE_LINEAR
        ):
            raise ColorSpaceContractError("DOUBLE_LINEARIZATION_BLOCKED: بافر از پیش خطی است.")
        raise ColorSpaceContractError(
            f"گذار غیرمجاز {transform_kind.value}: ({prev_dom.value},{prev_cs.value},odt={prev_odt}) -> "
            f"({next_dom.value},{next_cs.value},odt={next_odt})"
        )

    # کنترل صریح DisplaySpec در تمام گذارها
    if transform_kind == ColorTransformKind.OCIO_ODT_RENDER:
        if prev_spec is not None or next_spec is None:
            raise ColorSpaceContractError("OCIO_ODT_RENDER باید از DisplaySpec=None به DisplaySpec معتبر برود.")
        if require_real_color_transforms and execution_mode != ColorTransformExecutionMode.REAL_OCIO_PROCESSOR:
            raise ColorSpaceContractError("OCIO_ODT_RENDER در تولید نیازمند REAL_OCIO_PROCESSOR است.")
    elif transform_kind == ColorTransformKind.OCIO_IDT:
        if prev_spec is not None or next_spec is not None:
            raise ColorSpaceContractError("OCIO_IDT نباید DisplaySpec نمایشی داشته باشد.")
        if require_real_color_transforms and execution_mode != ColorTransformExecutionMode.REAL_OCIO_PROCESSOR:
            raise ColorSpaceContractError("OCIO_IDT در تولید نیازمند REAL_OCIO_PROCESSOR است.")
    elif transform_kind in (ColorTransformKind.DISPLAY_EOTF_LINEARIZE, ColorTransformKind.DISPLAY_OETF_ENCODE):
        if prev_spec is None or next_spec != prev_spec:
            raise ColorSpaceContractError("تغییر یا حذف DisplaySpec در EOTF/OETF مجاز نیست.")
        if require_real_color_transforms and execution_mode not in (
            ColorTransformExecutionMode.EXACT_BT1886_MATH, ColorTransformExecutionMode.REAL_OCIO_PROCESSOR
        ):
            raise ColorSpaceContractError("EOTF/OETF در تولید نیازمند پیاده‌سازی واقعی است.")


@dataclass(frozen=True)
class ColorBuffer:
    data: np.ndarray
    color_space: BufferColorSpace
    domain: BufferDomain
    source_id: str
    frame_id: int
    timestamp: TimestampContract
    ingest_frame_sha256: str
    current_data_sha256: str
    odt_applied: bool
    hard_clip_evidence: HardClipEvidence
    ingest_attestation: Optional[IngestAttestationRecord] = None
    display_spec: Optional[DisplaySpecV01] = None
    transform_history: Tuple[TransformStepRecord, ...] = ()
    eligibility: BufferEligibility = BufferEligibility.PRODUCTION_ELIGIBLE
    contract_version: str = "0.1.0"

    def __post_init__(self):
        _req_enum(self.color_space, BufferColorSpace, "color_space")
        _req_enum(self.domain, BufferDomain, "domain")
        _req_enum(self.eligibility, BufferEligibility, "eligibility")
        if not isinstance(self.odt_applied, bool):
            raise ContractValidationError("odt_applied باید bool باشد.")
        if self.data.ndim != 3 or self.data.shape[2] != 3 or self.data.dtype != np.float32:
            raise ContractValidationError("آرایه ColorBuffer باید float32 با شکل (H, W, 3) باشد.")
        if self.data.shape[0] == 0 or self.data.shape[1] == 0 or not np.isfinite(self.data).all():
            raise ContractValidationError("آرایه ColorBuffer خالی یا دارای NaN/Inf است.")
        ro = np.ascontiguousarray(self.data, dtype=np.float32).copy()
        ro.setflags(write=False)
        object.__setattr__(self, "data", ro)

    @classmethod
    def from_ingest(cls,
                    data: np.ndarray,
                    color_space: BufferColorSpace,
                    domain: BufferDomain,
                    source_id: str,
                    frame_id: int,
                    timestamp: TimestampContract,
                    hard_clip_evidence: HardClipEvidence,
                    odt_applied: bool,
                    ingest_attestation: Optional[IngestAttestationRecord] = None,
                    display_spec: Optional[DisplaySpecV01] = None,
                    eligibility: BufferEligibility = BufferEligibility.PRODUCTION_ELIGIBLE) -> "ColorBuffer":
        _req_enum(color_space, BufferColorSpace, "color_space")
        _req_enum(domain, BufferDomain, "domain")
        _req_enum(eligibility, BufferEligibility, "eligibility")
        if domain == BufferDomain.SCENE_LINEAR and (odt_applied or display_spec is not None):
            raise ColorSpaceContractError("scene_linear در ingest نمی‌تواند odt_applied=True یا DisplaySpec داشته باشد.")
        if domain in (BufferDomain.DISPLAY_LINEAR, BufferDomain.DISPLAY_ENCODED) and display_spec is None:
            raise ColorSpaceContractError("دامنه‌های نمایشی نیازمند DisplaySpecV01 هستند.")
        arr = np.ascontiguousarray(data, dtype=np.float32)
        h0 = compute_array_sha256(arr, "<f4")
        return cls(
            data=arr, color_space=color_space, domain=domain, source_id=source_id,
            frame_id=frame_id, timestamp=timestamp, ingest_frame_sha256=h0,
            current_data_sha256=h0, odt_applied=odt_applied,
            hard_clip_evidence=hard_clip_evidence, ingest_attestation=ingest_attestation,
            display_spec=display_spec, transform_history=(), eligibility=eligibility,
        )

    def derive(self,
               new_data: np.ndarray,
               transform_kind: ColorTransformKind,
               operator_name: str,
               execution_mode: ColorTransformExecutionMode = ColorTransformExecutionMode.IN_PLACE_CORE,
               new_color_space: Optional[BufferColorSpace] = None,
               new_domain: Optional[BufferDomain] = None,
               new_odt_applied: Optional[bool] = None,
               new_display_spec: Optional[DisplaySpecV01] = None,
               keep_display_spec: bool = True,
               new_eligibility: Optional[BufferEligibility] = None) -> "ColorBuffer":
        next_cs = self.color_space if new_color_space is None else _req_enum(new_color_space, BufferColorSpace, "new_color_space")
        next_dom = self.domain if new_domain is None else _req_enum(new_domain, BufferDomain, "new_domain")
        next_odt = self.odt_applied if new_odt_applied is None else new_odt_applied
        next_spec = self.display_spec if (keep_display_spec and new_display_spec is None) else new_display_spec

        _assert_legal_color_transition(
            transform_kind, execution_mode,
            self.domain, self.color_space, self.odt_applied, self.display_spec,
            next_dom, next_cs, next_odt, next_spec,
            require_real_color_transforms=False,  # در validate تولید سخت‌گیرانه بررسی می‌شود
        )

        # خروجی هر تبدیل ساختگی یا هر بافر تشخیصی به‌طور خودکار غیرتولیدی علامت می‌خورد
        if (self.eligibility == BufferEligibility.DIAGNOSTIC_ONLY_NOT_FOR_PRODUCTION
                or execution_mode == ColorTransformExecutionMode.SYNTHETIC_FIXTURE_ONLY
                or new_eligibility == BufferEligibility.DIAGNOSTIC_ONLY_NOT_FOR_PRODUCTION):
            eff_elig = BufferEligibility.DIAGNOSTIC_ONLY_NOT_FOR_PRODUCTION
        else:
            eff_elig = BufferEligibility.PRODUCTION_ELIGIBLE

        arr = np.ascontiguousarray(new_data, dtype=np.float32)
        if arr.shape != self.data.shape or not np.isfinite(arr).all():
            raise ContractValidationError("داده مشتق‌شده نامعتبر است.")
        next_hash = compute_array_sha256(arr, "<f4")
        step = TransformStepRecord(
            step_index=len(self.transform_history), transform_kind=transform_kind,
            execution_mode=execution_mode, operator_name=operator_name,
            prev_data_sha256=self.current_data_sha256, next_data_sha256=next_hash,
            prev_domain=self.domain, next_domain=next_dom,
            prev_color_space=self.color_space, next_color_space=next_cs,
            prev_odt_applied=self.odt_applied, next_odt_applied=next_odt,
            prev_display_spec=self.display_spec, next_display_spec=next_spec,
        )
        return ColorBuffer(
            data=arr, color_space=next_cs, domain=next_dom, source_id=self.source_id,
            frame_id=self.frame_id, timestamp=self.timestamp,
            ingest_frame_sha256=self.ingest_frame_sha256, current_data_sha256=next_hash,
            odt_applied=next_odt, hard_clip_evidence=self.hard_clip_evidence,
            ingest_attestation=self.ingest_attestation, display_spec=next_spec,
            transform_history=self.transform_history + (step,), eligibility=eff_elig,
            contract_version=self.contract_version,
        )


def _validate_color_buffer_internal(buf: ColorBuffer,
                                    expected_cs: BufferColorSpace,
                                    expected_dom: BufferDomain,
                                    trust_anchor: TrustAnchor,
                                    require_production_eligible: bool,
                                    require_calibrated_auditor: bool,
                                    require_real_color_transforms: bool) -> Tuple[int, int, str]:
    if not isinstance(buf, ColorBuffer) or buf.contract_version != "0.1.0":
        raise ContractValidationError("ColorBuffer نامعتبر است.")
    if require_production_eligible and buf.eligibility != BufferEligibility.PRODUCTION_ELIGIBLE:
        raise MaskIntegrityError("بافر DIAGNOSTIC_ONLY_NOT_FOR_PRODUCTION در مسیر تولید مسدود شد.")
    if buf.color_space != expected_cs or buf.domain != expected_dom:
        raise ColorSpaceContractError(f"ناسازگاری فضای رنگ: ({buf.color_space.value},{buf.domain.value})")
    if expected_dom in (BufferDomain.DISPLAY_LINEAR, BufferDomain.DISPLAY_ENCODED) and buf.display_spec is None:
        raise ColorSpaceContractError("DisplaySpecV01 الزامی است.")

    # ۱. راستی‌آزمایی ریشه امضاشده Ingest
    att = buf.ingest_attestation
    if att is None:
        raise MaskIntegrityError("UNATTESTED_INGEST_ROOT: بافر فاقد IngestAttestationRecord است.")
    if (att.source_id != buf.source_id or att.frame_id != buf.frame_id or att.timestamp != buf.timestamp
            or not hmac.compare_digest(att.ingest_frame_sha256, buf.ingest_frame_sha256)):
        raise MaskIntegrityError("عدم تطابق IngestAttestationRecord با هویت یا ingest_frame_sha256 بافر.")
    trust_anchor.verify_ed25519(att.key_id, TrustKeyRole.INGEST_ATTESTOR, att.canonical_payload_bytes(), att.signature_hex)

    # ۲. راستی‌آزمایی کامل تک‌تک گام‌های تاریخچه در برابر حالت اولیه امضاشده و جدول ماشین حالت
    actual_cur = compute_array_sha256(buf.data, "<f4")
    if not hmac.compare_digest(actual_cur, buf.current_data_sha256):
        raise MaskIntegrityError("عدم تطابق داده با current_data_sha256.")

    if len(buf.transform_history) == 0:
        if not hmac.compare_digest(actual_cur, buf.ingest_frame_sha256):
            raise MaskIntegrityError("داده خام با ingest_frame_sha256 منطبق نیست.")
        if (buf.domain, buf.color_space, buf.odt_applied, buf.display_spec) != (
            att.initial_domain, att.initial_color_space, att.initial_odt_applied, att.initial_display_spec
        ):
            raise MaskIntegrityError("حالت اولیه بافر با IngestAttestationRecord امضاشده منطبق نیست.")
    else:
        first = buf.transform_history[0]
        if (not hmac.compare_digest(first.prev_data_sha256, buf.ingest_frame_sha256)
                or (first.prev_domain, first.prev_color_space, first.prev_odt_applied, first.prev_display_spec) != (
                    att.initial_domain, att.initial_color_space, att.initial_odt_applied, att.initial_display_spec
                )):
            raise MaskIntegrityError("گام نخست transform_history با حالت اولیه امضاشده Ingest منطبق نیست.")

        for idx, rec in enumerate(buf.transform_history):
            if rec.step_index != idx:
                raise MaskIntegrityError("اندیس transform_history نامعتبر است.")
            # بررسی قانونی بودن هر گام در ماشین حالت رسمی
            _assert_legal_color_transition(
                rec.transform_kind, rec.execution_mode,
                rec.prev_domain, rec.prev_color_space, rec.prev_odt_applied, rec.prev_display_spec,
                rec.next_domain, rec.next_color_space, rec.next_odt_applied, rec.next_display_spec,
                require_real_color_transforms=require_real_color_transforms,
            )
            if idx > 0:
                prev = buf.transform_history[idx - 1]
                if (not hmac.compare_digest(rec.prev_data_sha256, prev.next_data_sha256)
                        or (rec.prev_domain, rec.prev_color_space, rec.prev_odt_applied, rec.prev_display_spec) != (
                            prev.next_domain, prev.next_color_space, prev.next_odt_applied, prev.next_display_spec
                        )):
                    raise MaskIntegrityError("گسست میانی در transform_history.")

        last = buf.transform_history[-1]
        if (not hmac.compare_digest(last.next_data_sha256, actual_cur)
                or (last.next_domain, last.next_color_space, last.next_odt_applied, last.next_display_spec) != (
                    buf.domain, buf.color_space, buf.odt_applied, buf.display_spec
                )):
            raise MaskIntegrityError("حالت پایانی transform_history با بافر فعلی منطبق نیست.")

    # ۳. راستی‌آزمایی امضاشده HardClipEvidence (جلوگیری از جعل با نام ممیز ثبت‌شده)
    H, W = buf.data.shape[:2]
    hc = buf.hard_clip_evidence
    if hc.status == HardClipStatus.UNKNOWN:
        raise UnsafeMaskOperationError("BLOCKED_UNKNOWN_HARD_CLIP_EVIDENCE")
    if hc.attestation is None:
        raise MaskIntegrityError("HardClipEvidence فاقد HardClipAttestation امضاشده است (نام رشته‌ای ممیز کافی نیست).")
    ha = hc.attestation
    exp_mask_hash = None if hc.status == HardClipStatus.VERIFIED_NONE else compute_array_sha256(hc.mask.astype(np.uint8), "|u1")
    if (hc.source_id != buf.source_id or hc.frame_id != buf.frame_id or hc.timestamp != buf.timestamp
            or not hmac.compare_digest(hc.ingest_frame_sha256, buf.ingest_frame_sha256)
            or ha.source_id != buf.source_id or ha.frame_id != buf.frame_id or ha.timestamp != buf.timestamp
            or not hmac.compare_digest(ha.ingest_frame_sha256, buf.ingest_frame_sha256)
            or ha.auditor_id != hc.auditor_id or ha.auditor_version != hc.auditor_version
            or ha.status != hc.status or ha.mask_sha256 != exp_mask_hash):
        raise MaskIntegrityError("ناسازگاری HardClipEvidence با HardClipAttestation یا فریم منبع.")
    trust_anchor.verify_ed25519(ha.key_id, TrustKeyRole.INGEST_AUDITOR_ATTESTOR, ha.canonical_payload_bytes(), ha.signature_hex)

    aud_spec = trust_anchor.lookup_auditor(hc.auditor_id, hc.auditor_version)
    if require_calibrated_auditor and aud_spec.calibration_status != CalibrationStatus.CALIBRATED_ON_REAL_DATA:
        raise UnsafeMaskOperationError("UNCALIBRATED_AUDITOR_BLOCKED_IN_PRODUCTION")
    if hc.status == HardClipStatus.VERIFIED_MASK and (hc.mask is None or hc.mask.shape != (H, W)):
        raise ContractValidationError("ابعاد HardClipEvidence.mask همخوان نیست.")
    return H, W, aud_spec.calibration_status.value


# ==============================================================================
# ۴. ماسک معنایی با گواهی واقعی اجرا، واردسازی و انتقال زمانی هم‌تراز Fail-Closed
# ==============================================================================
@dataclass(frozen=True)
class HumanReviewRecord:
    record_id: str
    key_id: str
    reviewer_id: str
    reviewed_at_utc: str
    annotation_source_uri: str
    source_id: str
    frame_id: int
    timestamp: TimestampContract
    class_name: str
    presence_status: MaskPresenceStatus
    alpha_sha256: str
    ingest_frame_sha256: str
    signature_hex: str

    def __post_init__(self):
        if _req_enum(self.presence_status, MaskPresenceStatus, "presence_status") == MaskPresenceStatus.UNKNOWN:
            raise ContractValidationError("رکورد انسانی نمی‌تواند UNKNOWN باشد.")

    def canonical_payload_bytes(self) -> bytes:
        payload = {
            "record_id": self.record_id, "key_id": self.key_id, "reviewer_id": self.reviewer_id,
            "reviewed_at_utc": self.reviewed_at_utc, "annotation_source_uri": self.annotation_source_uri,
            "source_id": self.source_id, "frame_id": self.frame_id, "pts": self.timestamp.pts,
            "time_base_num": self.timestamp.time_base_num, "time_base_den": self.timestamp.time_base_den,
            "class_name": self.class_name, "presence_status": self.presence_status.value,
            "alpha_sha256": self.alpha_sha256, "ingest_frame_sha256": self.ingest_frame_sha256,
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


@dataclass(frozen=True)
class AbsenceEvidence:
    source_id: str
    frame_id: int
    timestamp: TimestampContract
    ingest_frame_sha256: str
    class_name: str
    detector_id: str
    detector_version: str
    evaluated_full_frame: bool
    absence_confidence: float
    max_class_score: float
    attestation: Optional[DetectorExecutionAttestation] = None

    def __post_init__(self):
        if not isinstance(self.evaluated_full_frame, bool):
            raise ContractValidationError("evaluated_full_frame باید bool باشد.")
        for fn, val in (("absence_confidence", self.absence_confidence), ("max_class_score", self.max_class_score)):
            if isinstance(val, bool) or not np.isfinite(val) or not (0.0 <= float(val) <= 1.0):
                raise ContractValidationError(f"{fn} خارج از [0, 1] است.")


@dataclass(frozen=True)
class CalibratedMaskThresholds:
    min_present_confidence: float = 0.75
    min_present_alpha: float = 1e-4
    min_absent_confidence: float = 0.85
    max_absent_class_score: float = 0.05
    min_transfer_validity: float = 0.70
    max_propagated_confidence: float = 0.95
    max_protected_mass_loss_ratio: float = 0.02
    calibration_status: CalibrationStatus = CalibrationStatus.UNCALIBRATED_PLACEHOLDER


DEFAULT_UNCL_THRESHOLDS = CalibratedMaskThresholds(calibration_status=CalibrationStatus.UNCALIBRATED_PLACEHOLDER)


@dataclass(frozen=True)
class SemanticMask:
    source_id: str
    frame_id: int
    timestamp: TimestampContract
    class_name: str
    alpha: np.ndarray
    confidence_map: np.ndarray
    confidence_scalar: float
    provenance: MaskProvenance
    presence_status: MaskPresenceStatus
    detector_id: Optional[str] = None
    detector_version: Optional[str] = None
    detector_attestation: Optional[DetectorExecutionAttestation] = None
    human_review_record: Optional[HumanReviewRecord] = None
    absence_evidence: Optional[AbsenceEvidence] = None

    def __post_init__(self):
        _req_enum(self.provenance, MaskProvenance, "provenance")
        _req_enum(self.presence_status, MaskPresenceStatus, "presence_status")
        if self.alpha.dtype != np.float32 or self.confidence_map.dtype != np.float32:
            raise ContractValidationError("alpha و confidence_map باید float32 باشند.")
        a_ro = np.ascontiguousarray(self.alpha, dtype=np.float32).copy()
        c_ro = np.ascontiguousarray(self.confidence_map, dtype=np.float32).copy()
        a_ro.setflags(write=False)
        c_ro.setflags(write=False)
        object.__setattr__(self, "alpha", a_ro)
        object.__setattr__(self, "confidence_map", c_ro)
        _validate_mask_structure(self, None, DEFAULT_UNCL_THRESHOLDS)


def _validate_mask_structure(mask: SemanticMask, expected_shape: Optional[Tuple[int, int]],
                             thresholds: CalibratedMaskThresholds) -> None:
    _req_enum(mask.provenance, MaskProvenance, "provenance")
    _req_enum(mask.presence_status, MaskPresenceStatus, "presence_status")
    a, c = mask.alpha, mask.confidence_map
    if a.ndim != 2 or a.shape[0] == 0 or a.shape[1] == 0 or c.shape != a.shape:
        raise ContractValidationError("ابعاد ماسک نامعتبر است.")
    if expected_shape is not None and a.shape != expected_shape:
        raise ContractValidationError("ابعاد ماسک با تصویر همخوان نیست.")
    if not (np.isfinite(a).all() and np.isfinite(c).all() and np.isfinite(mask.confidence_scalar)):
        raise ContractValidationError("ماسک دارای NaN/Inf است.")
    if float(a.min()) < 0.0 or float(a.max()) > 1.0 or float(c.min()) < 0.0 or float(c.max()) > 1.0:
        raise ContractValidationError("مقادیر ماسک خارج از [0, 1] است.")
    if isinstance(mask.confidence_scalar, bool) or not (0.0 <= float(mask.confidence_scalar) <= 1.0):
        raise ContractValidationError("confidence_scalar نامعتبر است.")

    if mask.provenance == MaskProvenance.HUMAN_VERIFIED:
        if mask.human_review_record is None or mask.presence_status == MaskPresenceStatus.UNKNOWN:
            raise MaskIntegrityError("ماسک HUMAN_VERIFIED فاقد رکورد یا دارای UNKNOWN است.")
    else:
        if mask.human_review_record is not None:
            raise MaskIntegrityError("ماسک غیرانسانی نمی‌تواند HumanReviewRecord داشته باشد.")

    if mask.presence_status == MaskPresenceStatus.VERIFIED_ABSENT:
        if float(a.max()) > 0.0:
            raise ContractValidationError("غیاب جعلی: VERIFIED_ABSENT با آلفای غیرصفر.")
        if mask.provenance != MaskProvenance.HUMAN_VERIFIED:
            ev = mask.absence_evidence
            if ev is None or not ev.evaluated_full_frame:
                raise ContractValidationError("VERIFIED_ABSENT فاقد AbsenceEvidence کامل است.")
            if (ev.absence_confidence < thresholds.min_absent_confidence
                    or ev.max_class_score > thresholds.max_absent_class_score
                    or float(mask.confidence_scalar) < thresholds.min_absent_confidence):
                raise ContractValidationError("اطمینان غیاب زیر آستانه است.")
    elif mask.presence_status == MaskPresenceStatus.VERIFIED_PRESENT:
        active = a > thresholds.min_present_alpha
        if not np.any(active):
            raise ContractValidationError("VERIFIED_PRESENT با آلفای صفر نامعتبر است.")
        if mask.provenance != MaskProvenance.HUMAN_VERIFIED:
            if float(mask.confidence_scalar) < thresholds.min_present_confidence or float(np.mean(c[active])) < thresholds.min_present_confidence:
                raise ContractValidationError("اطمینان VERIFIED_PRESENT ناکافی است.")


def verify_mask_authenticity_against_buffer(mask: SemanticMask,
                                            buf: ColorBuffer,
                                            trust_anchor: TrustAnchor,
                                            thresholds: CalibratedMaskThresholds,
                                            require_calibrated_models: bool) -> str:
    """راستی‌آزمایی کامل ساختار، اتصال فریم، امضای Ed25519 (انسانی یا مدل) و کالیبراسیون."""
    _validate_mask_structure(mask, buf.data.shape[:2], thresholds)
    if mask.source_id != buf.source_id or mask.frame_id != buf.frame_id or mask.timestamp != buf.timestamp:
        raise ContractValidationError(f"ماسک '{mask.class_name}' با فریم بافر هم‌تراز نیست.")

    a_hash = compute_array_sha256(mask.alpha, "<f4")
    c_hash = compute_array_sha256(mask.confidence_map, "<f4")

    if mask.provenance == MaskProvenance.HUMAN_VERIFIED:
        assert mask.human_review_record is not None
        rec = mask.human_review_record
        if rec.reviewer_id not in trust_anchor.authenticated_reviewers:
            raise MaskIntegrityError(f"بازبین '{rec.reviewer_id}' احرازشده نیست.")
        if (rec.source_id != buf.source_id or rec.frame_id != buf.frame_id or rec.timestamp != buf.timestamp
                or rec.class_name != mask.class_name or rec.presence_status != mask.presence_status
                or not hmac.compare_digest(rec.ingest_frame_sha256, buf.ingest_frame_sha256)
                or not hmac.compare_digest(rec.alpha_sha256, a_hash)):
            raise MaskIntegrityError(f"نقض یکپارچگی/بازپخش گواهی انسانی روی '{mask.class_name}'.")
        trust_anchor.verify_ed25519(rec.key_id, TrustKeyRole.HUMAN_REVIEWER_AUTHORITY, rec.canonical_payload_bytes(), rec.signature_hex)
        return "HUMAN_VERIFIED_ED25519"

    if mask.presence_status == MaskPresenceStatus.UNKNOWN:
        return "UNKNOWN"

    # برای VERIFIED_ABSENT غیرانسانی: گواهی امضاشده اجرای واقعی مدل الزامی است
    if mask.presence_status == MaskPresenceStatus.VERIFIED_ABSENT:
        assert mask.absence_evidence is not None
        ev = mask.absence_evidence
        att = ev.attestation
        if att is None:
            raise MaskIntegrityError(f"AbsenceEvidence برای '{mask.class_name}' فاقد DetectorExecutionAttestation امضاشده است.")
        if (ev.source_id != buf.source_id or ev.frame_id != buf.frame_id or ev.timestamp != buf.timestamp
                or ev.class_name != mask.class_name or not hmac.compare_digest(ev.ingest_frame_sha256, buf.ingest_frame_sha256)
                or att.source_id != buf.source_id or att.frame_id != buf.frame_id or att.timestamp != buf.timestamp
                or att.class_name != mask.class_name or att.presence_status != MaskPresenceStatus.VERIFIED_ABSENT
                or att.detector_id != ev.detector_id or att.detector_version != ev.detector_version
                or not hmac.compare_digest(att.ingest_frame_sha256, buf.ingest_frame_sha256)
                or not hmac.compare_digest(att.alpha_sha256, a_hash)
                or not hmac.compare_digest(att.confidence_map_sha256, c_hash)
                or att.evaluated_full_frame != ev.evaluated_full_frame
                or att.absence_confidence != ev.absence_confidence
                or att.max_class_score != ev.max_class_score):
            raise MaskIntegrityError(f"ناسازگاری AbsenceEvidence با گواهی اجرای مدل روی '{mask.class_name}'.")
        trust_anchor.verify_ed25519(att.key_id, TrustKeyRole.MODEL_RUNNER_ATTESTOR, att.canonical_payload_bytes(), att.signature_hex)
        det = trust_anchor.lookup_detector(ev.detector_id, ev.detector_version)
        if require_calibrated_models and det.calibration_status != CalibrationStatus.CALIBRATED_ON_REAL_DATA:
            raise UnsafeMaskOperationError(f"UNCALIBRATED_DETECTOR_BLOCKED_IN_PRODUCTION: {mask.class_name}")
        return det.calibration_status.value

    # برای VERIFIED_PRESENT غیرانسانی: detector_id، detector_version و گواهی اجرای واقعی مدل الزامی است
    if not mask.detector_id or not mask.detector_version:
        raise MaskIntegrityError(f"VERIFIED_PRESENT بدون detector_id/detector_version روی '{mask.class_name}' مسدود شد.")
    att = mask.detector_attestation
    if att is None:
        raise MaskIntegrityError(f"VERIFIED_PRESENT برای '{mask.class_name}' فاقد DetectorExecutionAttestation امضاشده است.")
    if (att.source_id != buf.source_id or att.frame_id != buf.frame_id or att.timestamp != buf.timestamp
            or att.class_name != mask.class_name or att.presence_status != MaskPresenceStatus.VERIFIED_PRESENT
            or att.detector_id != mask.detector_id or att.detector_version != mask.detector_version
            or not hmac.compare_digest(att.ingest_frame_sha256, buf.ingest_frame_sha256)
            or not hmac.compare_digest(att.alpha_sha256, a_hash)
            or not hmac.compare_digest(att.confidence_map_sha256, c_hash)):
        raise MaskIntegrityError(f"ناسازگاری VERIFIED_PRESENT با DetectorExecutionAttestation روی '{mask.class_name}'.")
    trust_anchor.verify_ed25519(att.key_id, TrustKeyRole.MODEL_RUNNER_ATTESTOR, att.canonical_payload_bytes(), att.signature_hex)
    det = trust_anchor.lookup_detector(mask.detector_id, mask.detector_version)
    if require_calibrated_models and det.calibration_status != CalibrationStatus.CALIBRATED_ON_REAL_DATA:
        raise UnsafeMaskOperationError(f"UNCALIBRATED_DETECTOR_BLOCKED_IN_PRODUCTION: {mask.class_name}")
    return det.calibration_status.value


MANDATORY_PROTECTED_CLASSES: Tuple[str, ...] = (
    "face_skin", "hand_skin", "eyes", "lips", "brows", "glasses", "product", "logo", "brand_color"
)


@dataclass(frozen=True)
class PropagationResult:
    mask: SemanticMask
    uncertain_region_mask: np.ndarray      # bool (H, W): نواحی OOB یا پوشیده که اعتماد 0 دارند
    partial_protected_loss: bool           # True اگر بخشی از یک ناحیه حفاظتی در پوشیدگی/OOB گم شد


def propagate_mask_temporally_aligned(prev_mask: SemanticMask,
                                      prev_buf: ColorBuffer,
                                      trust_anchor: TrustAnchor,
                                      flow_bwd: np.ndarray,
                                      occlusion_mask: np.ndarray,
                                      new_source_id: str,
                                      new_frame_id: int,
                                      new_timestamp: TimestampContract,
                                      cut_decision: CutDecision,
                                      decay_tau_sec: float = 0.50,
                                      max_continuous_gap_sec: Fraction = Fraction(1, 2),
                                      thresholds: CalibratedMaskThresholds = DEFAULT_UNCL_THRESHOLDS,
                                      require_calibrated_models: bool = False) -> PropagationResult:
    """
    انتقال زمانی هم‌تراز با اعتبارسنجی کامل شواهد prev_mask پیش از Warp:
      - در ناحیه پوشیده یا OOB، اعتماد محلی صفر هرگز به «حفاظت معتبر» تعبیر نمی‌شود.
      - اگر بخشی از یک کلاس حفاظتی (چشم/لوگو/محصول/...) پوشیده یا از کادر خارج شود در حالی که
        بخش دیگر هنوز باقی است، وضعیت ماسک به UNKNOWN تنزل می‌یابد (Fail-Closed).
    """
    _req_enum(cut_decision, CutDecision, "cut_decision")
    if not np.isfinite(decay_tau_sec) or decay_tau_sec <= 0.0:
        raise ContractValidationError("decay_tau_sec نامعتبر است.")

    # اعتبارسنجی کامل اصالت و شواهد ماسک مبدأ پیش از هر انتقال
    verify_mask_authenticity_against_buffer(
        prev_mask, prev_buf, trust_anchor, thresholds, require_calibrated_models=require_calibrated_models
    )

    H, W = prev_mask.alpha.shape
    if flow_bwd.shape != (H, W, 2) or flow_bwd.dtype != np.float32 or not np.isfinite(flow_bwd).all():
        raise ContractValidationError("flow_bwd نامعتبر است.")
    if occlusion_mask.shape != (H, W) or occlusion_mask.dtype != np.bool_:
        raise ContractValidationError("occlusion_mask نامعتبر است.")

    trans = classify_temporal_transition(
        prev_mask.source_id, prev_mask.frame_id, prev_mask.timestamp,
        new_source_id, new_frame_id, new_timestamp, max_continuous_gap_sec,
    )
    all_uncertain = np.ones((H, W), dtype=np.bool_)

    if cut_decision == CutDecision.HARD_CUT_CONFIRMED or trans.must_reset_state or trans.exact_dt_sec is None:
        m_unk = SemanticMask(
            new_source_id, new_frame_id, new_timestamp, prev_mask.class_name,
            np.zeros((H, W), np.float32), np.zeros((H, W), np.float32), 0.0,
            MaskProvenance.TEMPORAL_PROPAGATED, MaskPresenceStatus.UNKNOWN,
        )
        return PropagationResult(m_unk, all_uncertain, partial_protected_loss=True)

    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    mx, my = gx + flow_bwd[..., 0], gy + flow_bwd[..., 1]
    oob = (mx < 0.0) | (mx > float(W - 1)) | (my < 0.0) | (my > float(H - 1))
    invalid = oob | occlusion_mask

    warped_alpha_unmasked = cv2.remap(prev_mask.alpha, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    warped_conf_unmasked = cv2.remap(prev_mask.confidence_map, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

    dt_decay = math.exp(-float(trans.exact_dt_sec) / float(decay_tau_sec))
    new_alpha = np.where(invalid, 0.0, warped_alpha_unmasked).astype(np.float32)
    if float(new_alpha.min()) < -1e-6 or float(new_alpha.max()) > 1.0 + 1e-6:
        raise ContractValidationError("خروجی Warp آلفا خارج از [0, 1] است.")
    new_alpha = np.where(new_alpha < 0.0, 0.0, np.where(new_alpha > 1.0, 1.0, new_alpha)).astype(np.float32)
    new_conf_map = np.minimum(np.where(invalid, 0.0, warped_conf_unmasked * dt_decay), thresholds.max_propagated_confidence).astype(np.float32)

    # تشخیص از دست رفتن جزئی ناحیه حفاظتی در اثر پوشیدگی یا خروج از کادر (OOB)
    is_protected = prev_mask.class_name in MANDATORY_PROTECTED_CLASSES
    occluded_active_px = bool(np.any(invalid & (warped_alpha_unmasked > thresholds.min_present_alpha)))
    prev_mass = float(np.sum(prev_mask.alpha))
    surviving_mass = float(np.sum(new_alpha))
    mass_loss_ratio = ((prev_mass - surviving_mass) / prev_mass) if prev_mass > 1e-6 else 0.0
    oob_or_occ_mass_loss = (prev_mass > 1e-6) and (mass_loss_ratio > thresholds.max_protected_mass_loss_ratio)
    partial_loss = is_protected and (occluded_active_px or oob_or_occ_mass_loss)

    valid_ratio = float(np.mean(~invalid))
    new_conf_scalar = float(min(prev_mask.confidence_scalar * dt_decay * valid_ratio, thresholds.max_propagated_confidence))
    active = new_alpha > thresholds.min_present_alpha

    # اعتماد صفر در ناحیه پوشیده/OOB روی کلاس حفاظتی هرگز وضعیت VERIFIED_PRESENT نمی‌سازد -> Fail-Closed UNKNOWN
    if (not partial_loss
            and not (is_protected and bool(np.any(invalid)))
            and prev_mask.presence_status == MaskPresenceStatus.VERIFIED_PRESENT
            and valid_ratio >= thresholds.min_transfer_validity
            and new_conf_scalar >= thresholds.min_present_confidence
            and np.any(active)
            and float(np.mean(new_conf_map[active])) >= thresholds.min_present_confidence):
        next_status = MaskPresenceStatus.VERIFIED_PRESENT
    else:
        next_status = MaskPresenceStatus.UNKNOWN

    m_out = SemanticMask(
        new_source_id, new_frame_id, new_timestamp, prev_mask.class_name,
        new_alpha, new_conf_map, new_conf_scalar,
        MaskProvenance.TEMPORAL_PROPAGATED, next_status,
    )
    return PropagationResult(m_out, invalid, partial_protected_loss=partial_loss)


@dataclass(frozen=True)
class SemanticFrameMasks:
    source_id: str
    frame_id: int
    timestamp: TimestampContract
    masks: Mapping[str, SemanticMask]

    def __post_init__(self):
        object.__setattr__(self, "masks", MappingProxyType(dict(self.masks)))


# ==============================================================================
# ۵. سیاست حفاظت، ProtectionGate، قفل بردار نور و هسته داخلی Key/Fill و Retouch
# ==============================================================================
MAX_BINARY_LOCK_ALPHA_THRESH: float = 0.01


@dataclass(frozen=True)
class ProtectionPolicy:
    operation: OperationType
    required_known_classes: Tuple[str, ...]
    binary_lock_classes: Tuple[str, ...]
    eyes_lips_mode: EyesLipsMode
    eyes_lips_lighting_cap: float = 0.80
    lock_hard_clip: bool = True
    binary_lock_alpha_thresh: float = 1e-4

    def __post_init__(self):
        op = _req_enum(self.operation, OperationType, "operation")
        mode = _req_enum(self.eyes_lips_mode, EyesLipsMode, "eyes_lips_mode")
        if not isinstance(self.lock_hard_clip, bool) or not self.lock_hard_clip:
            raise ContractValidationError("قفل Hard-Clip اجباری است.")
        if (isinstance(self.binary_lock_alpha_thresh, bool) or not np.isfinite(self.binary_lock_alpha_thresh)
                or not (0.0 < float(self.binary_lock_alpha_thresh) <= MAX_BINARY_LOCK_ALPHA_THRESH)):
            raise ContractValidationError("binary_lock_alpha_thresh باید در (0, 0.01] باشد.")
        if (isinstance(self.eyes_lips_lighting_cap, bool) or not np.isfinite(self.eyes_lips_lighting_cap)
                or not (0.0 < float(self.eyes_lips_lighting_cap) <= 0.80)):
            raise ContractValidationError("eyes_lips_lighting_cap باید در (0, 0.80] باشد.")
        if not set(MANDATORY_PROTECTED_CLASSES).issubset(set(self.required_known_classes)):
            raise ContractValidationError("حذف نواحی حفاظتی الزامی مجاز نیست.")
        if not {"product", "logo", "brand_color"}.issubset(set(self.binary_lock_classes)):
            raise ContractValidationError("قفل product/logo/brand_color الزامی است.")
        if op == OperationType.SKIN_RETOUCH and (
            mode != EyesLipsMode.BINARY_LOCK or not {"eyes", "lips", "brows", "glasses"}.issubset(set(self.binary_lock_classes))
        ):
            raise ContractValidationError("در SKIN_RETOUCH قفل باینری چشم/لب/ابرو/عینک الزامی است.")


PRODUCTION_POLICIES: Mapping[OperationType, ProtectionPolicy] = MappingProxyType({
    OperationType.LIGHTING_LOCAL: ProtectionPolicy(
        OperationType.LIGHTING_LOCAL, MANDATORY_PROTECTED_CLASSES,
        ("product", "logo", "brand_color"), EyesLipsMode.PROPORTIONAL_CAP, 0.80, True, 1e-4,
    ),
    OperationType.SKIN_RETOUCH: ProtectionPolicy(
        OperationType.SKIN_RETOUCH, MANDATORY_PROTECTED_CLASSES,
        ("eyes", "lips", "brows", "glasses", "product", "logo", "brand_color"), EyesLipsMode.BINARY_LOCK, 0.80, True, 1e-4,
    ),
})


@dataclass(frozen=True)
class ResolvedProtectionSnapshot:
    alpha_snapshots: Mapping[str, np.ndarray]
    binary_lock_mask: np.ndarray
    calibration_report: Mapping[str, str]


def _resolve_protection_internal(buf: ColorBuffer,
                                 frame_masks: SemanticFrameMasks,
                                 policy: ProtectionPolicy,
                                 expected_op: OperationType,
                                 trust_anchor: TrustAnchor,
                                 thresholds: CalibratedMaskThresholds,
                                 require_calibrated_models: bool) -> ResolvedProtectionSnapshot:
    if not isinstance(policy, ProtectionPolicy) or policy.operation != expected_op:
        raise ContractValidationError(f"عدم تطابق سیاست با عملیات {expected_op.value}.")
    if require_calibrated_models and thresholds.calibration_status != CalibrationStatus.CALIBRATED_ON_REAL_DATA:
        raise UnsafeMaskOperationError("UNCALIBRATED_THRESHOLDS_BLOCKED_IN_PRODUCTION")
    if (frame_masks.source_id != buf.source_id or frame_masks.frame_id != buf.frame_id
            or frame_masks.timestamp != buf.timestamp):
        raise ContractValidationError("عدم تطابق source_id/frame_id/timestamp بین بافر و ماسک‌ها.")

    H, W = buf.data.shape[:2]
    snaps: Dict[str, np.ndarray] = {}
    cal_rep: Dict[str, str] = {"thresholds": thresholds.calibration_status.value}
    for key, m in frame_masks.masks.items():
        if m.class_name != key:
            raise ContractValidationError(f"عدم تطابق کلید '{key}' با class_name.")
        cal_rep[key] = verify_mask_authenticity_against_buffer(
            m, buf, trust_anchor, thresholds, require_calibrated_models=require_calibrated_models
        )
        s = np.zeros((H, W), np.float32) if m.presence_status == MaskPresenceStatus.VERIFIED_ABSENT else m.alpha.copy()
        s.setflags(write=False)
        snaps[key] = s

    allowed = (MaskPresenceStatus.VERIFIED_PRESENT, MaskPresenceStatus.VERIFIED_ABSENT)
    for cls_name in policy.required_known_classes:
        m = frame_masks.masks.get(cls_name)
        if m is None or m.presence_status not in allowed:
            raise UnsafeMaskOperationError(f"BLOCKED_UNKNOWN_PROTECTED_REGION: '{cls_name}'")

    lock = np.zeros((H, W), dtype=np.bool_)
    for cls_name in policy.binary_lock_classes:
        lock |= (snaps[cls_name] > policy.binary_lock_alpha_thresh)
    if buf.hard_clip_evidence.status == HardClipStatus.VERIFIED_MASK:
        assert buf.hard_clip_evidence.mask is not None
        lock |= buf.hard_clip_evidence.mask
    lock.setflags(write=False)
    return ResolvedProtectionSnapshot(MappingProxyType(snaps), lock, MappingProxyType(cal_rep))


@dataclass(frozen=True)
class LightLockResult:
    status: Literal["ACCEPTED", "CLAMPED_TO_CONE", "SCENE_LIGHT_UNKNOWN", "INVALID_VIRTUAL_VECTOR", "REJECTED_ANTIPARALLEL_180"]
    locked_dir: Optional[np.ndarray]
    directional_allowed: bool
    angle_deg: Optional[float]


def enforce_scene_light_angle_lock(virtual_dir: Optional[np.ndarray],
                                   scene_dir: Optional[np.ndarray],
                                   scene_dir_confidence: float,
                                   min_scene_confidence: float = 0.60,
                                   max_angle_deg: float = 35.0) -> LightLockResult:
    if scene_dir is None or not np.isfinite(scene_dir_confidence) or not (min_scene_confidence <= scene_dir_confidence <= 1.0):
        return LightLockResult("SCENE_LIGHT_UNKNOWN", None, False, None)
    s_arr = np.asarray(scene_dir, dtype=np.float64)
    if s_arr.shape != (3,) or not np.isfinite(s_arr).all() or float(np.linalg.norm(s_arr)) < 1e-6:
        return LightLockResult("SCENE_LIGHT_UNKNOWN", None, False, None)
    s = s_arr / float(np.linalg.norm(s_arr))
    if virtual_dir is None:
        return LightLockResult("INVALID_VIRTUAL_VECTOR", None, False, None)
    v_arr = np.asarray(virtual_dir, dtype=np.float64)
    if v_arr.shape != (3,) or not np.isfinite(v_arr).all() or float(np.linalg.norm(v_arr)) < 1e-6:
        return LightLockResult("INVALID_VIRTUAL_VECTOR", None, False, None)
    v = v_arr / float(np.linalg.norm(v_arr))

    cos_th = float(np.clip(np.dot(v, s), -1.0, 1.0))
    ang = float(np.degrees(np.arccos(cos_th)))
    if ang <= max_angle_deg:
        return LightLockResult("ACCEPTED", v.astype(np.float32), True, ang)
    perp = v - cos_th * s
    perp_n = float(np.linalg.norm(perp))
    if cos_th <= -1.0 + 1e-6 or perp_n < 1e-6:
        return LightLockResult("REJECTED_ANTIPARALLEL_180", None, False, 180.0)
    rad = np.radians(max_angle_deg)
    c = np.cos(rad) * s + np.sin(rad) * (perp / perp_n)
    c /= float(np.linalg.norm(c))
    return LightLockResult("CLAMPED_TO_CONE", c.astype(np.float32), True, max_angle_deg)


def fast_guided_filter_unclamped(guide: np.ndarray, src: np.ndarray, radius: int, eps: float) -> np.ndarray:
    if guide.shape != src.shape or guide.ndim != 2 or not (np.isfinite(guide).all() and np.isfinite(src).all()):
        raise ContractValidationError("ورودی Guided Filter نامعتبر است.")
    I, p = guide.astype(np.float64, copy=False), src.astype(np.float64, copy=False)
    k = (2 * radius + 1, 2 * radius + 1)
    mI, mp = cv2.boxFilter(I, cv2.CV_64F, k), cv2.boxFilter(p, cv2.CV_64F, k)
    vI = np.maximum(cv2.boxFilter(I * I, cv2.CV_64F, k) - mI * mI, 0.0)
    a = (cv2.boxFilter(I * p, cv2.CV_64F, k) - mI * mp) / (vI + float(eps))
    b = mp - a * mI
    return (cv2.boxFilter(a, cv2.CV_64F, k) * I + cv2.boxFilter(b, cv2.CV_64F, k)).astype(np.float32)


def _ap1_luma(rgb: np.ndarray) -> np.ndarray:
    return (0.2722287 * rgb[..., 0] + 0.6740818 * rgb[..., 1] + 0.0536895 * rgb[..., 2]).astype(np.float32)


def _smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / max(e1 - e0, 1e-6), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def compute_exact_feature_cap_ev(ev_cand: np.ndarray,
                                 ev_ref: np.ndarray,
                                 feat_alpha: np.ndarray,
                                 full_membership_cap_q: float = 0.80) -> np.ndarray:
    """
    قانون ریاضی دقیق سقف نور:
      s(f) = 3f^2 - 2f^3  (Hermite C1 روی [0, 1])
      M(f) = 1 - (1 - q) * s(f)
      - در f=0:      M(0) = 1.00       (پوست خالص، بدون پرش در f~1e-4)
      - در f=0.25:   M(0.25) = 0.96875 (96.875% برای q=0.80)
      - در f=0.50:   M(0.50) = 0.90000 (90.0% برای q=0.80)
      - در f=1.00:   M(1.00) = 0.80000 (سقف دقیق 80% نسبت به ev_ref و هم‌علامت با آن)
    """
    f = np.clip(feat_alpha.astype(np.float32, copy=False), 0.0, 1.0)
    s = (f * f * (3.0 - 2.0 * f)).astype(np.float32)
    q = float(full_membership_cap_q)
    m = (1.0 - (1.0 - q) * s).astype(np.float32)
    lo = ((1.0 - s) * np.minimum(0.0, ev_cand) + s * np.minimum(0.0, q * ev_ref)).astype(np.float32)
    hi = ((1.0 - s) * np.maximum(0.0, ev_cand) + s * np.maximum(0.0, q * ev_ref)).astype(np.float32)
    return np.clip(m * ev_cand, lo, hi).astype(np.float32)


def _execute_key_fill_core(buf: ColorBuffer,
                           frame_masks: SemanticFrameMasks,
                           trust_anchor: TrustAnchor,
                           thresholds: CalibratedMaskThresholds,
                           require_production: bool,
                           ev_key: float,
                           ev_fill: float,
                           subject_instance_map: Optional[np.ndarray],
                           normal_map: Optional[np.ndarray],
                           scene_light_dir: Optional[np.ndarray],
                           scene_light_confidence: float,
                           virtual_key_dir: Optional[np.ndarray],
                           policy: ProtectionPolicy,
                           fill_shadow_floor: float,
                           fill_shadow_low: float,
                           fill_shadow_high: float,
                           adj_skin_sigma_px: float,
                           min_adj_skin_support: float) -> Tuple[ColorBuffer, Dict[str, object]]:
    H, W, hc_cal = _validate_color_buffer_internal(
        buf, BufferColorSpace.ACESCG, BufferDomain.SCENE_LINEAR, trust_anchor,
        require_production_eligible=require_production,
        require_calibrated_auditor=require_production,
        require_real_color_transforms=require_production,
    )
    if not (0.0 <= fill_shadow_floor < fill_shadow_low < fill_shadow_high) or adj_skin_sigma_px <= 0.0 or min_adj_skin_support <= 0.0:
        raise ContractValidationError("پارامترهای Key/Fill نامعتبرند.")

    snap = _resolve_protection_internal(
        buf, frame_masks, policy, OperationType.LIGHTING_LOCAL, trust_anchor, thresholds,
        require_calibrated_models=require_production,
    )
    face_a, eyes_a = snap.alpha_snapshots["face_skin"], snap.alpha_snapshots["eyes"]
    lips_a, glasses_a = snap.alpha_snapshots["lips"], snap.alpha_snapshots["glasses"]
    lock = snap.binary_lock_mask

    zone_a = np.maximum(face_a, np.maximum(eyes_a, lips_a)).astype(np.float32)
    feat_a = np.maximum(np.maximum(eyes_a, lips_a), glasses_a).astype(np.float32)
    active_zone = (zone_a > 0.0) & (~lock)

    # اعتبارسنجی سخت‌گیرانه subject_instance_map (رفع کامل باگ نقشه تمام‌صفر و اختلاط دو چهره)
    if subject_instance_map is not None:
        if (subject_instance_map.shape != (H, W)
                or not np.issubdtype(subject_instance_map.dtype, np.integer)
                or int(np.min(subject_instance_map)) < 0):
            raise ContractValidationError("subject_instance_map باید صحیح غیرمنفی با ابعاد دقیق تصویر باشد.")
        inst_map = subject_instance_map.astype(np.int32, copy=False)
        if np.any(active_zone & (inst_map == 0)):
            raise UnsafeMaskOperationError(
                "UNASSIGNED_SUBJECT_ID_IN_ACTIVE_ZONE: پیکسل‌های فعال فاقد شناسه سوژه معتبر (>0) هستند."
            )
        subject_ids = [int(i) for i in np.unique(inst_map[active_zone]) if i > 0]
        # گارد جلوگیری از اختلاط دو چهره گسسته با یک شناسه مشترک
        close_k = np.ones((9, 9), np.uint8)
        for sid in subject_ids:
            sid_face = cv2.morphologyEx(((inst_map == sid) & (face_a >= 0.5)).astype(np.uint8), cv2.MORPH_CLOSE, close_k)
            n_isl, _ = cv2.connectedComponents(sid_face, connectivity=8)
            if n_isl > 2:  # background + بیش از 1 جزیره چهره گسسته با یک شناسه!
                raise UnsafeMaskOperationError(
                    f"AMBIGUOUS_SHARED_SUBJECT_ID: شناسه {sid} بین بیش از یک چهره گسسته مشترک است."
                )
    else:
        n_comp, comp_labels = cv2.connectedComponents((zone_a > 0.0).astype(np.uint8), connectivity=8)
        inst_map = comp_labels.astype(np.int32)
        subject_ids = list(range(1, n_comp))

    # قفل بردار نور و نرمال واحد
    light_lock_status = "NON_DIRECTIONAL"
    if normal_map is not None or virtual_key_dir is not None:
        if normal_map is None or normal_map.shape != (H, W, 3) or normal_map.dtype != np.float32 or not np.isfinite(normal_map).all():
            raise ContractValidationError("normal_map نامعتبر است.")
        if np.any(active_zone):
            norms = np.linalg.norm(normal_map[active_zone].astype(np.float64), axis=-1)
            if float(np.max(np.abs(norms - 1.0))) > 1e-2:
                raise ContractValidationError("normal_map دارای بردارهای غیرواحد است.")
        lr = enforce_scene_light_angle_lock(virtual_key_dir, scene_light_dir, scene_light_confidence)
        light_lock_status = lr.status
        if not lr.directional_allowed or lr.locked_dir is None:
            w_dir = np.zeros((H, W), np.float32)
        else:
            w_dir = _smoothstep(0.15, 0.75, np.maximum(np.sum(normal_map * lr.locked_dir.reshape(1, 1, 3), axis=-1), 0.0))
    else:
        w_dir = np.ones((H, W), np.float32)

    y_lin = _ap1_luma(buf.data)
    y_base = fast_guided_filter_unclamped(np.log2(np.maximum(y_lin, 1e-4) + 1e-4).astype(np.float32), y_lin, 7, 1e-2)
    w_sh = (1.0 - _smoothstep(fill_shadow_low, fill_shadow_high, y_base)) * _smoothstep(fill_shadow_floor, fill_shadow_floor + 0.008, y_base)
    ev_raw = (np.clip(ev_key, -0.5, 0.6) * w_dir + np.clip(ev_fill, 0.0, 0.6) * w_sh).astype(np.float32)
    ev_cand = (zone_a * ev_raw).astype(np.float32)
    ev_final = ev_cand.copy()

    covered_feat = np.zeros((H, W), dtype=np.bool_)
    for sid in subject_ids:
        sub_mask = (inst_map == sid) & active_zone
        sub_feat = sub_mask & (feat_a > 0.0)
        if not np.any(sub_feat):
            continue
        pure_skin = (inst_map == sid) & (face_a >= 0.5) & (feat_a <= 0.05) & (~lock)
        if not np.any(pure_skin):
            raise UnsafeMaskOperationError(f"NO_ADJACENT_SKIN_REF_FOR_SUBJECT_{sid}")
        w_p = np.where(pure_skin, face_a, 0.0).astype(np.float32)
        ev_p = np.where(pure_skin, face_a * ev_raw, 0.0).astype(np.float32)
        num = cv2.GaussianBlur(ev_p * w_p, (0, 0), sigmaX=float(adj_skin_sigma_px))
        den = cv2.GaussianBlur(w_p, (0, 0), sigmaX=float(adj_skin_sigma_px))
        weak = sub_feat & (den < min_adj_skin_support)
        if np.any(weak):
            num = np.where(weak, cv2.GaussianBlur(ev_p * w_p, (0, 0), sigmaX=float(adj_skin_sigma_px * 2.5)), num)
            den = np.where(weak, cv2.GaussianBlur(w_p, (0, 0), sigmaX=float(adj_skin_sigma_px * 2.5)), den)
        if np.any(sub_feat & (den < min_adj_skin_support)):
            raise UnsafeMaskOperationError(f"INSUFFICIENT_SKIN_REF_SUPPORT_FOR_SUBJECT_{sid}")

        ev_ref = (num / np.maximum(den, 1e-8)).astype(np.float32)
        ev_sub = compute_exact_feature_cap_ev(ev_cand, ev_ref, feat_a, policy.eyes_lips_lighting_cap)
        ev_final = np.where(sub_mask, ev_sub, ev_final).astype(np.float32)
        covered_feat |= sub_feat

    # ناوردای ایمنی نهایی: هیچ پیکسل ویژگی بدون عبور از سقف باقی نماند
    if np.any(active_zone & (feat_a > 0.0) & (~covered_feat)):
        raise UnsafeMaskOperationError("UNCOVERED_FEATURE_PIXELS_ESCAPED_CAP")

    ev_final = np.where(lock, 0.0, ev_final).astype(np.float32)
    active = (~lock) & (np.abs(ev_final) > 1e-7)
    out_data = np.where(active[..., None], buf.data * np.power(2.0, ev_final, dtype=np.float32)[..., None], buf.data).astype(np.float32)

    elig = BufferEligibility.PRODUCTION_ELIGIBLE if require_production else BufferEligibility.DIAGNOSTIC_ONLY_NOT_FOR_PRODUCTION
    out_buf = buf.derive(
        out_data, ColorTransformKind.IN_PLACE_GRADE, f"KEY_FILL_V32P1_3(lock={light_lock_status})",
        execution_mode=ColorTransformExecutionMode.IN_PLACE_CORE, new_eligibility=elig,
    )
    return out_buf, {"light_lock_status": light_lock_status, "ev_map": ev_final, "snapshot": snap, "hc_cal": hc_cal}


@runtime_checkable
class OKLabAdapterProtocol(Protocol):
    def linear_rec709_to_oklab(self, rgb_lin: np.ndarray, spec: DisplaySpecV01) -> np.ndarray: ...
    def oklab_to_linear_rec709(self, oklab: np.ndarray, spec: DisplaySpecV01) -> np.ndarray: ...


def _resolve_production_oklab() -> OKLabAdapterProtocol:
    try:
        ch2 = importlib.import_module("mehtar_ch2_perceptual_science")
    except ImportError as exc:
        raise AdapterBindingError("NOT_ASSESSED: هسته رسمی فصل ۲ در محیط تولید نصب نیست.") from exc
    if getattr(ch2, "__name__", None) != "mehtar_ch2_perceptual_science" or not all(
        hasattr(ch2, n) for n in ("DisplayImageState", "linear_state_to_oklab", "oklab_to_linear_rgb")
    ):
        raise AdapterBindingError("ماژول فصل ۲ با قرارداد رسمی منطبق نیست.")

    class _ProdCh2:
        def linear_rec709_to_oklab(self, rgb_lin: np.ndarray, spec: DisplaySpecV01) -> np.ndarray:
            return ch2.linear_state_to_oklab(ch2.DisplayImageState(rgb=rgb_lin, transfer_state="display_linear_rec709"))
        def oklab_to_linear_rec709(self, oklab: np.ndarray, spec: DisplaySpecV01) -> np.ndarray:
            return ch2.oklab_to_linear_rgb(oklab)
    return _ProdCh2()


def _execute_retouch_core(buf: ColorBuffer,
                          frame_masks: SemanticFrameMasks,
                          trust_anchor: TrustAnchor,
                          thresholds: CalibratedMaskThresholds,
                          require_production: bool,
                          adapter: OKLabAdapterProtocol,
                          evenness_strength: float,
                          guide_radius: int,
                          guide_eps: float,
                          policy: ProtectionPolicy) -> Tuple[ColorBuffer, Dict[str, object]]:
    _, _, hc_cal = _validate_color_buffer_internal(
        buf, BufferColorSpace.REC709_D65, BufferDomain.DISPLAY_LINEAR, trust_anchor,
        require_production_eligible=require_production,
        require_calibrated_auditor=require_production,
        require_real_color_transforms=require_production,
    )
    if not np.isfinite(evenness_strength) or not (0.0 <= evenness_strength <= 0.65) or guide_radius < 1 or guide_eps <= 0.0:
        raise ContractValidationError("پارامترهای روتوش نامعتبرند.")
    snap = _resolve_protection_internal(
        buf, frame_masks, policy, OperationType.SKIN_RETOUCH, trust_anchor, thresholds,
        require_calibrated_models=require_production,
    )
    face_a, lock = snap.alpha_snapshots["face_skin"], snap.binary_lock_mask
    soft_w = np.where(lock, 0.0, face_a).astype(np.float32)
    elig = BufferEligibility.PRODUCTION_ELIGIBLE if require_production else BufferEligibility.DIAGNOSTIC_ONLY_NOT_FOR_PRODUCTION

    if evenness_strength <= 1e-6 or not np.any(soft_w > 1e-6):
        return buf.derive(buf.data.copy(), ColorTransformKind.IN_PLACE_GRADE, "SKIN_RETOUCH_NOOP", new_eligibility=elig), {"snapshot": snap}

    assert buf.display_spec is not None
    lab = adapter.linear_rec709_to_oklab(buf.data, buf.display_spec)
    L, a_ch, b_ch = lab[..., 0], lab[..., 1], lab[..., 2]
    a_base = fast_guided_filter_unclamped(L, a_ch, guide_radius, guide_eps)
    b_base = fast_guided_filter_unclamped(L, b_ch, guide_radius, guide_eps)
    a_sm = fast_guided_filter_unclamped(L, a_base, guide_radius * 2, guide_eps * 4.0)
    b_sm = fast_guided_filter_unclamped(L, b_base, guide_radius * 2, guide_eps * 4.0)
    eff = (float(evenness_strength) * soft_w).astype(np.float32)
    rgb_raw = adapter.oklab_to_linear_rec709(
        np.stack([L, (1.0 - eff) * a_base + eff * a_sm + (a_ch - a_base),
                  (1.0 - eff) * b_base + eff * b_sm + (b_ch - b_base)], axis=-1).astype(np.float32),
        buf.display_spec,
    )
    out_raw = np.where(((~lock) & (eff > 1e-6))[..., None], rgb_raw, buf.data).astype(np.float32)
    out_buf = buf.derive(out_raw, ColorTransformKind.IN_PLACE_GRADE, f"SKIN_RETOUCH_V32P1_3", new_eligibility=elig)
    return out_buf, {"snapshot": snap, "hc_cal": hc_cal}


# ==============================================================================
# ۶. API قفل‌شده تولید (بدون trust_anchor، بدون پرچم‌های دورزننده و بدون آداپتور تستی)
# ==============================================================================
def import_human_verified_mask_prod(record: HumanReviewRecord, alpha: np.ndarray, buf: ColorBuffer) -> SemanticMask:
    anchor = _ProductionTrustStore.get_production_anchor()
    _validate_color_buffer_internal(buf, buf.color_space, buf.domain, anchor, True, True, True)
    a_f32 = np.ascontiguousarray(alpha, dtype=np.float32)
    m = SemanticMask(
        buf.source_id, buf.frame_id, buf.timestamp, record.class_name, a_f32,
        np.ones(a_f32.shape, np.float32), 1.0, MaskProvenance.HUMAN_VERIFIED,
        record.presence_status, human_review_record=record,
    )
    verify_mask_authenticity_against_buffer(m, buf, anchor, DEFAULT_UNCL_THRESHOLDS, require_calibrated_models=True)
    return m


def apply_local_key_and_fill_prod(buf: ColorBuffer,
                                  frame_masks: SemanticFrameMasks,
                                  calibrated_thresholds: CalibratedMaskThresholds,
                                  ev_key: float = 0.0,
                                  ev_fill: float = 0.0,
                                  subject_instance_map: Optional[np.ndarray] = None,
                                  normal_map: Optional[np.ndarray] = None,
                                  scene_light_dir: Optional[np.ndarray] = None,
                                  scene_light_confidence: float = 0.0,
                                  virtual_key_dir: Optional[np.ndarray] = None) -> Tuple[ColorBuffer, Dict[str, object]]:
    """API قفل‌شده تولید: هیچ پرچم دورزننده یا trust_anchor دلخواه نمی‌پذیرد."""
    anchor = _ProductionTrustStore.get_production_anchor()
    return _execute_key_fill_core(
        buf, frame_masks, anchor, calibrated_thresholds, require_production=True,
        ev_key=ev_key, ev_fill=ev_fill, subject_instance_map=subject_instance_map,
        normal_map=normal_map, scene_light_dir=scene_light_dir,
        scene_light_confidence=scene_light_confidence, virtual_key_dir=virtual_key_dir,
        policy=PRODUCTION_POLICIES[OperationType.LIGHTING_LOCAL],
        fill_shadow_floor=0.004, fill_shadow_low=0.02, fill_shadow_high=0.16,
        adj_skin_sigma_px=9.0, min_adj_skin_support=1e-3,
    )


def apply_skin_chroma_retouch_prod(buf: ColorBuffer,
                                   frame_masks: SemanticFrameMasks,
                                   calibrated_thresholds: CalibratedMaskThresholds,
                                   evenness_strength: float = 0.30,
                                   guide_radius: int = 9,
                                   guide_eps: float = 2e-3) -> Tuple[ColorBuffer, Dict[str, object]]:
    """API قفل‌شده تولید روتوش: فقط هسته رسمی فصل ۲، سیاست ثابت SKIN_RETOUCH و لنگر استقرار."""
    anchor = _ProductionTrustStore.get_production_anchor()
    adapter = _resolve_production_oklab()
    return _execute_retouch_core(
        buf, frame_masks, anchor, calibrated_thresholds, require_production=True,
        adapter=adapter, evenness_strength=evenness_strength,
        guide_radius=guide_radius, guide_eps=guide_eps,
        policy=PRODUCTION_POLICIES[OperationType.SKIN_RETOUCH],
    )


# ==============================================================================
# ۷. مسیر کاملاً جداگانه تشخیصی/تستی (خروجی همیشه DIAGNOSTIC_ONLY_NOT_FOR_PRODUCTION)
# ==============================================================================
@dataclass(frozen=True)
class DiagnosticContext:
    trust_anchor: TrustAnchor
    thresholds: CalibratedMaskThresholds = DEFAULT_UNCL_THRESHOLDS
    test_oklab_adapter: Optional[OKLabAdapterProtocol] = None


def apply_local_key_and_fill_diagnostic(buf: ColorBuffer,
                                        frame_masks: SemanticFrameMasks,
                                        ctx: DiagnosticContext,
                                        ev_key: float = 0.0,
                                        ev_fill: float = 0.0,
                                        subject_instance_map: Optional[np.ndarray] = None,
                                        normal_map: Optional[np.ndarray] = None,
                                        scene_light_dir: Optional[np.ndarray] = None,
                                        scene_light_confidence: float = 0.0,
                                        virtual_key_dir: Optional[np.ndarray] = None,
                                        policy: Optional[ProtectionPolicy] = None) -> Tuple[ColorBuffer, Dict[str, object]]:
    pol = PRODUCTION_POLICIES[OperationType.LIGHTING_LOCAL] if policy is None else policy
    return _execute_key_fill_core(
        buf, frame_masks, ctx.trust_anchor, ctx.thresholds, require_production=False,
        ev_key=ev_key, ev_fill=ev_fill, subject_instance_map=subject_instance_map,
        normal_map=normal_map, scene_light_dir=scene_light_dir,
        scene_light_confidence=scene_light_confidence, virtual_key_dir=virtual_key_dir,
        policy=pol, fill_shadow_floor=0.004, fill_shadow_low=0.02, fill_shadow_high=0.16,
        adj_skin_sigma_px=9.0, min_adj_skin_support=1e-3,
    )


def apply_skin_chroma_retouch_diagnostic(buf: ColorBuffer,
                                         frame_masks: SemanticFrameMasks,
                                         ctx: DiagnosticContext,
                                         evenness_strength: float = 0.30,
                                         guide_radius: int = 9,
                                         guide_eps: float = 2e-3,
                                         policy: Optional[ProtectionPolicy] = None) -> Tuple[ColorBuffer, Dict[str, object]]:
    if ctx.test_oklab_adapter is None or not isinstance(ctx.test_oklab_adapter, OKLabAdapterProtocol):
        raise AdapterBindingError("در حالت تشخیصی باید test_oklab_adapter معتبر در DiagnosticContext ثبت شود.")
    pol = PRODUCTION_POLICIES[OperationType.SKIN_RETOUCH] if policy is None else policy
    return _execute_retouch_core(
        buf, frame_masks, ctx.trust_anchor, ctx.thresholds, require_production=False,
        adapter=ctx.test_oklab_adapter, evenness_strength=evenness_strength,
        guide_radius=guide_radius, guide_eps=guide_eps, policy=pol,
    )
