"""Core enums, metadata records, and explicit ColorBuffer contract."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from enum import Enum
from fractions import Fraction
from typing import Any, Mapping, Sequence
import copy
import numpy as np

from .exceptions import DoubleTransformError, InvalidColorSpaceStateError

ENGINE_NAME = "MEHTAR Creative Color Intelligence Core"
ENGINE_VERSION = "1.1.0"


class ValidationStatus(str, Enum):
    EXECUTED_PASS = "EXECUTED_PASS"
    EXECUTED_FAIL = "EXECUTED_FAIL"
    UNTESTED = "UNTESTED"
    NOT_ASSESSED = "NOT_ASSESSED"


class ProfileCategory(str, Enum):
    LOG = "LOG"
    RAW = "RAW"
    HLG = "HLG"
    SDR = "SDR"
    SCENE_LINEAR = "SCENE_LINEAR"
    UNKNOWN = "UNKNOWN"


class PipelinePath(str, Enum):
    SCENE_REFERRED = "SCENE_REFERRED"
    SAFE_SDR = "SAFE_SDR"
    BLOCKED_UNKNOWN = "BLOCKED_UNKNOWN"


class SceneDisplayState(str, Enum):
    SCENE_REFERRED = "SCENE_REFERRED"
    DISPLAY_REFERRED = "DISPLAY_REFERRED"
    PERCEPTUAL = "PERCEPTUAL"
    UNKNOWN = "UNKNOWN"


class EncodingRange(str, Enum):
    FULL = "full"
    LIMITED = "limited"
    SCENE_UNBOUNDED = "scene_unbounded"
    DISPLAY_0_1 = "display_0_1"
    RAW_CODE = "raw_code"
    UNKNOWN = "unknown"


class ProtectionState(str, Enum):
    VERIFIED_PRESENT = "VERIFIED_PRESENT"
    VERIFIED_ABSENT = "VERIFIED_ABSENT"
    UNKNOWN = "UNKNOWN"


class WhiteBalanceMode(str, Enum):
    PRESERVE_MIDGRAY_LUMINANCE = "preserve_midgray_luminance"
    PRESERVE_FRAME_MEAN = "preserve_frame_mean"
    RAW_GAIN = "raw_gain"


class HighlightClass(str, Enum):
    NORMAL = "NORMAL"
    SUPER_WHITE = "SUPER_WHITE"
    DISPLAY_CLIP = "DISPLAY_CLIP"
    PROBABLE_CHANNEL_CLIP = "PROBABLE_CHANNEL_CLIP"
    HARD_CLIP = "HARD_CLIP"


@dataclass(frozen=True)
class PreClampStats:
    """Explicit numerical statistics captured before any optional clamping."""

    min_per_channel: tuple[float, float, float]
    max_per_channel: tuple[float, float, float]
    global_min: float
    global_max: float
    count_negative: int
    count_gt_1: int
    count_non_finite: int
    p01: float
    p50: float
    p99: float
    clamped: bool = False
    clamp_min: float | None = None
    clamp_max: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_per_channel": list(self.min_per_channel),
            "max_per_channel": list(self.max_per_channel),
            "global_min": self.global_min,
            "global_max": self.global_max,
            "count_negative": self.count_negative,
            "count_gt_1": self.count_gt_1,
            "count_non_finite": self.count_non_finite,
            "p01": self.p01,
            "p50": self.p50,
            "p99": self.p99,
            "clamped": self.clamped,
            "clamp_min": self.clamp_min,
            "clamp_max": self.clamp_max,
        }


def compute_pre_clamp_stats(
    arr: np.ndarray,
    *,
    clamped: bool = False,
    clamp_min: float | None = None,
    clamp_max: float | None = None,
    exact_percentiles: bool = False,
) -> PreClampStats:
    """Compute pre-clamp numeric diagnostics without unnecessary float64 full-frame copies."""
    a = arr if isinstance(arr, np.ndarray) and arr.dtype in (np.float32, np.float64) else np.asarray(arr, dtype=np.float32)
    non_finite_mask = ~np.isfinite(a)
    count_non_finite = int(np.count_nonzero(non_finite_mask))

    if count_non_finite == a.size:
        return PreClampStats(
            min_per_channel=(float("nan"), float("nan"), float("nan")),
            max_per_channel=(float("nan"), float("nan"), float("nan")),
            global_min=float("nan"),
            global_max=float("nan"),
            count_negative=0,
            count_gt_1=0,
            count_non_finite=count_non_finite,
            p01=float("nan"),
            p50=float("nan"),
            p99=float("nan"),
            clamped=clamped,
            clamp_min=clamp_min,
            clamp_max=clamp_max,
        )

    if count_non_finite == 0:
        if a.ndim == 3 and a.shape[2] >= 3:
            ch_mins = (float(np.min(a[..., 0])), float(np.min(a[..., 1])), float(np.min(a[..., 2])))
            ch_maxs = (float(np.max(a[..., 0])), float(np.max(a[..., 1])), float(np.max(a[..., 2])))
            gmin, gmax = min(ch_mins), max(ch_maxs)
        else:
            gmin, gmax = float(np.min(a)), float(np.max(a))
            ch_mins = (gmin, gmin, gmin)
            ch_maxs = (gmax, gmax, gmax)
        count_neg = int(np.count_nonzero(a < 0.0))
        count_gt1 = int(np.count_nonzero(a > 1.0))
        flat = a.ravel()
    else:
        ch_mins_l, ch_maxs_l = [], []
        if a.ndim == 3 and a.shape[2] >= 3:
            for c in range(3):
                cv = a[..., c]
                fv = cv[np.isfinite(cv)]
                ch_mins_l.append(float(np.min(fv)) if fv.size else float("nan"))
                ch_maxs_l.append(float(np.max(fv)) if fv.size else float("nan"))
            ch_mins = (ch_mins_l[0], ch_mins_l[1], ch_mins_l[2])
            ch_maxs = (ch_maxs_l[0], ch_maxs_l[1], ch_maxs_l[2])
        else:
            fv = a[~non_finite_mask]
            g = (float(np.min(fv)), float(np.max(fv)))
            ch_mins = (g[0], g[0], g[0])
            ch_maxs = (g[1], g[1], g[1])
        flat = a[~non_finite_mask]
        gmin, gmax = float(np.min(flat)), float(np.max(flat))
        count_neg = int(np.count_nonzero(flat < 0.0))
        count_gt1 = int(np.count_nonzero(flat > 1.0))

    # Avoid sorting 6M floats on every frame when exact_percentiles is False
    if not exact_percentiles and flat.size > 262_144:
        stride = max(1, flat.size // 65_536)
        p_src = flat[::stride]
    else:
        p_src = flat
    p01, p50, p99 = (float(x) for x in np.percentile(p_src, [1, 50, 99]))
    return PreClampStats(
        min_per_channel=ch_mins,
        max_per_channel=ch_maxs,
        global_min=gmin,
        global_max=gmax,
        count_negative=count_neg,
        count_gt_1=count_gt1,
        count_non_finite=count_non_finite,
        p01=p01,
        p50=p50,
        p99=p99,
        clamped=clamped,
        clamp_min=clamp_min,
        clamp_max=clamp_max,
    )


@dataclass(frozen=True)
class OperationRecord:
    """Single immutable audit entry in a ColorBuffer's provenance chain."""

    step_index: int
    op_name: str
    transform_version: str
    parameters: dict[str, Any]
    input_state: str
    output_state: str
    pre_clamp_stats: PreClampStats | None = None
    notes: list[str] = field(default_factory=list)
    timestamp_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "op_name": self.op_name,
            "transform_version": self.transform_version,
            "parameters": copy.deepcopy(self.parameters),
            "input_state": self.input_state,
            "output_state": self.output_state,
            "pre_clamp_stats": self.pre_clamp_stats.to_dict() if self.pre_clamp_stats else None,
            "notes": list(self.notes),
            "timestamp_utc": self.timestamp_utc,
        }


@dataclass(frozen=True)
class TransformFlags:
    """State guards preventing duplicate IDT, ODT, linearization, RGC, or black-offset scaling."""

    idt_applied: bool = False
    odt_applied: bool = False
    linearized: bool = False
    rgc_applied: bool = False
    rgc_mode: str | None = None
    black_offset_normalized: bool = False
    inverse_odt_applied: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "idt_applied": self.idt_applied,
            "odt_applied": self.odt_applied,
            "linearized": self.linearized,
            "rgc_applied": self.rgc_applied,
            "rgc_mode": self.rgc_mode,
            "black_offset_normalized": self.black_offset_normalized,
            "inverse_odt_applied": self.inverse_odt_applied,
        }


@dataclass(frozen=True)
class FrameTiming:
    """Preserved frame identity and timing metadata."""

    source_path: str
    source_sha256: str | None
    frame_index: int
    pts: int | None
    pts_time_sec: float | None
    time_base: str | None
    fps: str | None  # Exact rational string like "24000/1001"
    width: int
    height: int

    @property
    def fps_float(self) -> float | None:
        if not self.fps:
            return None
        try:
            return float(Fraction(self.fps))
        except (ValueError, ZeroDivisionError):
            return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_path": self.source_path,
            "source_sha256": self.source_sha256,
            "frame_index": self.frame_index,
            "pts": self.pts,
            "pts_time_sec": self.pts_time_sec,
            "time_base": self.time_base,
            "fps": self.fps,
            "fps_float": self.fps_float,
            "width": self.width,
            "height": self.height,
        }


@dataclass(frozen=True)
class ColorBuffer:
    """Explicit self-describing image buffer with full color state & operation provenance."""

    data: np.ndarray
    color_space: str
    primaries: str
    transfer_function: str
    encoding_range: EncodingRange
    bit_depth: str
    scene_display_state: SceneDisplayState
    transform_version: str
    timing: FrameTiming
    flags: TransformFlags = field(default_factory=TransformFlags)
    operation_history: tuple[OperationRecord, ...] = field(default_factory=tuple)
    profile_category: ProfileCategory = ProfileCategory.UNKNOWN
    pipeline_path: PipelinePath = PipelinePath.BLOCKED_UNKNOWN
    raw_encoding_ceiling: float | None = None
    metadata_extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.data, np.ndarray):
            raise TypeError("ColorBuffer.data must be a numpy.ndarray")
        if self.data.ndim != 3 or self.data.shape[2] != 3:
            raise ValueError(f"ColorBuffer.data must have shape (H, W, 3), got {self.data.shape}")
        h, w, _ = self.data.shape
        if self.timing.height != h or self.timing.width != w:
            raise ValueError(
                f"ColorBuffer shape {(w, h)} does not match FrameTiming {(self.timing.width, self.timing.height)}"
            )
        # Keep buffer array read-only at object level to preserve provenance immutability
        arr = self.data
        if arr.flags.writeable:
            arr = arr.copy()
            arr.setflags(write=False)
            object.__setattr__(self, "data", arr)

    def state_summary(self) -> str:
        return (
            f"{self.color_space} | primaries={self.primaries} | tf={self.transfer_function} "
            f"| range={self.encoding_range.value} | depth={self.bit_depth} "
            f"| state={self.scene_display_state.value}"
        )

    def assert_not_double_idt(self) -> None:
        if self.flags.idt_applied:
            raise DoubleTransformError("IDT has already been applied to this ColorBuffer.")

    def assert_not_double_odt(self) -> None:
        if self.flags.odt_applied:
            raise DoubleTransformError("ODT / Output Transform has already been applied to this ColorBuffer.")

    def assert_not_double_linearized(self) -> None:
        if self.flags.linearized or self.transfer_function.lower() == "linear":
            raise DoubleTransformError(
                f"Buffer is already linearized (linearized={self.flags.linearized}, tf={self.transfer_function})."
            )

    def assert_not_double_rgc(self) -> None:
        if self.flags.rgc_applied:
            raise DoubleTransformError(
                f"Reference Gamut Compression (mode={self.flags.rgc_mode}) has already been applied."
            )

    def assert_scene_linear(self, op_name: str) -> None:
        if self.scene_display_state != SceneDisplayState.SCENE_REFERRED:
            raise InvalidColorSpaceStateError(
                f"{op_name} requires SCENE_REFERRED state, got {self.scene_display_state.value}."
            )
        if self.transfer_function.lower() != "linear":
            raise InvalidColorSpaceStateError(
                f"{op_name} requires linear transfer function, got {self.transfer_function}."
            )

    def assert_display_referred(self, op_name: str) -> None:
        if self.scene_display_state != SceneDisplayState.DISPLAY_REFERRED:
            raise InvalidColorSpaceStateError(
                f"{op_name} requires DISPLAY_REFERRED state, got {self.scene_display_state.value}. "
                "Aesthetic/perceptual analysis must NOT run directly on raw scene-linear data."
            )

    def derive(
        self,
        *,
        data: np.ndarray,
        op_name: str,
        parameters: dict[str, Any],
        transform_version: str | None = None,
        color_space: str | None = None,
        primaries: str | None = None,
        transfer_function: str | None = None,
        encoding_range: EncodingRange | None = None,
        bit_depth: str | None = None,
        scene_display_state: SceneDisplayState | None = None,
        flags: TransformFlags | None = None,
        profile_category: ProfileCategory | None = None,
        pipeline_path: PipelinePath | None = None,
        raw_encoding_ceiling: float | None = None,
        pre_clamp_stats: PreClampStats | None = None,
        notes: Sequence[str] = (),
        metadata_extra: Mapping[str, Any] | None = None,
        copy_data: bool = True,
        compute_stats: bool = True,
    ) -> "ColorBuffer":
        tv = transform_version or self.transform_version
        new_cs = color_space or self.color_space
        new_prim = primaries or self.primaries
        new_tf = transfer_function or self.transfer_function
        new_range = encoding_range or self.encoding_range
        new_depth = bit_depth or self.bit_depth
        new_sds = scene_display_state or self.scene_display_state
        new_flags = flags or self.flags
        new_pc = profile_category or self.profile_category
        new_pp = pipeline_path or self.pipeline_path
        new_ceil = self.raw_encoding_ceiling if raw_encoding_ceiling is None else raw_encoding_ceiling
        new_meta = dict(self.metadata_extra)
        if metadata_extra:
            new_meta.update(metadata_extra)

        if copy_data or (isinstance(data, np.ndarray) and data.flags.writeable):
            arr_ro = np.array(data, copy=copy_data)
        else:
            arr_ro = data
        if arr_ro.flags.writeable:
            arr_ro.setflags(write=False)

        if pre_clamp_stats is not None:
            stats = pre_clamp_stats
        elif compute_stats:
            stats = compute_pre_clamp_stats(arr_ro)
        else:
            stats = None
        out_state = (
            f"{new_cs} | primaries={new_prim} | tf={new_tf} "
            f"| range={new_range.value} | depth={new_depth} | state={new_sds.value}"
        )
        rec = OperationRecord(
            step_index=len(self.operation_history),
            op_name=op_name,
            transform_version=tv,
            parameters=copy.deepcopy(parameters),
            input_state=self.state_summary(),
            output_state=out_state,
            pre_clamp_stats=stats,
            notes=list(notes),
        )
        return ColorBuffer(
            data=arr_ro,
            color_space=new_cs,
            primaries=new_prim,
            transfer_function=new_tf,
            encoding_range=new_range,
            bit_depth=new_depth,
            scene_display_state=new_sds,
            transform_version=tv,
            timing=self.timing,
            flags=new_flags,
            operation_history=self.operation_history + (rec,),
            profile_category=new_pc,
            pipeline_path=new_pp,
            raw_encoding_ceiling=new_ceil,
            metadata_extra=new_meta,
        )

    def metadata_dict(self) -> dict[str, Any]:
        return {
            "engine": ENGINE_NAME,
            "engine_version": ENGINE_VERSION,
            "color_space": self.color_space,
            "primaries": self.primaries,
            "transfer_function": self.transfer_function,
            "encoding_range": self.encoding_range.value,
            "bit_depth": self.bit_depth,
            "scene_display_state": self.scene_display_state.value,
            "transform_version": self.transform_version,
            "profile_category": self.profile_category.value,
            "pipeline_path": self.pipeline_path.value,
            "raw_encoding_ceiling": self.raw_encoding_ceiling,
            "flags": self.flags.to_dict(),
            "timing": self.timing.to_dict(),
            "operation_history": [r.to_dict() for r in self.operation_history],
            "metadata_extra": copy.deepcopy(dict(self.metadata_extra)),
        }


def make_buffer(
    data: np.ndarray,
    *,
    color_space: str,
    primaries: str,
    transfer_function: str,
    encoding_range: EncodingRange,
    scene_display_state: SceneDisplayState,
    transform_version: str = f"mehtar_v{ENGINE_VERSION}",
    bit_depth: str | None = None,
    source_path: str = "<synthetic>",
    source_sha256: str | None = None,
    frame_index: int = 0,
    pts: int | None = None,
    pts_time_sec: float | None = None,
    time_base: str | None = None,
    fps: str | None = None,
    flags: TransformFlags | None = None,
    profile_category: ProfileCategory = ProfileCategory.UNKNOWN,
    pipeline_path: PipelinePath = PipelinePath.BLOCKED_UNKNOWN,
    raw_encoding_ceiling: float | None = None,
    metadata_extra: Mapping[str, Any] | None = None,
) -> ColorBuffer:
    """Convenience constructor that derives shape/bit-depth cleanly."""
    arr = np.asarray(data)
    h, w, _ = arr.shape
    inferred_depth = bit_depth or {
        np.dtype("float32"): "32f",
        np.dtype("float64"): "64f",
        np.dtype("uint16"): "16",
        np.dtype("uint8"): "8",
    }.get(arr.dtype, str(arr.dtype))
    timing = FrameTiming(
        source_path=source_path,
        source_sha256=source_sha256,
        frame_index=frame_index,
        pts=pts if pts is not None else frame_index,
        pts_time_sec=pts_time_sec,
        time_base=time_base,
        fps=fps,
        width=w,
        height=h,
    )
    return ColorBuffer(
        data=arr,
        color_space=color_space,
        primaries=primaries,
        transfer_function=transfer_function,
        encoding_range=encoding_range,
        bit_depth=inferred_depth,
        scene_display_state=scene_display_state,
        transform_version=transform_version,
        timing=timing,
        flags=flags or TransformFlags(),
        profile_category=profile_category,
        pipeline_path=pipeline_path,
        raw_encoding_ceiling=raw_encoding_ceiling,
        metadata_extra=dict(metadata_extra or {}),
    )
