"""MEHTAR Creative Color Intelligence Core — v0.1.0 (Phase 0, Chapters 1 & 2)."""

from .core.buffer import (
    ENGINE_NAME,
    ENGINE_VERSION,
    ColorBuffer,
    EncodingRange,
    FrameTiming,
    HighlightClass,
    OperationRecord,
    PipelinePath,
    PreClampStats,
    ProfileCategory,
    ProtectionState,
    SceneDisplayState,
    TransformFlags,
    ValidationStatus,
    WhiteBalanceMode,
    compute_pre_clamp_stats,
    make_buffer,
)

__version__ = ENGINE_VERSION
__all__ = [
    "ENGINE_NAME",
    "ENGINE_VERSION",
    "ColorBuffer",
    "EncodingRange",
    "FrameTiming",
    "HighlightClass",
    "OperationRecord",
    "PipelinePath",
    "PreClampStats",
    "ProfileCategory",
    "ProtectionState",
    "SceneDisplayState",
    "TransformFlags",
    "ValidationStatus",
    "WhiteBalanceMode",
    "compute_pre_clamp_stats",
    "make_buffer",
]
