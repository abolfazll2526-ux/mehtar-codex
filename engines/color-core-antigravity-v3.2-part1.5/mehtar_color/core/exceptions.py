"""Custom exceptions enforcing fail-closed color science invariants."""

from __future__ import annotations


class MehtarColorError(Exception):
    """Base exception for MEHTAR Creative Color Intelligence Core."""


class UnknownProfileTransformBlockedError(MehtarColorError):
    """Raised when a destructive color transform is attempted on an UNKNOWN profile."""


class DoubleTransformError(MehtarColorError):
    """Raised when IDT, ODT, linearization, or RGC would be applied twice."""


class InvalidColorSpaceStateError(MehtarColorError):
    """Raised when an operation runs in the wrong scene/display or transfer state."""


class AggressiveInverseODTBlockedError(MehtarColorError):
    """Raised when an aggressive Inverse ODT is attempted on compressed SDR input."""


class ProtectionBlockedError(MehtarColorError):
    """Raised when ProtectionBundle has UNKNOWN status or invalid masks for an affected area."""


class InvalidMaskError(MehtarColorError):
    """Raised when a protection or operator mask fails shape, range, NaN, or provenance validation."""


class HighlightReconstructionBlockedError(MehtarColorError):
    """Raised when highlight reconstruction lacks valid linear/sensor model evidence."""


class NumericalPipelineError(MehtarColorError):
    """Raised when FFmpeg, zscale, OCIO, or raw numeric conversion fails validation."""


class OCIOConfigError(MehtarColorError):
    """Raised when OCIO configuration or colorspace identifier cannot be validated."""


class InputIntegrityError(MehtarColorError):
    """Raised when input integrity or read-only guarantees are violated."""
