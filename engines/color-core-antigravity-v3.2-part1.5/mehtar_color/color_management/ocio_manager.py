"""OpenColorIO-backed Color Management, linear exposure, WB modes, Output Transform, and brand graphic compositing."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any
import numpy as np
import PyOpenColorIO as ocio

from ..core.buffer import (
    ColorBuffer,
    EncodingRange,
    ENGINE_VERSION,
    PipelinePath,
    ProfileCategory,
    SceneDisplayState,
    WhiteBalanceMode,
    compute_pre_clamp_stats,
)
from ..core.exceptions import (
    InvalidColorSpaceStateError,
    OCIOConfigError,
    UnknownProfileTransformBlockedError,
)
from .curves import srgb_oetf

DEFAULT_ACES_13_CONFIG_URI = "studio-config-v2.2.0_aces-v1.3_ocio-v2.4"

# AP1 (ACEScg) relative luminance weights (Y row of NPM_AP1 from SMPTE RP 177:1993)
# Derived from exact chromaticities in rgc.py so they remain strictly consistent.
from .rgc import NPM_AP1

ACESCG_LUMA_WEIGHTS = NPM_AP1[1, :].copy()  # ~[0.27222872, 0.67408177, 0.05368952]
MIDDLE_GRAY_REFERENCE = 0.18  # Reference exposure gray (NOT a fixed skin-tone brightness target!)


@dataclass(frozen=True)
class OCIOConfigInfo:
    config_uri: str
    ocio_library_version: str
    config_major_version: int
    config_minor_version: int
    description_head: str
    available_colorspaces: tuple[str, ...]
    available_displays: tuple[str, ...]
    available_looks: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_uri": self.config_uri,
            "ocio_library_version": self.ocio_library_version,
            "config_major_version": self.config_major_version,
            "config_minor_version": self.config_minor_version,
            "description_head": self.description_head,
            "colorspace_count": len(self.available_colorspaces),
            "available_displays": list(self.available_displays),
            "available_looks": list(self.available_looks),
        }


class OCIOManager:
    """Validated OpenColorIO v2 manager with version- and condition-keyed CPUProcessor cache."""

    def __init__(
        self,
        config_uri: str = DEFAULT_ACES_13_CONFIG_URI,
        *,
        enable_cache: bool = True,
    ) -> None:
        try:
            if config_uri.endswith((".ocio", ".ocioz")):
                self.config = ocio.Config.CreateFromFile(config_uri)
            else:
                self.config = ocio.Config.CreateFromBuiltinConfig(config_uri)
        except Exception as exc:
            raise OCIOConfigError(f"Failed to load OCIO config '{config_uri}': {exc}") from exc

        self.config_uri = config_uri
        self.ocio_version = ocio.GetVersion()
        self.config.validate()
        self.config_cache_id = self.config.getCacheID()
        self.enable_cache = bool(enable_cache)
        self._processor_cache: dict[tuple[Any, ...], ocio.CPUProcessor] = {}
        self._cache_hits = 0
        self._cache_misses = 0
        self._colorspace_cache: dict[str, str] = {}
        self.info = OCIOConfigInfo(
            config_uri=config_uri,
            ocio_library_version=self.ocio_version,
            config_major_version=self.config.getMajorVersion(),
            config_minor_version=self.config.getMinorVersion(),
            description_head=(self.config.getDescription() or "").splitlines()[0][:160],
            available_colorspaces=tuple(self.config.getColorSpaceNames()),
            available_displays=tuple(self.config.getDisplays()),
            available_looks=tuple(self.config.getLookNames()),
        )
        self.transform_version = (
            f"OCIO_{self.ocio_version}|{self.config_uri}"
            f"|cfg_v{self.info.config_major_version}.{self.info.config_minor_version}"
            f"|cid_{self.config_cache_id[:12]}|mehtar_v{ENGINE_VERSION}"
        )

    def cache_stats(self) -> dict[str, Any]:
        return {
            "enabled": self.enable_cache,
            "config_cache_id": self.config_cache_id,
            "cached_processors": len(self._processor_cache),
            "hits": self._cache_hits,
            "misses": self._cache_misses,
        }

    def clear_cache(self) -> None:
        self._processor_cache.clear()
        self._colorspace_cache.clear()
        self._cache_hits = 0
        self._cache_misses = 0

    def _base_cache_key(self, *parts: Any) -> tuple[Any, ...]:
        return (self.config_uri, self.ocio_version, self.config_cache_id, *parts)

    def resolve_colorspace(self, requested_name: str) -> str:
        """Validate colorspace name or alias directly against the loaded OCIO config."""
        if self.enable_cache and requested_name in self._colorspace_cache:
            return self._colorspace_cache[requested_name]
        cs = self.config.getColorSpace(requested_name)
        if cs is None:
            raise OCIOConfigError(
                f"ColorSpace '{requested_name}' not found in OCIO config '{self.config_uri}'. "
                f"Available sample: {list(self.info.available_colorspaces[:12])}"
            )
        real = cs.getName()
        if self.enable_cache:
            self._colorspace_cache[requested_name] = real
        return real

    def resolve_display_view(self, display: str, view: str) -> tuple[str, str]:
        displays = list(self.config.getDisplays())
        if display not in displays:
            raise OCIOConfigError(f"Display '{display}' not found. Available: {displays}")
        views = list(self.config.getViews(display))
        if view not in views:
            raise OCIOConfigError(f"View '{view}' not found for display '{display}'. Available: {views}")
        return display, view

    def resolve_look(self, look_name: str) -> str:
        look = self.config.getLook(look_name)
        if look is None:
            raise OCIOConfigError(
                f"Look '{look_name}' not found in config '{self.config_uri}'. Available: {list(self.info.available_looks)}"
            )
        return look.getName()

    def _get_cpu_processor(self, key: tuple[Any, ...], build_fn) -> ocio.CPUProcessor:
        if self.enable_cache and key in self._processor_cache:
            self._cache_hits += 1
            return self._processor_cache[key]
        self._cache_misses += 1
        cpu = build_fn().getDefaultCPUProcessor()
        if self.enable_cache:
            self._processor_cache[key] = cpu
        return cpu

    def _apply_cpu_processor(self, cpu: ocio.CPUProcessor, arr: np.ndarray) -> np.ndarray:
        work = np.array(arr, dtype=np.float32, order="C", copy=True)
        h, w, c = work.shape
        if c != 3:
            raise ValueError(f"Expected 3 channels, got {c}")
        img_desc = ocio.PackedImageDesc(work, w, h, 3)
        cpu.apply(img_desc)
        return work

    def convert_array(self, arr: np.ndarray, src_cs: str, dst_cs: str) -> tuple[np.ndarray, str, str]:
        src_real = self.resolve_colorspace(src_cs)
        dst_real = self.resolve_colorspace(dst_cs)
        if src_real == dst_real:
            # Avoid redundant identity transform & copy when source already matches destination!
            return np.array(arr, dtype=np.float32, copy=False), src_real, dst_real
        key = self._base_cache_key("cs_convert", src_real, dst_real, int(ocio.TRANSFORM_DIR_FORWARD))
        cpu = self._get_cpu_processor(key, lambda: self.config.getProcessor(src_real, dst_real))
        return self._apply_cpu_processor(cpu, arr), src_real, dst_real

    def apply_look_array(self, arr: np.ndarray, cs_name: str, look_name: str) -> tuple[np.ndarray, str, str]:
        cs_real = self.resolve_colorspace(cs_name)
        look_real = self.resolve_look(look_name)
        key = self._base_cache_key("look", cs_real, look_real, int(ocio.TRANSFORM_DIR_FORWARD))
        cpu = self._get_cpu_processor(
            key,
            lambda: self.config.getProcessor(
                ocio.LookTransform(src=cs_real, dst=cs_real, looks=look_real, direction=ocio.TRANSFORM_DIR_FORWARD)
            ),
        )
        return self._apply_cpu_processor(cpu, arr), cs_real, look_real

    def apply_display_view_array(
        self,
        arr: np.ndarray,
        src_cs: str,
        display: str,
        view: str,
        *,
        looks: str = "",
    ) -> tuple[np.ndarray, str, str, str]:
        src_real = self.resolve_colorspace(src_cs)
        disp_real, view_real = self.resolve_display_view(display, view)
        look_real = self.resolve_look(looks) if looks else ""
        key = self._base_cache_key("display_view", src_real, disp_real, view_real, look_real, int(ocio.TRANSFORM_DIR_FORWARD))

        def _build():
            if look_real:
                group = ocio.GroupTransform()
                group.appendTransform(
                    ocio.LookTransform(src=src_real, dst=src_real, looks=look_real, direction=ocio.TRANSFORM_DIR_FORWARD)
                )
                group.appendTransform(ocio.DisplayViewTransform(src=src_real, display=disp_real, view=view_real))
                return self.config.getProcessor(group)
            return self.config.getProcessor(src_real, disp_real, view_real, ocio.TRANSFORM_DIR_FORWARD)

        cpu = self._get_cpu_processor(key, _build)
        return self._apply_cpu_processor(cpu, arr), src_real, disp_real, view_real

    def _infer_primaries_tf(self, real_cs_name: str) -> tuple[str, str, SceneDisplayState, EncodingRange]:
        low = real_cs_name.lower()
        if real_cs_name == "ACES2065-1":
            return "AP0", "linear", SceneDisplayState.SCENE_REFERRED, EncodingRange.SCENE_UNBOUNDED
        if real_cs_name == "ACEScg":
            return "AP1", "linear", SceneDisplayState.SCENE_REFERRED, EncodingRange.SCENE_UNBOUNDED
        if real_cs_name == "ACEScct":
            return "AP1", "ACEScct", SceneDisplayState.SCENE_REFERRED, EncodingRange.FULL
        if real_cs_name == "ACEScc":
            return "AP1", "ACEScc", SceneDisplayState.SCENE_REFERRED, EncodingRange.FULL
        if "s-log3" in low and "cine" in low:
            return "S-Gamut3.Cine", "S-Log3", SceneDisplayState.SCENE_REFERRED, EncodingRange.FULL
        if "s-log3" in low:
            return "S-Gamut3", "S-Log3", SceneDisplayState.SCENE_REFERRED, EncodingRange.FULL
        if "linear rec.709" in low:
            return "BT.709", "linear", SceneDisplayState.SCENE_REFERRED, EncodingRange.SCENE_UNBOUNDED
        if "rec.1886 rec.709" in low:
            return "BT.709", "BT.1886_EOTF", SceneDisplayState.DISPLAY_REFERRED, EncodingRange.DISPLAY_0_1
        if "srgb - display" in low or "srgb encoded rec.709" in low:
            return "BT.709", "sRGB", SceneDisplayState.DISPLAY_REFERRED, EncodingRange.DISPLAY_0_1
        return real_cs_name, "OCIO_defined", SceneDisplayState.UNKNOWN, EncodingRange.UNKNOWN

    def apply_idt(
        self,
        buf: ColorBuffer,
        src_colorspace: str,
        target_space: str = "ACES2065-1",
        *,
        compute_stats: bool = True,
    ) -> ColorBuffer:
        """Apply validated OCIO Input Device Transform (IDT) into ACES2065-1 / ACEScg / ACEScct."""
        if buf.profile_category == ProfileCategory.UNKNOWN or buf.pipeline_path == PipelinePath.BLOCKED_UNKNOWN:
            raise UnknownProfileTransformBlockedError(
                "IDT blocked on UNKNOWN profile buffer. Audit and verify camera profile first."
            )
        buf.assert_not_double_idt()
        out, src_real, dst_real = self.convert_array(buf.data, src_colorspace, target_space)
        prim, tf, sds, erng = self._infer_primaries_tf(dst_real)
        new_flags = replace(
            buf.flags,
            idt_applied=True,
            linearized=(tf == "linear"),
        )
        return buf.derive(
            data=out,
            op_name="ocio_idt",
            parameters={
                "config_uri": self.config_uri,
                "config_cache_id": self.config_cache_id,
                "src_colorspace_validated": src_real,
                "dst_colorspace_validated": dst_real,
            },
            transform_version=self.transform_version,
            color_space=dst_real,
            primaries=prim,
            transfer_function=tf,
            encoding_range=erng,
            bit_depth="32f",
            scene_display_state=sds,
            flags=new_flags,
            pipeline_path=PipelinePath.SCENE_REFERRED,
            notes=[f"Validated OCIO colorspace IDs: '{src_real}' -> '{dst_real}'"],
            copy_data=False,
            compute_stats=compute_stats,
        )

    def convert_buffer(
        self,
        buf: ColorBuffer,
        dst_colorspace: str,
        *,
        compute_stats: bool = True,
    ) -> ColorBuffer:
        """Convert between validated OCIO working spaces (skips transform when src == dst)."""
        out, src_real, dst_real = self.convert_array(buf.data, buf.color_space, dst_colorspace)
        prim, tf, sds, erng = self._infer_primaries_tf(dst_real)
        new_flags = replace(buf.flags, linearized=(tf == "linear"))
        return buf.derive(
            data=out,
            op_name="ocio_colorspace_convert",
            parameters={
                "config_uri": self.config_uri,
                "config_cache_id": self.config_cache_id,
                "src_colorspace_validated": src_real,
                "dst_colorspace_validated": dst_real,
                "identity_skipped": src_real == dst_real,
            },
            transform_version=self.transform_version,
            color_space=dst_real,
            primaries=prim,
            transfer_function=tf,
            encoding_range=erng,
            bit_depth="32f",
            scene_display_state=sds if sds != SceneDisplayState.UNKNOWN else buf.scene_display_state,
            flags=new_flags,
            copy_data=False,
            compute_stats=compute_stats,
        )

    def apply_output_transform(
        self,
        buf: ColorBuffer,
        display: str = "Rec.1886 Rec.709 - Display",
        view: str = "ACES 1.0 - SDR Video",
        *,
        looks: str = "",
        clamp_display_0_1: bool = False,
        compute_stats: bool = True,
    ) -> ColorBuffer:
        """Apply validated OCIO Output Transform (Display/View) to produce display-referred SDR."""
        buf.assert_not_double_odt()
        if buf.scene_display_state != SceneDisplayState.SCENE_REFERRED:
            raise InvalidColorSpaceStateError(
                f"Output Transform requires SCENE_REFERRED buffer, got {buf.scene_display_state.value}."
            )
        if looks and buf.flags.rgc_applied:
            raise InvalidColorSpaceStateError(
                "Refusing to apply an OCIO Look during Output Transform when RGC is already applied."
            )
        out_raw, src_real, disp_real, view_real = self.apply_display_view_array(
            buf.data, buf.color_space, display, view, looks=looks
        )
        if clamp_display_0_1:
            recorded_stats = (
                compute_pre_clamp_stats(out_raw, clamped=True, clamp_min=0.0, clamp_max=1.0)
                if compute_stats
                else None
            )
            np.clip(out_raw, 0.0, 1.0, out=out_raw)
            out_final = out_raw
        else:
            recorded_stats = compute_pre_clamp_stats(out_raw, clamped=False) if compute_stats else None
            out_final = out_raw

        prim, tf, _, _ = self._infer_primaries_tf(disp_real)
        new_flags = replace(
            buf.flags,
            odt_applied=True,
            linearized=False,
            rgc_applied=buf.flags.rgc_applied or ("gamut compression" in looks.lower()),
            rgc_mode=buf.flags.rgc_mode or ("ocio_builtin_look" if "gamut compression" in looks.lower() else None),
        )
        return buf.derive(
            data=out_final,
            op_name="ocio_output_transform",
            parameters={
                "config_uri": self.config_uri,
                "config_cache_id": self.config_cache_id,
                "src_colorspace_validated": src_real,
                "display_validated": disp_real,
                "view_validated": view_real,
                "looks": looks or None,
                "clamped_display_0_1": clamp_display_0_1,
            },
            transform_version=self.transform_version,
            color_space=disp_real,
            primaries=prim,
            transfer_function=tf,
            encoding_range=EncodingRange.DISPLAY_0_1,
            bit_depth="32f",
            scene_display_state=SceneDisplayState.DISPLAY_REFERRED,
            flags=new_flags,
            pre_clamp_stats=recorded_stats,
            notes=[
                "Pre-clamp statistics preserved even if clamp_display_0_1=True.",
                "Display-referred brand graphics/logos should be composited AFTER this transform.",
            ],
            copy_data=False,
            compute_stats=compute_stats,
        )


def apply_linear_exposure(buf: ColorBuffer, ev: float) -> ColorBuffer:
    """Multiply scene-linear RGB strictly by 2 ** EV."""
    buf.assert_scene_linear("apply_linear_exposure")
    gain = float(2.0 ** ev)
    out = np.asarray(buf.data, dtype=np.float64) * gain
    return buf.derive(
        data=out.astype(np.float32),
        op_name="linear_exposure",
        parameters={
            "ev": float(ev),
            "multiplier_2_pow_ev": gain,
            "middle_gray_reference_note": (
                f"18% gray ({MIDDLE_GRAY_REFERENCE}) is an exposure neutral reference, "
                "NOT a fixed skin-tone brightness target."
            ),
        },
    )


def apply_white_balance(
    buf: ColorBuffer,
    gains_rgb: tuple[float, float, float],
    mode: WhiteBalanceMode,
    *,
    luma_weights: tuple[float, float, float] | None = None,
) -> ColorBuffer:
    """Apply linear scene-referred White Balance in one of three explicitly separated modes."""
    buf.assert_scene_linear("apply_white_balance")
    g = np.asarray(gains_rgb, dtype=np.float64)
    if np.any(g <= 0.0) or not np.all(np.isfinite(g)):
        raise ValueError(f"WB gains must be finite and > 0, got {gains_rgb}")

    if luma_weights is not None:
        w = np.asarray(luma_weights, dtype=np.float64)
    elif buf.primaries == "AP1" or "acescg" in buf.color_space.lower():
        w = ACESCG_LUMA_WEIGHTS
    elif buf.primaries == "BT.709":
        w = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)
    else:
        raise InvalidColorSpaceStateError(
            f"Specify explicit luma_weights for primaries '{buf.primaries}'."
        )
    w = w / np.sum(w)

    arr = np.asarray(buf.data, dtype=np.float64)
    if mode == WhiteBalanceMode.RAW_GAIN:
        eff_gain = g
        scale_factor = 1.0
    elif mode == WhiteBalanceMode.PRESERVE_MIDGRAY_LUMINANCE:
        gray_in = np.full(3, MIDDLE_GRAY_REFERENCE, dtype=np.float64)
        y_before = float(np.dot(gray_in, w))
        y_after = float(np.dot(gray_in * g, w))
        scale_factor = y_before / max(y_after, 1e-12)
        eff_gain = g * scale_factor
    elif mode == WhiteBalanceMode.PRESERVE_FRAME_MEAN:
        mean_rgb = np.mean(arr, axis=(0, 1))
        y_before = float(np.dot(mean_rgb, w))
        y_after = float(np.dot(mean_rgb * g, w))
        if abs(y_after) < 1e-12:
            raise ValueError("Cannot preserve frame mean luminance when weighted frame mean is zero.")
        scale_factor = y_before / y_after
        eff_gain = g * scale_factor
    else:
        raise ValueError(f"Unsupported WhiteBalanceMode: {mode}")

    out = arr * eff_gain[np.newaxis, np.newaxis, :]
    return buf.derive(
        data=out.astype(np.float32),
        op_name="white_balance",
        parameters={
            "mode": mode.value,
            "requested_gains_rgb": g.tolist(),
            "effective_gains_rgb": eff_gain.tolist(),
            "luminance_norm_scale": scale_factor,
            "luma_weights": w.tolist(),
            "middle_gray_reference": MIDDLE_GRAY_REFERENCE,
        },
        notes=[
            "18% gray is used solely as neutral reference luminance, NOT as a skin brightness target."
        ],
    )


def composite_brand_graphic_post_odt(
    display_buf: ColorBuffer,
    graphic_rgb_0_1: np.ndarray,
    alpha_mask_0_1: np.ndarray,
    *,
    graphic_transfer: str = "sRGB",
    target_display_transfer: str = "BT.1886_EOTF",
) -> ColorBuffer:
    """Composite logo/brand graphic AFTER the display transform with explicit color management.

    Converts graphic colors accurately from graphic_transfer (e.g. sRGB) into linear Rec.709
    and encodes into the target display transfer (e.g. BT.1886 gamma 2.4 or sRGB) so exact
    brand chromaticity is preserved and never distorted by RRT/ODT tone mapping.
    """
    display_buf.assert_display_referred("composite_brand_graphic_post_odt")
    if not display_buf.flags.odt_applied and display_buf.pipeline_path != PipelinePath.SAFE_SDR:
        raise InvalidColorSpaceStateError(
            "Brand graphic compositing requires post-ODT display-referred buffer or SAFE_SDR buffer."
        )

    bg = np.asarray(display_buf.data, dtype=np.float64)
    fg = np.asarray(graphic_rgb_0_1, dtype=np.float64)
    alpha = np.asarray(alpha_mask_0_1, dtype=np.float64)
    if fg.shape != bg.shape:
        raise ValueError(f"Graphic shape {fg.shape} != background shape {bg.shape}")
    if alpha.shape != bg.shape[:2]:
        raise ValueError(f"Alpha shape {alpha.shape} != background HW {bg.shape[:2]}")
    if not np.all(np.isfinite(fg)) or not np.all(np.isfinite(alpha)):
        raise ValueError("Graphic/alpha contains NaN or Inf.")
    if np.any(alpha < 0.0) or np.any(alpha > 1.0):
        raise ValueError("Alpha mask must lie in [0, 1].")

    # Convert brand graphic transfer function explicitly to match display buffer transfer
    from .curves import bt1886_inverse_eotf, srgb_eotf

    if graphic_transfer == target_display_transfer:
        fg_matched = fg
    elif graphic_transfer == "sRGB" and target_display_transfer == "BT.1886_EOTF":
        fg_lin = srgb_eotf(np.clip(fg, 0.0, 1.0))
        fg_matched = bt1886_inverse_eotf(fg_lin)
    elif graphic_transfer == "linear" and target_display_transfer == "sRGB":
        fg_matched = srgb_oetf(np.clip(fg, 0.0, 1.0))
    elif graphic_transfer == "linear" and target_display_transfer == "BT.1886_EOTF":
        fg_matched = bt1886_inverse_eotf(np.clip(fg, 0.0, 1.0))
    else:
        raise ValueError(f"Unsupported brand graphic transfer pair: {graphic_transfer} -> {target_display_transfer}")

    a3 = alpha[..., np.newaxis]
    # Note: pixels with alpha == 0.0 retain exact original background values
    comp = np.where(a3 == 0.0, bg, fg_matched * a3 + bg * (1.0 - a3))
    comp = np.where(a3 == 1.0, fg_matched, comp)
    return display_buf.derive(
        data=comp.astype(np.float32),
        op_name="composite_brand_graphic_post_odt",
        parameters={
            "graphic_transfer": graphic_transfer,
            "target_display_transfer": target_display_transfer,
            "coverage_fraction": float(np.mean(alpha > 0.0)),
            "exact_opaque_pixels": int(np.count_nonzero(alpha == 1.0)),
        },
        notes=["Brand graphic composited strictly AFTER display transform without tone-mapping."],
    )
