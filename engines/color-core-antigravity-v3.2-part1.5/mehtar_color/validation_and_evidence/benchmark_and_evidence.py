"""CPU/RAM benchmarking, visual evidence generator, and verified ZIP packager."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from typing import Any
import os
import platform
import tempfile
import time
import zipfile
import numpy as np
import psutil
from PIL import Image

from ..color_management.ocio_manager import (
    DEFAULT_ACES_13_CONFIG_URI,
    OCIOManager,
    composite_brand_graphic_post_odt,
)
from ..color_management.rgc import RGCParams, apply_rgc_acescg
from ..color_management.curves import srgb_oetf
from ..core.buffer import EncodingRange, PipelinePath, ProfileCategory, SceneDisplayState, make_buffer
from ..core.utils import compute_file_sha256, write_json
from ..perceptual_analysis.models import (
    DisplaySpec,
    display_buffer_to_linear_rec709,
    linear_rec709_to_oklab,
    oklab_to_oklch,
)
from ..perceptual_analysis.palette_and_saliency import analyze_palette_and_saliency
from ..protection_and_color_ops.protection_and_gamut import (
    apply_protected_mix_exact,
    detect_gamut_pressure,
)
from .synthetic_scenes import (
    linear_to_bt1886_display,
    make_synthetic_slog3_camera_frame,
    make_twenty_percent_chromatic_frame_linear,
)


def _save_rgb_png(path: Path, rgb_0_1: np.ndarray) -> None:
    arr = np.clip(np.asarray(rgb_0_1, dtype=np.float64), 0.0, 1.0)
    u8 = np.round(arr * 255.0).astype(np.uint8)
    Image.fromarray(u8, mode="RGB").save(path)


def _save_gray_png(path: Path, gray_0_1: np.ndarray) -> None:
    arr = np.clip(np.asarray(gray_0_1, dtype=np.float64), 0.0, 1.0)
    u8 = np.round(arr * 255.0).astype(np.uint8)
    Image.fromarray(u8, mode="L").save(path)


def run_cpu_ram_benchmarks(resolutions: tuple[tuple[int, int], ...] = ((1280, 720), (1920, 1080))) -> dict[str, Any]:
    """Measure real single-process CPU wall time & RSS memory across Chapter 1 & 2 stages."""
    proc = psutil.Process(os.getpid())
    ocio_mgr = OCIOManager(DEFAULT_ACES_13_CONFIG_URI)
    results: dict[str, Any] = {
        "cpu_count_logical": os.cpu_count(),
        "total_ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "available_ram_gb": round(psutil.virtual_memory().available / (1024**3), 2),
        "python_version": platform.python_version(),
        "ocio_config_uri": DEFAULT_ACES_13_CONFIG_URI,
        "resolutions": {},
    }

    for w, h in resolutions:
        label = f"{w}x{h}"
        rng = np.random.default_rng(42)
        slog3 = rng.uniform(0.09, 0.72, size=(h, w, 3)).astype(np.float32)
        buf = make_buffer(
            slog3,
            color_space="S-Log3 S-Gamut3.Cine",
            primaries="S-Gamut3.Cine",
            transfer_function="S-Log3",
            encoding_range=EncodingRange.FULL,
            scene_display_state=SceneDisplayState.SCENE_REFERRED,
            profile_category=ProfileCategory.LOG,
            pipeline_path=PipelinePath.SCENE_REFERRED,
        )

        timings: dict[str, dict[str, float]] = {}

        def _measure(name: str, fn):
            rss_before = proc.memory_info().rss / (1024**2)
            t0 = time.perf_counter()
            out = fn()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            rss_after = proc.memory_info().rss / (1024**2)
            timings[name] = {
                "elapsed_ms": round(dt_ms, 2),
                "rss_before_mb": round(rss_before, 2),
                "rss_after_mb": round(rss_after, 2),
                "rss_delta_mb": round(rss_after - rss_before, 2),
            }
            return out

        aces_ap0 = _measure("ocio_idt_slog3_to_aces2065", lambda: ocio_mgr.apply_idt(buf, "S-Log3 S-Gamut3.Cine", "ACES2065-1"))
        acescg = _measure("ocio_aces2065_to_acescg", lambda: ocio_mgr.convert_buffer(aces_ap0, "ACEScg"))
        _measure("aces_1_3_rgc_float64", lambda: apply_rgc_acescg(acescg.data, RGCParams.official()))
        disp_buf = _measure(
            "ocio_odt_acescg_to_rec709",
            lambda: ocio_mgr.apply_output_transform(acescg, "Rec.1886 Rec.709 - Display", "ACES 1.0 - SDR Video", clamp_display_0_1=True),
        )
        lin_disp = _measure("bt1886_eotf_to_linear_rec709", lambda: display_buffer_to_linear_rec709(disp_buf, DisplaySpec()))
        _measure("linear_rec709_to_oklch", lambda: oklab_to_oklch(linear_rec709_to_oklab(lin_disp.data)))
        _measure("palette_and_saliency_proxy", lambda: analyze_palette_and_saliency(lin_disp, num_bins=36))
        _measure("gamut_pressure_cmax_bisection", lambda: detect_gamut_pressure(lin_disp.data))
        prot_mask = np.zeros((h, w), dtype=np.float32)
        prot_mask[: h // 4, : w // 4] = 1.0
        _measure("exact_protected_mix", lambda: apply_protected_mix_exact(lin_disp.data, lin_disp.data * 0.9, prot_mask))

        total_ms = sum(v["elapsed_ms"] for v in timings.values())
        results["resolutions"][label] = {
            "total_pipeline_ms": round(total_ms, 2),
            "peak_rss_mb": round(max(v["rss_after_mb"] for v in timings.values()), 2),
            "stages": timings,
        }
    return results


def generate_evidence_artifacts(out_dir: str | Path) -> dict[str, Any]:
    """Generate real before/after visual & numeric evidence PNGs and JSONs."""
    base = Path(out_dir)
    base.mkdir(parents=True, exist_ok=True)
    ocio_mgr = OCIOManager(DEFAULT_ACES_13_CONFIG_URI)

    # 1. S-Log3 -> ACEScg -> RGC vs No-RGC -> Rec.709 Output Transform (with Post-ODT Brand Logo!)
    slog3_arr = make_synthetic_slog3_camera_frame(256, 256)
    buf_slog3 = make_buffer(
        slog3_arr,
        color_space="S-Log3 S-Gamut3.Cine",
        primaries="S-Gamut3.Cine",
        transfer_function="S-Log3",
        encoding_range=EncodingRange.FULL,
        scene_display_state=SceneDisplayState.SCENE_REFERRED,
        profile_category=ProfileCategory.LOG,
        pipeline_path=PipelinePath.SCENE_REFERRED,
        raw_encoding_ceiling=1.0,
    )
    acescg = ocio_mgr.apply_idt(buf_slog3, "S-Log3 S-Gamut3.Cine", "ACEScg")
    rgc_arr, rgc_info = apply_rgc_acescg(acescg.data, RGCParams.official())
    acescg_rgc = acescg.derive(data=rgc_arr.astype(np.float32), op_name="aces_1_3_rgc", parameters=rgc_info)

    disp_no_rgc = ocio_mgr.apply_output_transform(acescg, "Rec.1886 Rec.709 - Display", "ACES 1.0 - SDR Video", clamp_display_0_1=True)
    disp_with_rgc = ocio_mgr.apply_output_transform(acescg_rgc, "Rec.1886 Rec.709 - Display", "ACES 1.0 - SDR Video", clamp_display_0_1=True)

    # Post-ODT brand logo (exact brand red #E01A4F in sRGB)
    logo_fg = np.zeros_like(disp_with_rgc.data)
    logo_alpha = np.zeros(disp_with_rgc.data.shape[:2], dtype=np.float32)
    logo_fg[16:48, 16:80] = np.array([224 / 255.0, 26 / 255.0, 79 / 255.0], dtype=np.float32)
    logo_alpha[16:48, 16:80] = 1.0
    disp_with_logo = composite_brand_graphic_post_odt(disp_with_rgc, logo_fg, logo_alpha, graphic_transfer="sRGB", target_display_transfer="BT.1886_EOTF")

    _save_rgb_png(base / "01_slog3_input_raw_view.png", slog3_arr)
    _save_rgb_png(base / "02_acescg_odt_no_rgc.png", disp_no_rgc.data)
    _save_rgb_png(base / "03_acescg_odt_with_rgc.png", disp_with_rgc.data)
    _save_rgb_png(base / "04_post_odt_brand_logo.png", disp_with_logo.data)

    # Side-by-side before/after RGC
    sbs = np.concatenate([disp_no_rgc.data, disp_with_rgc.data], axis=1)
    _save_rgb_png(base / "05_comparison_no_rgc_vs_rgc.png", sbs)

    # 2. Saliency proxy & 20% chromatic palette evidence
    pal_res = analyze_palette_and_saliency(disp_with_logo, num_bins=36)
    _save_gray_png(base / "06_saliency_proxy_heatmap.png", pal_res.saliency_map_proxy)

    twenty_lin = make_twenty_percent_chromatic_frame_linear(100, 100)
    twenty_disp = linear_to_bt1886_display(twenty_lin)
    _save_rgb_png(base / "07_twenty_percent_chromatic_frame.png", twenty_disp)
    twenty_buf = make_buffer(
        twenty_lin,
        color_space="Rec.709",
        primaries="BT.709",
        transfer_function="linear",
        encoding_range=EncodingRange.DISPLAY_0_1,
        scene_display_state=SceneDisplayState.DISPLAY_REFERRED,
        profile_category=ProfileCategory.SDR,
        pipeline_path=PipelinePath.SAFE_SDR,
    )
    twenty_pal = analyze_palette_and_saliency(twenty_buf, num_bins=36)

    # Save palette & metadata summary
    summary = {
        "slog3_to_rec709_pipeline_provenance": disp_with_logo.metadata_dict(),
        "rgc_summary": rgc_info,
        "twenty_percent_chromatic_check": {
            "chromatic_total_share": twenty_pal.chromatic_total_share,
            "achromatic_share": twenty_pal.achromatic_share,
            "sum_check": float(np.sum(twenty_pal.area_share_per_bin) + twenty_pal.achromatic_share),
        },
        "saliency_summary": pal_res.saliency_summary,
        "files": sorted(p.name for p in base.iterdir() if p.is_file()),
    }
    write_json(base / "evidence_summary.json", summary)
    return summary


def build_and_verify_zip(
    project_root: str | Path,
    zip_path: str | Path,
) -> dict[str, Any]:
    """Create deliverable ZIP excluding .venv/.pytest_cache/__pycache__, compute SHA256, and verify extraction."""
    root = Path(project_root).resolve()
    out_zip = Path(zip_path).resolve()
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    exclude_dirs = {".venv", "__pycache__", ".pytest_cache", ".hypothesis", ".git"}

    file_count = 0
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d not in exclude_dirs)
            for fname in sorted(filenames):
                full = Path(dirpath) / fname
                if full == out_zip or fname.endswith((".pyc", ".sha256")) or full == out_zip.with_suffix(out_zip.suffix + ".sha256"):
                    continue
                arcname = f"{root.name}/{full.relative_to(root).as_posix()}"
                zf.write(full, arcname=arcname)
                file_count += 1

    # Integrity test: CRC testzip() + fresh extract file count check
    with zipfile.ZipFile(out_zip, "r") as zf:
        bad_member = zf.testzip()
        members = zf.namelist()
        with tempfile.TemporaryDirectory() as tmpd:
            zf.extractall(tmpd)
            extracted_files = [p for p in Path(tmpd).rglob("*") if p.is_file()]

    digest = compute_file_sha256(out_zip)
    sha_file = out_zip.with_name(out_zip.name + ".sha256")
    sha_file.write_text(f"{digest}  {out_zip.name}\n", encoding="utf-8")

    return {
        "zip_path": str(out_zip),
        "sha256_path": str(sha_file),
        "sha256": digest,
        "size_bytes": out_zip.stat().st_size,
        "archived_file_count": file_count,
        "extracted_file_count": len(extracted_files),
        "testzip_bad_member": bad_member,
        "integrity_ok": (bad_member is None and len(extracted_files) == file_count and len(members) == file_count),
    }
