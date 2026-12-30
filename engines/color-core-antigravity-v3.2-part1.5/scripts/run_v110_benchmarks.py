"""Comprehensive v1.1.0 validation, proxy-vs-full accuracy, module profiling, and 100-frame benchmarks."""

from __future__ import annotations

import json
import os
import time
import tracemalloc
from pathlib import Path

import cv2
import numpy as np
import psutil

from mehtar_color.color_management.curves import slog3_encode
from mehtar_color.color_management.ocio_manager import DEFAULT_ACES_13_CONFIG_URI, OCIOManager
from mehtar_color.color_management.rgc import RGCParams, apply_rgc_acescg
from mehtar_color.core.buffer import (
    EncodingRange,
    PipelinePath,
    ProfileCategory,
    ProtectionState,
    SceneDisplayState,
    make_buffer,
)
from mehtar_color.perceptual_analysis.models import (
    DisplaySpec,
    ciede2000,
    display_buffer_to_linear_rec709,
    linear_rec709_to_cielab,
    linear_rec709_to_oklab,
    linear_rec709_to_oklch,
    oklab_to_oklch,
)
from mehtar_color.perceptual_analysis.palette_and_saliency import (
    ProxyPaletteCache,
    analyze_palette_and_saliency,
    circular_abs_diff_deg,
)
from mehtar_color.protection_and_color_ops.cmax_lut import (
    CMaxRec709LUT,
    c_max_rec709_exact_array,
    get_default_cmax_lut,
)
from mehtar_color.protection_and_color_ops.protection_and_gamut import (
    MANDATORY_PROTECTION_CATEGORIES,
    ProtectionBundle,
    ProtectionEntry,
    ProtectionMaskSpec,
    apply_controlled_gamut_map_op,
    apply_protected_mix_exact,
    detect_gamut_pressure,
)
from mehtar_color.validation_and_evidence.synthetic_scenes import (
    make_diverse_skin_tones_linear,
    make_foggy_atmospheric,
    make_high_key_pastel,
    make_intentional_neon_scene_linear,
    make_small_logo_scene_linear,
    make_twenty_percent_chromatic_frame_linear,
)

ROOT = Path("/home/antigravity/mehtar_color_core_v1.1.0")
REPORTS = ROOT / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)
CACHE_DIR = ROOT / ".cache"


def _stats_ms(samples: list[float]) -> dict[str, float]:
    a = np.asarray(samples, dtype=np.float64)
    return {
        "count": int(a.size),
        "total_ms": round(float(np.sum(a)), 2),
        "mean_ms": round(float(np.mean(a)), 2),
        "median_ms": round(float(np.median(a)), 2),
        "p95_ms": round(float(np.percentile(a, 95)), 2),
        "min_ms": round(float(np.min(a)), 2),
        "max_ms": round(float(np.max(a)), 2),
    }


def _make_realistic_slog3_scene(h: int, w: int) -> np.ndarray:
    """Realistic synthetic cinema S-Log3 frame (soft backdrop, skin patch, bright sky, small saturated blue LED)."""
    y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    lin = np.empty((h, w, 3), dtype=np.float32)
    # Soft gradient room/exterior backdrop
    lin[..., 0] = 0.08 + 0.35 * (1.0 - y) + 0.05 * x
    lin[..., 1] = 0.09 + 0.38 * (1.0 - y)
    lin[..., 2] = 0.11 + 0.42 * (1.0 - y) + 0.04 * (1.0 - x)
    # Skin-like subject block (~12% area)
    lin[int(h * 0.30) : int(h * 0.70), int(w * 0.35) : int(w * 0.65)] = np.array([0.36, 0.21, 0.14], dtype=np.float32)
    # Bright super-white window (~6% area)
    lin[int(h * 0.05) : int(h * 0.25), int(w * 0.70) : int(w * 0.95)] = np.array([2.8, 2.7, 2.5], dtype=np.float32)
    # Small saturated blue LED accent (~2% area, exercises RGC sparse path!)
    lin[int(h * 0.72) : int(h * 0.86), int(w * 0.08) : int(w * 0.22)] = np.array([0.002, 0.025, 3.8], dtype=np.float32)
    return slog3_encode(lin, output_domain="normalized_0_1").astype(np.float32)


def _verified_bundle_for(h: int, w: int, frame_index: int, prot_mask: np.ndarray) -> ProtectionBundle:
    entries = {
        cat: ProtectionEntry(
            category=cat,
            state=ProtectionState.VERIFIED_ABSENT,
            absence_evidence=f"Synthetic benchmark scene verified no {cat}.",
            absence_verifier="bench_v110",
        )
        for cat in MANDATORY_PROTECTION_CATEGORIES
    }
    entries["logo"] = ProtectionEntry(
        category="logo",
        state=ProtectionState.VERIFIED_PRESENT,
        mask_spec=ProtectionMaskSpec(prot_mask, "bench_synth", "gt_box", "bench_v110", frame_index, frame_index, 1.0),
    )
    return ProtectionBundle(entries=entries)


def run_cmax_lut_validation() -> dict:
    # Cold build timing (isolated temp cache path)
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        lut_cold = CMaxRec709LUT(n_l=513, n_h=1440, cache_dir=td)
        cold_build_ms = lut_cold.build_or_load_ms
        lut_warm = CMaxRec709LUT(n_l=513, n_h=1440, cache_dir=td)
        warm_load_ms = lut_warm.build_or_load_ms
        cache_size_mb = lut_cold.cache_path.stat().st_size / (1024**2)

    # Also warm global cache in ROOT/.cache
    g_lut = get_default_cmax_lut(CACHE_DIR)
    verify = g_lut.verify_or_disable()

    rng = np.random.default_rng(2026)
    l_rand = rng.uniform(0.0, 1.0, size=100_000)
    h_rand = rng.uniform(0.0, 360.0, size=100_000)
    c_ref = c_max_rec709_exact_array(l_rand, h_rand, iterations=28)
    c_raw_lut, _ = g_lut.lookup(l_rand, h_rand, enable_exact_fallback=False)
    c_fb_lut, st_fb = g_lut.lookup(l_rand, h_rand, C=c_ref * 0.80, enable_exact_fallback=True)
    # Near-boundary random sample
    c_near, st_near = g_lut.lookup(l_rand, h_rand, C=c_ref * 0.96, enable_exact_fallback=True)

    err_raw = np.abs(c_raw_lut - c_ref)
    err_fb = np.abs(c_fb_lut - c_ref)
    err_near = np.abs(c_near - c_ref)

    # Boundary-specific checks
    b_l = np.array([0.0, 1.0, 0.001, 0.005, 0.015, 0.985, 0.995, 0.999, 0.75, 0.5, 0.5, 0.5])
    b_h = np.array([0.0, 180.0, 30.0, 140.0, 260.0, 10.0, 200.0, 355.0, 140.0, 0.0, 359.999, 360.0])
    b_ref = c_max_rec709_exact_array(b_l, b_h, iterations=28)
    b_fb, b_st = g_lut.lookup(b_l, b_h, enable_exact_fallback=True)
    b_err = np.abs(b_fb - b_ref)

    res = {
        "lut_key": g_lut.key,
        "grid_shape": [g_lut.n_l, g_lut.n_h],
        "table_memory_mb": round((g_lut.table.nbytes + g_lut.cell_err_bound.nbytes) / (1024**2), 3),
        "disk_cache_size_mb": round(cache_size_mb, 3),
        "cold_build_ms": round(cold_build_ms, 2),
        "warm_cache_load_ms": round(warm_load_ms, 2),
        "self_verify": verify,
        "random_100k_no_fallback": {
            "max_err": float(np.max(err_raw)),
            "p99_err": float(np.percentile(err_raw, 99)),
            "p95_err": float(np.percentile(err_raw, 95)),
            "rmse": float(np.sqrt(np.mean(err_raw**2))),
        },
        "random_100k_with_fallback_c80": {
            "max_err": float(np.max(err_fb)),
            "p99_err": float(np.percentile(err_fb, 99)),
            "p95_err": float(np.percentile(err_fb, 95)),
            "rmse": float(np.sqrt(np.mean(err_fb**2))),
            "fallback_stats": st_fb.to_dict(),
        },
        "random_100k_with_fallback_c96_near_edge": {
            "max_err": float(np.max(err_near)),
            "fallback_stats": st_near.to_dict(),
        },
        "boundary_checks": {
            "max_err": float(np.max(b_err)),
            "seam_0_vs_360_abs_diff": float(abs(b_fb[9] - b_fb[11])),
            "black_value": float(b_fb[0]),
            "white_value": float(b_fb[1]),
            "falsification_L075_h140": float(b_fb[8]),
            "fallback_stats": b_st.to_dict(),
        },
    }
    (REPORTS / "cmax_lut_validation.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def run_proxy_accuracy() -> dict:
    scenes = {
        "high_key_pastel": make_high_key_pastel(720, 1280),
        "foggy_atmospheric": make_foggy_atmospheric(720, 1280),
        "twenty_pct_chromatic": make_twenty_percent_chromatic_frame_linear(720, 1280),
        "diverse_skin_tones": make_diverse_skin_tones_linear(720, 1280),
        "intentional_neon": make_intentional_neon_scene_linear(720, 1280)[0],
        "small_logo_under_1pct": make_small_logo_scene_linear(720, 1280, logo_fraction_side=60)[0],
    }
    out = {"full_resolution": "1280x720", "proxy_sizes": [160, 256, 320, 480], "scenes": {}}
    for name, img in scenes.items():
        buf = make_buffer(
            img, color_space="Rec.709", primaries="BT.709", transfer_function="linear",
            encoding_range=EncodingRange.DISPLAY_0_1, scene_display_state=SceneDisplayState.DISPLAY_REFERRED,
            profile_category=ProfileCategory.SDR, pipeline_path=PipelinePath.SAFE_SDR,
        )
        t0 = time.perf_counter()
        full = analyze_palette_and_saliency(buf, num_bins=36, proxy_max_dim=None, saliency_proxy_max_dim=160)
        full_ms = (time.perf_counter() - t0) * 1000.0
        sc_info = {
            "full_res_ms": round(full_ms, 2),
            "full_chromatic_share": round(full.chromatic_total_share, 6),
            "full_harmony_template": full.harmony_advisory["best_template"],
            "full_peak_saliency_xy": full.saliency_summary["peak_saliency_xy_norm"],
            "proxies": {},
        }
        for pdim in [160, 256, 320, 480]:
            tp = time.perf_counter()
            pr = analyze_palette_and_saliency(buf, num_bins=36, proxy_max_dim=pdim, saliency_proxy_max_dim=160)
            p_ms = (time.perf_counter() - tp) * 1000.0
            hist_l1 = float(np.sum(np.abs(pr.area_share_per_bin - full.area_share_per_bin)))
            chrom_diff = abs(pr.chromatic_total_share - full.chromatic_total_share)
            ang_diff = (
                float(circular_abs_diff_deg(pr.harmony_advisory["best_angle_deg"], full.harmony_advisory["best_angle_deg"]))
                if pr.harmony_advisory["best_angle_deg"] is not None and full.harmony_advisory["best_angle_deg"] is not None
                else 0.0
            )
            # Saliency map correlation
            s1 = cv2.resize(pr.saliency_map_proxy, (full.saliency_map_proxy.shape[1], full.saliency_map_proxy.shape[0]))
            s2 = full.saliency_map_proxy
            if float(np.std(s1)) > 1e-7 and float(np.std(s2)) > 1e-7:
                sal_corr = float(np.corrcoef(s1.ravel(), s2.ravel())[0, 1])
            else:
                sal_corr = 1.0 if np.allclose(s1, s2, atol=1e-4) else 0.0
            sc_info["proxies"][str(pdim)] = {
                "analysis_resolution": list(pr.analysis_resolution),
                "elapsed_ms": round(p_ms, 2),
                "speedup_vs_full": round(full_ms / max(p_ms, 0.01), 2),
                "chromatic_share_abs_diff": round(chrom_diff, 6),
                "area_hist_l1_diff": round(hist_l1, 6),
                "harmony_template_match": pr.harmony_advisory["best_template"] == full.harmony_advisory["best_template"],
                "harmony_angle_diff_deg": round(ang_diff, 2),
                "saliency_corr": round(sal_corr, 4),
                "rare_bins_preserved_count": len(pr.rare_or_outlier_bins),
            }
        out["scenes"][name] = sc_info
    (REPORTS / "proxy_accuracy.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def run_module_profile_v110() -> dict:
    proc = psutil.Process(os.getpid())
    thread_info = {
        "cpu_count_logical": os.cpu_count(),
        "process_num_threads": proc.num_threads(),
        "cv2_getNumThreads": cv2.getNumThreads(),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
    }
    t0 = time.perf_counter()
    mgr = OCIOManager(DEFAULT_ACES_13_CONFIG_URI, enable_cache=True)
    lut = get_default_cmax_lut(CACHE_DIR)
    startup_ms = (time.perf_counter() - t0) * 1000.0

    # Warm OCIO processor cache once (measuring steady-state per-module cost after init)
    dummy = np.full((16, 16, 3), 0.41, dtype=np.float32)
    mgr.convert_array(dummy, "S-Log3 S-Gamut3.Cine", "ACEScg")
    mgr.convert_array(dummy, "S-Log3 S-Gamut3.Cine", "ACES2065-1")
    mgr.convert_array(dummy, "ACES2065-1", "ACEScg")
    mgr.apply_display_view_array(dummy, "ACEScg", "Rec.1886 Rec.709 - Display", "ACES 1.0 - SDR Video")

    results = {"version": "1.1.0", "startup_cached_ms": round(startup_ms, 2), "lut_loaded_from_cache": lut.loaded_from_cache, "threads": thread_info, "resolutions": {}}
    for w, h in [(1280, 720), (1920, 1080)]:
        slog3 = _make_realistic_slog3_scene(h, w)
        buf = make_buffer(
            slog3, color_space="S-Log3 S-Gamut3.Cine", primaries="S-Gamut3.Cine", transfer_function="S-Log3",
            encoding_range=EncodingRange.FULL, scene_display_state=SceneDisplayState.SCENE_REFERRED,
            profile_category=ProfileCategory.LOG, pipeline_path=PipelinePath.SCENE_REFERRED,
        )
        prot_mask = np.zeros((h, w), dtype=np.float32)
        prot_mask[: h // 4, : w // 4] = 1.0
        stages = {}

        def prof(name, fn):
            tracemalloc.start()
            rss0 = proc.memory_info().rss / (1024**2)
            ts = time.perf_counter()
            out = fn()
            dt = (time.perf_counter() - ts) * 1000.0
            _, peak_py = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            rss1 = proc.memory_info().rss / (1024**2)
            stages[name] = {
                "elapsed_ms": round(dt, 2),
                "rss_before_mb": round(rss0, 2),
                "rss_after_mb": round(rss1, 2),
                "py_alloc_peak_mb": round(peak_py / (1024**2), 2),
                "num_threads": proc.num_threads(),
            }
            return out

        cg = prof("ocio_idt_slog3_to_acescg_fused_cached", lambda: mgr.apply_idt(buf, "S-Log3 S-Gamut3.Cine", "ACEScg"))
        cg_rgc, _ = prof("aces_1_3_rgc_sparse", lambda: apply_rgc_acescg(cg.data, RGCParams.official(), use_sparse_fast=True))
        disp = prof("ocio_odt_acescg_to_rec709_cached", lambda: mgr.apply_output_transform(cg, "Rec.1886 Rec.709 - Display", "ACES 1.0 - SDR Video", clamp_display_0_1=True))
        lin = prof("bt1886_to_linear_rec709_f32", lambda: display_buffer_to_linear_rec709(disp, DisplaySpec()))
        prof("linear_to_oklch_f32", lambda: oklab_to_oklch(linear_rec709_to_oklab(lin.data, fast_f32=True), fast_f32=True))
        prof("palette_and_saliency_proxy320", lambda: analyze_palette_and_saliency(lin, num_bins=36, proxy_max_dim=320))
        prof("gamut_pressure_cmax_lut_fb", lambda: detect_gamut_pressure(lin.data, use_lut=True))
        prof("exact_protected_mix_fast", lambda: apply_protected_mix_exact(lin.data, lin.data * 0.9, prot_mask))
        results["resolutions"][f"{w}x{h}"] = {
            "total_ms": round(sum(v["elapsed_ms"] for v in stages.values()), 2),
            "peak_rss_mb": round(max(v["rss_after_mb"] for v in stages.values()), 2),
            "stages": stages,
        }
    results["ocio_cache_stats"] = mgr.cache_stats()
    (REPORTS / "module_profile.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def run_100_frame_benchmarks(num_frames: int = 100) -> dict:
    proc = psutil.Process(os.getpid())
    t_start0 = time.perf_counter()
    mgr = OCIOManager(DEFAULT_ACES_13_CONFIG_URI, enable_cache=True)
    lut = get_default_cmax_lut(CACHE_DIR)
    startup_ms = (time.perf_counter() - t_start0) * 1000.0

    res = {
        "num_frames_per_resolution": num_frames,
        "startup_ms": round(startup_ms, 2),
        "lut_loaded_from_cache": lut.loaded_from_cache,
        "cpu_count_logical": os.cpu_count(),
        "total_ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "threads_cv2": cv2.getNumThreads(),
        "targets_ms": {"proxy_analysis_target_ms": 200.0, "full_frame_pipeline_target_ms": 500.0},
        "resolutions": {},
    }

    for w, h in [(1280, 720), (1920, 1080)]:
        base_slog3 = _make_realistic_slog3_scene(h, w)
        prot_mask = np.zeros((h, w), dtype=np.float32)
        prot_mask[int(h * 0.05) : int(h * 0.15), int(w * 0.05) : int(w * 0.15)] = 1.0
        sem_mask = np.zeros((h, w), dtype=np.float32)
        sem_mask[int(h * 0.70) : int(h * 0.88), int(w * 0.06) : int(w * 0.24)] = 1.0

        proxy_cache = ProxyPaletteCache(cadence_interval_sec=0.25, proxy_max_dim=320)
        full_times: list[float] = []
        proxy_uncached_times: list[float] = []
        proxy_cadenced_times: list[float] = []
        stage_times: dict[str, list[float]] = {k: [] for k in ("idt", "rgc", "odt", "eotf", "gamut_lut", "protect_op")}
        peak_rss_mb = proc.memory_info().rss / (1024**2)

        t_batch0 = time.perf_counter()
        for i in range(num_frames):
            # Subtle realistic exposure modulation frame-to-frame
            frame = np.clip(base_slog3 + np.float32(0.002 * np.sin(i * 0.1)), 0.0, 1.0)
            buf = make_buffer(
                frame, color_space="S-Log3 S-Gamut3.Cine", primaries="S-Gamut3.Cine", transfer_function="S-Log3",
                encoding_range=EncodingRange.FULL, scene_display_state=SceneDisplayState.SCENE_REFERRED,
                frame_index=i, pts=i, pts_time_sec=i / 24.0, fps="24",
                profile_category=ProfileCategory.LOG, pipeline_path=PipelinePath.SCENE_REFERRED,
            )
            bundle = _verified_bundle_for(h, w, i, prot_mask)

            tf0 = time.perf_counter()
            t0 = time.perf_counter()
            cg = mgr.apply_idt(buf, "S-Log3 S-Gamut3.Cine", "ACEScg", compute_stats=False)
            t1 = time.perf_counter()
            rgc_arr, _ = apply_rgc_acescg(cg.data, RGCParams.official(), compute_stats=False, use_sparse_fast=True)
            cg_rgc = cg.derive(data=rgc_arr, op_name="aces_1_3_rgc", parameters={}, copy_data=False, compute_stats=False)
            t2 = time.perf_counter()
            disp = mgr.apply_output_transform(cg_rgc, "Rec.1886 Rec.709 - Display", "ACES 1.0 - SDR Video", clamp_display_0_1=True, compute_stats=False)
            t3 = time.perf_counter()
            lin = display_buffer_to_linear_rec709(disp, DisplaySpec(), compute_stats=False)
            t4 = time.perf_counter()
            pressure = detect_gamut_pressure(lin.data, semantic_concern_mask=sem_mask, use_lut=True, skip_unconcerned_lut=False)
            t5 = time.perf_counter()
            out_buf, op_metrics = apply_controlled_gamut_map_op(
                lin, pressure, bundle, target_c_rel=0.88, explicit_operator_approval=True, compute_stats=False
            )
            t6 = time.perf_counter()
            full_times.append((t6 - tf0) * 1000.0)
            stage_times["idt"].append((t1 - t0) * 1000.0)
            stage_times["rgc"].append((t2 - t1) * 1000.0)
            stage_times["odt"].append((t3 - t2) * 1000.0)
            stage_times["eotf"].append((t4 - t3) * 1000.0)
            stage_times["gamut_lut"].append((t5 - t4) * 1000.0)
            stage_times["protect_op"].append((t6 - t5) * 1000.0)

            assert op_metrics["untouched_bit_mismatches"] == 0
            assert op_metrics["gamut_outliers_remaining"] == 0

            # Measure cadence-scheduled proxy analysis
            tp0 = time.perf_counter()
            proxy_cache.analyze(lin, timestamp_sec=i / 24.0)
            proxy_cadenced_times.append((time.perf_counter() - tp0) * 1000.0)

            # Measure uncached proxy analysis on every frame separately (honest worst-case)
            tu0 = time.perf_counter()
            analyze_palette_and_saliency(lin, num_bins=36, proxy_max_dim=320)
            proxy_uncached_times.append((time.perf_counter() - tu0) * 1000.0)

            peak_rss_mb = max(peak_rss_mb, proc.memory_info().rss / (1024**2))

        batch_total_ms = (time.perf_counter() - t_batch0) * 1000.0
        full_st = _stats_ms(full_times)
        px_u_st = _stats_ms(proxy_uncached_times)
        px_c_st = _stats_ms(proxy_cadenced_times)
        res["resolutions"][f"{w}x{h}"] = {
            "batch_wall_total_ms": round(batch_total_ms, 2),
            "peak_rss_mb": round(peak_rss_mb, 2),
            "num_threads": proc.num_threads(),
            "full_frame_pipeline_ms": full_st,
            "full_frame_mean_target_met_500ms": full_st["mean_ms"] < 500.0,
            "full_frame_p95_target_met_500ms": full_st["p95_ms"] < 500.0,
            "proxy_uncached_ms": px_u_st,
            "proxy_uncached_mean_target_met_200ms": px_u_st["mean_ms"] < 200.0,
            "proxy_cadenced_ms": px_c_st,
            "proxy_cache_hits": proxy_cache.hits,
            "proxy_cache_misses": proxy_cache.misses,
            "stage_means_ms": {k: round(float(np.mean(v)), 2) for k, v in stage_times.items()},
            "stage_p95_ms": {k: round(float(np.percentile(v, 95)), 2) for k, v in stage_times.items()},
        }
    res["ocio_cache_stats"] = mgr.cache_stats()
    (REPORTS / "benchmark_100f.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


if __name__ == "__main__":
    print("[1/4] C_max LUT validation...")
    lut_v = run_cmax_lut_validation()
    print(f"  LUT cold={lut_v['cold_build_ms']}ms warm={lut_v['warm_cache_load_ms']}ms max_err_fb={lut_v['random_100k_with_fallback_c80']['max_err']:.2e}")
    print("[2/4] Proxy vs full accuracy...")
    px_a = run_proxy_accuracy()
    print(f"  Evaluated {len(px_a['scenes'])} scenes.")
    print("[3/4] Module profile v1.1.0...")
    mp = run_module_profile_v110()
    print(f"  1080p total={mp['resolutions']['1920x1080']['total_ms']}ms")
    print("[4/4] 100-frame benchmarks (720p & 1080p)...")
    bm = run_100_frame_benchmarks(100)
    for k, v in bm["resolutions"].items():
        print(
            f"  {k}: full mean={v['full_frame_pipeline_ms']['mean_ms']}ms p95={v['full_frame_pipeline_ms']['p95_ms']}ms "
            f"(target<500ms: {v['full_frame_mean_target_met_500ms']}), "
            f"proxy_uncached mean={v['proxy_uncached_ms']['mean_ms']}ms (target<200ms: {v['proxy_uncached_mean_target_met_200ms']}), "
            f"peak_rss={v['peak_rss_mb']}MB"
        )
