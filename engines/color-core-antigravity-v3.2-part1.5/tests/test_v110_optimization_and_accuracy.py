"""v1.1.0 optimization, accuracy-vs-reference, boundary, cache, and proxy-vs-full tests."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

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
    linear_rec709_to_cielab,
    linear_rec709_to_oklch,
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
    make_twenty_percent_chromatic_frame_linear,
)


def _verified_absent_bundle() -> ProtectionBundle:
    return ProtectionBundle(
        entries={
            cat: ProtectionEntry(
                category=cat,
                state=ProtectionState.VERIFIED_ABSENT,
                absence_evidence=f"Synthetic v1.1.0 test contains no {cat}.",
                absence_verifier="qa_v110",
            )
            for cat in MANDATORY_PROTECTION_CATEGORIES
        }
    )


def test_cmax_lut_boundaries_0_360_continuity_and_disk_cache(tmp_path: Path):
    lut1 = CMaxRec709LUT(n_l=513, n_h=1440, cache_dir=tmp_path)
    assert lut1.enabled is True
    assert lut1.loaded_from_cache is False

    # Disk cache reload hit
    lut2 = CMaxRec709LUT(n_l=513, n_h=1440, cache_dir=tmp_path)
    assert lut2.loaded_from_cache is True
    assert np.array_equal(lut1.table, lut2.table)

    # Exact black and white boundaries
    lbw = np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float64)
    hbw = np.array([0.0, 0.0, 180.0, 359.0], dtype=np.float64)
    cbw, _ = lut2.lookup(lbw, hbw)
    assert np.all(cbw == 0.0)

    # 0/360 hue seam continuity (both raw bilinear & fallback)
    ls = np.array([0.3, 0.5, 0.75, 0.9], dtype=np.float64)
    c0, _ = lut2._bilinear_interp(ls, np.zeros_like(ls))
    c360, _ = lut2._bilinear_interp(ls, np.full_like(ls, 360.0))
    cm_eps, _ = lut2._bilinear_interp(ls, np.full_like(ls, -1e-4))
    cp_eps, _ = lut2._bilinear_interp(ls, np.full_like(ls, 1e-4))
    assert np.allclose(c0, c360, atol=1e-7)
    assert np.allclose(cm_eps, cp_eps, atol=1e-5)

    # Near-black, near-white & pure primary/secondary cusps trigger fallback accurately
    primaries_rgb = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 1.0],
        [1.0, 0.0, 1.0],
        [0.002, 0.001, 0.0005],
        [0.998, 0.995, 0.999],
    ], dtype=np.float64)
    lch = linear_rec709_to_oklch(primaries_rgb)
    c_fast, st_fast = lut2.lookup(lch[:, 0], lch[:, 2], C=lch[:, 1], enable_exact_fallback=True)
    c_ref = c_max_rec709_exact_array(lch[:, 0], lch[:, 2], iterations=24)
    assert np.max(np.abs(c_fast - c_ref)) < 1e-6
    # All 6 pure primaries/secondaries + near-white (L=0.999) trigger exact fallback;
    # dark linear (0.002, 0.001, 0.0005) has perceptual L ~ 0.11 (well above L=0.015).
    assert st_fast.exact_fallback_pixels >= 7
    # Direct perceptual near-black check (L=0.005) MUST trigger near_black_white fallback
    c_nb, st_nb = lut2.lookup(np.array([0.005]), np.array([120.0]), enable_exact_fallback=True)
    assert st_nb.fallback_reasons["near_black_white"] == 1
    assert np.allclose(c_nb, c_max_rec709_exact_array(np.array([0.005]), np.array([120.0])), atol=1e-7)

    # Falsification point OKLCh(0.75, 0.19, 140)
    cf, _ = lut2.lookup(np.array([0.75]), np.array([140.0]), C=np.array([0.19]))
    assert abs(float(cf[0]) - 0.241444) < 5e-4


def test_cmax_lut_auto_disables_when_corrupted(tmp_path: Path):
    lut = CMaxRec709LUT(n_l=65, n_h=180, cache_dir=tmp_path, auto_verify=False)
    lut.table[:] = 0.5  # inject critical corruption
    ver = lut.verify_or_disable()
    assert ver["ok"] is False
    assert lut.enabled is False
    # Once disabled, lookup MUST automatically fall back to exact reference!
    c_out, st = lut.lookup(np.array([0.75]), np.array([140.0]))
    c_ref = c_max_rec709_exact_array(np.array([0.75]), np.array([140.0]))
    assert st.used_fast_lut is False
    assert np.allclose(c_out, c_ref, atol=1e-7)


def test_fast_vs_reference_gamut_map_delta_e_and_zero_outliers():
    rng = np.random.default_rng(123)
    # Mix of smooth gradients, saturated reds/blues/greens, and near-boundary patches
    img = rng.uniform(0.0, 1.0, size=(128, 128, 3)).astype(np.float32)
    img[:32, :32] = np.array([0.99, 0.01, 0.01], dtype=np.float32)
    img[32:64, :32] = np.array([0.01, 0.99, 0.02], dtype=np.float32)
    img[64:96, :32] = np.array([0.02, 0.01, 0.99], dtype=np.float32)
    img[96:128, :32] = np.array([0.12634, 0.58813, 0.07131], dtype=np.float32)  # healthy falsification color

    buf = make_buffer(
        img, color_space="Rec.709", primaries="BT.709", transfer_function="linear",
        encoding_range=EncodingRange.DISPLAY_0_1, scene_display_state=SceneDisplayState.DISPLAY_REFERRED,
        frame_index=0, pts=0, profile_category=ProfileCategory.SDR, pipeline_path=PipelinePath.SAFE_SDR,
    )
    sem = np.ones((128, 128), dtype=np.float32)
    prot_mask = np.zeros((128, 128), dtype=np.float32)
    prot_mask[16:32, 16:32] = 1.0
    entries = _verified_absent_bundle().entries.copy()
    entries["logo"] = ProtectionEntry(
        category="logo",
        state=ProtectionState.VERIFIED_PRESENT,
        mask_spec=ProtectionMaskSpec(prot_mask, "synth", "gt", "qa", 0, 0, 1.0),
    )
    bundle = ProtectionBundle(entries=entries)

    p_fast = detect_gamut_pressure(img, semantic_concern_mask=sem, use_lut=True)
    p_ref = detect_gamut_pressure(img, semantic_concern_mask=sem, use_lut=False)

    cmax_err = np.abs(p_fast.c_max_map.astype(np.float64) - p_ref.c_max_map.astype(np.float64))
    assert float(np.max(cmax_err)) < 5e-4
    assert float(np.percentile(cmax_err, 95)) < 1e-4
    # Healthy falsification patch MUST remain unflagged in both fast & reference
    assert not np.any(p_fast.candidate_mask[96:128, :32])
    assert not np.any(p_ref.candidate_mask[96:128, :32])

    out_fast, m_fast = apply_controlled_gamut_map_op(buf, p_fast, bundle, target_c_rel=0.85, explicit_operator_approval=True)
    out_ref, m_ref = apply_controlled_gamut_map_op(buf, p_ref, bundle, target_c_rel=0.85, explicit_operator_approval=True)

    # Zero gamut outliers and zero protected bit mismatches!
    assert m_fast["gamut_outliers_remaining"] == 0
    assert m_fast["untouched_bit_mismatches"] == 0
    assert np.array_equal(out_fast.data[16:32, 16:32], buf.data[16:32, 16:32])

    # Delta E00 & hue/lightness drift between fast & reference outputs
    lab_f = linear_rec709_to_cielab(np.clip(out_fast.data, 0.0, None))
    lab_r = linear_rec709_to_cielab(np.clip(out_ref.data, 0.0, None))
    de = ciede2000(lab_f, lab_r)
    assert float(np.max(de)) < 0.05
    lch_f = linear_rec709_to_oklch(out_fast.data)
    lch_r = linear_rec709_to_oklch(out_ref.data)
    assert float(np.max(np.abs(lch_f[..., 0] - lch_r[..., 0]))) < 5e-4
    chrom = lch_r[..., 1] > 0.03
    if np.any(chrom):
        assert float(np.max(circular_abs_diff_deg(lch_f[..., 2][chrom], lch_r[..., 2][chrom]))) < 0.1


def test_sparse_rgc_matches_dense_reference_exactly():
    rng = np.random.default_rng(77)
    arr = rng.uniform(-0.3, 4.0, size=(64, 64, 3)).astype(np.float64)
    arr[0, 0] = [0.0, 0.0, 0.0]
    arr[0, 1] = [-0.5, -1.0, -2.0]
    arr[0, 2] = [1.0, 0.0, -0.35]
    arr[0, 3] = [0.5, 0.45, 0.42]  # strictly inside zone of trust -> MUST be bit-exact!
    out_fast, _ = apply_rgc_acescg(arr, RGCParams.official(), use_sparse_fast=True)
    out_ref, _ = apply_rgc_acescg(arr, RGCParams.official(), use_sparse_fast=False)
    # Sparse avoids 1-ULP ((a - rgb)/|a|)*|a| rounding error on untouched pixels (<= 1e-15 vs dense)
    assert np.allclose(out_fast, out_ref, rtol=0.0, atol=1e-15)
    assert np.array_equal(out_fast[0, 3], arr[0, 3])
    assert np.array_equal(out_fast[0, 0], arr[0, 0])


def test_ocio_processor_cache_keying_and_bit_exact_match():
    mgr_cached = OCIOManager(DEFAULT_ACES_13_CONFIG_URI, enable_cache=True)
    mgr_nocache = OCIOManager(DEFAULT_ACES_13_CONFIG_URI, enable_cache=False)
    arr = np.random.default_rng(1).uniform(0.1, 0.6, size=(32, 32, 3)).astype(np.float32)

    a1, _, _ = mgr_cached.convert_array(arr, "S-Log3 S-Gamut3.Cine", "ACEScg")
    a2, _, _ = mgr_cached.convert_array(arr, "S-Log3 S-Gamut3.Cine", "ACEScg")
    ref, _, _ = mgr_nocache.convert_array(arr, "S-Log3 S-Gamut3.Cine", "ACEScg")
    assert np.array_equal(a1, ref)
    assert np.array_equal(a2, ref)
    st = mgr_cached.cache_stats()
    assert st["hits"] == 1 and st["misses"] == 1

    # Different destination creates a new key (miss)
    mgr_cached.convert_array(arr, "S-Log3 S-Gamut3.Cine", "ACES2065-1")
    assert mgr_cached.cache_stats()["misses"] == 2

    # Identity conversion skipped
    ident, _, _ = mgr_cached.convert_array(arr, "ACEScg", "ACEScg")
    assert np.array_equal(ident, arr)

    # Clear cache
    mgr_cached.clear_cache()
    assert mgr_cached.cache_stats()["cached_processors"] == 0


def test_proxy_palette_cache_cadence_and_short_circuits():
    img = make_twenty_percent_chromatic_frame_linear(720, 1280)
    buf = make_buffer(
        img, color_space="Rec.709", primaries="BT.709", transfer_function="linear",
        encoding_range=EncodingRange.DISPLAY_0_1, scene_display_state=SceneDisplayState.DISPLAY_REFERRED,
        profile_category=ProfileCategory.SDR, pipeline_path=PipelinePath.SAFE_SDR,
    )
    cache = ProxyPaletteCache(cadence_interval_sec=0.25, proxy_max_dim=320)
    r0 = cache.analyze(buf, timestamp_sec=0.0)
    r1 = cache.analyze(buf, timestamp_sec=0.10)  # inside cadence -> hit!
    r2 = cache.analyze(buf, timestamp_sec=0.30)  # past cadence -> miss!
    r3 = cache.analyze(buf, timestamp_sec=0.35, is_cut=True)  # cut forces recompute!
    assert r0.proxy_used is True and r0.cache_hit is False
    assert r1.cache_hit is True
    assert r2.cache_hit is False
    assert r3.cache_hit is False
    assert cache.hits == 1 and cache.misses == 3
    assert abs(r0.chromatic_total_share - 0.20) < 0.01

    # Short-circuit apply_protected_mix_exact & unchanged gamut map
    m_all = np.ones((720, 1280), dtype=np.float32)
    out_p, info_p = apply_protected_mix_exact(buf.data, buf.data * 0.5, m_all)
    assert out_p is buf.data and info_p["short_circuited"] == "all_protected_zero_copy"

    p_none = detect_gamut_pressure(img, is_intentional_flat_graphic=True)
    out_noop, info_noop = apply_controlled_gamut_map_op(
        buf, p_none, _verified_absent_bundle(), explicit_operator_approval=True
    )
    assert out_noop is buf and info_noop["short_circuited_unchanged"] is True
