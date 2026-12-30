"""Chapter 2 tests: Perceptual models, Sharma CIEDE2000 (34 pairs), gamut falsification, ProtectionBundle, temporal EMA."""

from __future__ import annotations

from pathlib import Path
import colour
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from mehtar_color.color_management.curves import bt1886_eotf
from mehtar_color.core.buffer import (
    EncodingRange,
    PipelinePath,
    ProfileCategory,
    ProtectionState,
    SceneDisplayState,
    make_buffer,
)
from mehtar_color.core.exceptions import (
    DoubleTransformError,
    InvalidColorSpaceStateError,
    InvalidMaskError,
    ProtectionBlockedError,
)
from mehtar_color.perceptual_analysis.models import (
    DisplaySpec,
    ciede2000,
    display_buffer_to_linear_rec709,
    linear_rec709_to_cielab,
    linear_rec709_to_oklab,
    linear_rec709_to_oklch,
    linear_rec709_to_xyz_d65,
    oklab_to_linear_rec709,
    oklch_to_linear_rec709,
)
from mehtar_color.perceptual_analysis.palette_and_saliency import (
    analyze_palette_and_saliency,
    evaluate_harmony_error_at_angle,
)
from mehtar_color.protection_and_color_ops.protection_and_gamut import (
    MANDATORY_PROTECTION_CATEGORIES,
    ProtectionBundle,
    ProtectionEntry,
    ProtectionMaskSpec,
    apply_controlled_gamut_map_op,
    apply_protected_mix_exact,
    c_max_rec709_scalar,
    detect_gamut_pressure,
    evaluate_mask_temporal_delta,
    make_all_unknown_bundle,
    relative_chroma_rec709,
)
from mehtar_color.temporal_palette.tracker import (
    TemporalPaletteTracker,
    circular_ema_angle_deg,
)
from mehtar_color.validation_and_evidence.synthetic_scenes import (
    linear_to_bt1886_display,
    make_diverse_skin_tones_linear,
    make_foggy_atmospheric,
    make_high_key_pastel,
    make_intentional_neon_scene_linear,
    make_moving_soft_mask_sequence,
    make_neutral_monochrome_frame_linear,
    make_small_logo_scene_linear,
    make_twenty_percent_chromatic_frame_linear,
)

SHARMA_FILE = Path(__file__).parent / "fixtures" / "sharma_ciede2000_testdata.txt"


def _load_sharma_34_pairs() -> list[tuple[np.ndarray, np.ndarray, float]]:
    rows = []
    for line in SHARMA_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        vals = [float(x) for x in line.split()]
        assert len(vals) == 7
        rows.append((np.array(vals[0:3]), np.array(vals[3:6]), vals[6]))
    return rows


def _make_verified_absent_bundle() -> ProtectionBundle:
    return ProtectionBundle(
        entries={
            cat: ProtectionEntry(
                category=cat,
                state=ProtectionState.VERIFIED_ABSENT,
                absence_evidence=f"Synthetic test scene contains no {cat} element by construction.",
                absence_verifier="synthetic_fixture_verifier",
            )
            for cat in MANDATORY_PROTECTION_CATEGORIES
        }
    )


def test_perceptual_analysis_rejects_scene_linear():
    buf = make_buffer(
        np.full((8, 8, 3), 0.18, dtype=np.float32),
        color_space="ACEScg", primaries="AP1", transfer_function="linear",
        encoding_range=EncodingRange.SCENE_UNBOUNDED, scene_display_state=SceneDisplayState.SCENE_REFERRED,
        profile_category=ProfileCategory.SCENE_LINEAR, pipeline_path=PipelinePath.SCENE_REFERRED,
    )
    with pytest.raises(InvalidColorSpaceStateError):
        analyze_palette_and_saliency(buf)
    with pytest.raises(InvalidColorSpaceStateError):
        display_buffer_to_linear_rec709(buf)


def test_bt1886_double_linearization_blocked_and_black_offset_tracked():
    disp = make_buffer(
        np.full((8, 8, 3), 0.0, dtype=np.float32),
        color_space="Rec.1886 Rec.709 - Display", primaries="BT.709", transfer_function="BT.1886_EOTF",
        encoding_range=EncodingRange.DISPLAY_0_1, scene_display_state=SceneDisplayState.DISPLAY_REFERRED,
        profile_category=ProfileCategory.SDR, pipeline_path=PipelinePath.SAFE_SDR,
    )
    spec_raw = DisplaySpec(l_w_nits=100.0, l_b_nits=0.05, subtract_black_offset=False)
    lin_raw = display_buffer_to_linear_rec709(disp, spec_raw)
    assert lin_raw.flags.black_offset_normalized is False
    assert np.allclose(lin_raw.data, 0.0005, atol=1e-6)
    with pytest.raises(DoubleTransformError):
        display_buffer_to_linear_rec709(lin_raw, spec_raw)

    spec_norm = DisplaySpec(l_w_nits=100.0, l_b_nits=0.05, subtract_black_offset=True)
    lin_norm = display_buffer_to_linear_rec709(disp, spec_norm)
    assert lin_norm.flags.black_offset_normalized is True
    assert np.allclose(lin_norm.data, 0.0, atol=1e-7)


def test_oklab_roundtrip_neutral_and_ottosson_reference():
    # Neutral grays MUST give a == 0, b == 0
    grays = np.array([[0.0, 0.0, 0.0], [0.18, 0.18, 0.18], [0.5, 0.5, 0.5], [1.0, 1.0, 1.0]])
    ok = linear_rec709_to_oklab(grays)
    assert np.allclose(ok[:, 1:3], 0.0, atol=1e-6)
    assert np.allclose(oklab_to_linear_rec709(ok), grays, atol=1e-10)

    # Cross-check against colour-science XYZ_to_Oklab
    rgb = np.array([[0.8, 0.2, 0.1], [0.12634, 0.58813, 0.07131], [0.05, 0.4, 0.9]])
    ours = linear_rec709_to_oklab(rgb)
    xyz = linear_rec709_to_xyz_d65(rgb)
    ref_colour = colour.XYZ_to_Oklab(xyz)
    assert np.max(np.abs(ours - ref_colour)) < 5e-4

    # Direct Linear->XYZ->CIELAB white point maps to (100, 0, 0)
    lab_w = linear_rec709_to_cielab(np.array([1.0, 1.0, 1.0]))
    assert np.allclose(lab_w, [100.0, 0.0, 0.0], atol=1e-10)


def test_sharma_ciede2000_all_34_published_pairs():
    pairs = _load_sharma_34_pairs()
    assert len(pairs) == 34
    max_err = 0.0
    max_err_vs_colour = 0.0
    for idx, (lab1, lab2, expected) in enumerate(pairs, start=1):
        got = float(ciede2000(lab1, lab2))
        ref_colour = float(colour.delta_E(lab1, lab2, method="CIE 2000"))
        err = abs(got - expected)
        err_c = abs(got - ref_colour)
        max_err = max(max_err, err)
        max_err_vs_colour = max(max_err_vs_colour, err_c)
        assert err < 1e-4, f"Sharma pair {idx} failed: got={got:.6f}, expected={expected:.4f}"
    assert max_err < 6e-5
    assert max_err_vs_colour < 1e-10


@given(
    rgb=st.tuples(
        st.floats(min_value=0.0, max_value=1.0),
        st.floats(min_value=0.0, max_value=1.0),
        st.floats(min_value=0.0, max_value=1.0),
    )
)
@settings(max_examples=80, deadline=None)
def test_oklab_roundtrip_property(rgb: tuple[float, float, float]):
    x = np.array(rgb, dtype=np.float64)
    assert np.allclose(oklab_to_linear_rec709(linear_rec709_to_oklab(x)), x, atol=1e-7)


def test_mandatory_gamut_falsification_l075_c019_h140():
    # Exact falsification point from MEHTAR spec!
    lch = np.array([0.75, 0.19, 140.0], dtype=np.float64)
    lin_rgb = oklch_to_linear_rec709(lch)
    c_max = c_max_rec709_scalar(0.75, 140.0)
    assert np.allclose(lin_rgb, [0.12634, 0.58813, 0.07131], atol=5e-4)
    assert abs(c_max - 0.24144) < 5e-4

    # Create full patch image of this healthy color -> MUST NOT be flagged as defect!
    patch = np.broadcast_to(lin_rgb, (32, 32, 3)).copy()
    c_rel, _, _ = relative_chroma_rec709(patch)
    assert 0.77 < float(c_rel[0, 0]) < 0.80

    res = detect_gamut_pressure(patch, semantic_concern_mask=np.ones((32, 32)))
    assert res.evidence_summary["candidate_pixels_flagged"] == 0
    assert not np.any(res.candidate_mask)

    # Flat intentional graphic near boundary also NOT flagged as defect!
    vivid = np.broadcast_to(np.array([0.99, 0.01, 0.01]), (32, 32, 3)).copy()
    res_flat = detect_gamut_pressure(
        vivid, semantic_concern_mask=np.ones((32, 32)), is_intentional_flat_graphic=True
    )
    assert res_flat.evidence_summary["candidate_pixels_flagged"] == 0


def test_palette_full_frame_shares_small_logo_and_synthetic_scenes():
    # 1. Exact 20% chromatic / 80% achromatic frame!
    twenty = make_twenty_percent_chromatic_frame_linear(100, 100)
    tbuf = make_buffer(
        twenty, color_space="Rec.709", primaries="BT.709", transfer_function="linear",
        encoding_range=EncodingRange.DISPLAY_0_1, scene_display_state=SceneDisplayState.DISPLAY_REFERRED,
        profile_category=ProfileCategory.SDR, pipeline_path=PipelinePath.SAFE_SDR,
    )
    tres = analyze_palette_and_saliency(tbuf, num_bins=36)
    assert abs(tres.chromatic_total_share - 0.20) < 1e-6
    assert abs(tres.achromatic_share - 0.80) < 1e-6
    assert abs(float(np.sum(tres.area_share_per_bin)) - 0.20) < 1e-6
    assert tres.semantic_weight_status == "NOT_ASSESSED"
    assert tres.saliency_summary["gaze_guidance_status"] == "NOT_ASSESSED"

    # 2. Small brand logo (<1% area) preserved, NEVER pruned!
    logo_img, logo_mask, _ = make_small_logo_scene_linear(128, 128, 10)
    lbuf = make_buffer(
        logo_img, color_space="Rec.709", primaries="BT.709", transfer_function="linear",
        encoding_range=EncodingRange.DISPLAY_0_1, scene_display_state=SceneDisplayState.DISPLAY_REFERRED,
        profile_category=ProfileCategory.SDR, pipeline_path=PipelinePath.SAFE_SDR,
    )
    lres = analyze_palette_and_saliency(lbuf, num_bins=36, style_profile="luxury")
    assert len(lres.rare_or_outlier_bins) >= 1
    assert all(b["pruned"] is False for b in lres.rare_or_outlier_bins)
    assert lres.style_profile_advisory["enforced_on_brand"] is False

    # 3. High-key pastel, foggy, diverse skin tones, intentional neon all run cleanly
    for name, arr in [
        ("high_key_pastel", make_high_key_pastel(64, 64)),
        ("foggy", make_foggy_atmospheric(64, 64)),
        ("skin_tones", make_diverse_skin_tones_linear(64, 96)),
        ("neon", make_intentional_neon_scene_linear(64, 64)[0]),
    ]:
        b = make_buffer(
            arr, color_space="Rec.709", primaries="BT.709", transfer_function="linear",
            encoding_range=EncodingRange.DISPLAY_0_1, scene_display_state=SceneDisplayState.DISPLAY_REFERRED,
            profile_category=ProfileCategory.SDR, pipeline_path=PipelinePath.SAFE_SDR,
        )
        r = analyze_palette_and_saliency(b)
        assert abs(r.chromatic_total_share + r.achromatic_share - 1.0) < 1e-6, name

    # 4. Neutral monochrome frame -> ACHROMATIC_NEUTRAL
    neut = make_neutral_monochrome_frame_linear(64, 64)
    nbuf = make_buffer(
        neut, color_space="Rec.709", primaries="BT.709", transfer_function="linear",
        encoding_range=EncodingRange.DISPLAY_0_1, scene_display_state=SceneDisplayState.DISPLAY_REFERRED,
        profile_category=ProfileCategory.SDR, pipeline_path=PipelinePath.SAFE_SDR,
    )
    nres = analyze_palette_and_saliency(nbuf)
    assert nres.harmony_advisory["status"] == "ACHROMATIC_NEUTRAL"


def test_protection_bundle_strict_validation_and_bit_exact_passthrough():
    img = np.full((32, 32, 3), np.array([0.99, 0.02, 0.02], dtype=np.float32), dtype=np.float32)
    buf = make_buffer(
        img, color_space="Rec.709", primaries="BT.709", transfer_function="linear",
        encoding_range=EncodingRange.DISPLAY_0_1, scene_display_state=SceneDisplayState.DISPLAY_REFERRED,
        frame_index=3, pts=300, profile_category=ProfileCategory.SDR, pipeline_path=PipelinePath.SAFE_SDR,
    )
    sem_mask = np.ones((32, 32), dtype=np.float32)
    pressure = detect_gamut_pressure(img, semantic_concern_mask=sem_mask)
    assert pressure.evidence_summary["candidate_pixels_flagged"] > 0

    # 1. Without explicit approval -> BLOCKED
    with pytest.raises(ProtectionBlockedError):
        apply_controlled_gamut_map_op(buf, pressure, _make_verified_absent_bundle(), explicit_operator_approval=False)

    # 2. With UNKNOWN bundle -> BLOCKED
    with pytest.raises(ProtectionBlockedError):
        apply_controlled_gamut_map_op(buf, pressure, make_all_unknown_bundle(), explicit_operator_approval=True)

    # 3. Bare verified=True without mask or absence evidence -> REJECTED!
    bad_entries = _make_verified_absent_bundle().entries.copy()
    bad_entries["logo"] = ProtectionEntry(category="logo", state=ProtectionState.VERIFIED_PRESENT, verified=True)
    with pytest.raises(InvalidMaskError):
        ProtectionBundle(entries=bad_entries).validate_for_frame(buf.timing)

    # 4. NaN / shape / frame mismatch masks -> REJECTED!
    nan_mask = np.zeros((32, 32), dtype=np.float32)
    nan_mask[0, 0] = np.nan
    bad_entries["logo"] = ProtectionEntry(
        category="logo",
        state=ProtectionState.VERIFIED_PRESENT,
        mask_spec=ProtectionMaskSpec(nan_mask, "synth", "manual", "qa", 3, 300, 1.0),
    )
    with pytest.raises(InvalidMaskError):
        ProtectionBundle(entries=bad_entries).validate_for_frame(buf.timing)

    # 5. Valid partial protection mask -> fully protected pixels BIT-EXACT identical to host!
    good_mask = np.zeros((32, 32), dtype=np.float32)
    good_mask[:16, :16] = 1.0
    good_mask[16:20, :16] = 0.5  # feathered transition
    good_entries = _make_verified_absent_bundle().entries.copy()
    good_entries["logo"] = ProtectionEntry(
        category="logo",
        state=ProtectionState.VERIFIED_PRESENT,
        mask_spec=ProtectionMaskSpec(good_mask, "synthetic_logo", "ground_truth", "qa_suite", 3, 300, 1.0),
    )
    bundle = ProtectionBundle(entries=good_entries)
    out_buf, metrics = apply_controlled_gamut_map_op(
        buf, pressure, bundle, target_c_rel=0.80, explicit_operator_approval=True
    )
    assert metrics["untouched_bit_mismatches"] == 0
    assert np.array_equal(out_buf.data[:16, :16], buf.data[:16, :16])
    assert metrics["protection_bundle"]["tracking_quality"] == "NOT_ASSESSED"
    assert not np.array_equal(out_buf.data[24:, 24:], buf.data[24:, 24:])

    # 6. Moving soft mask delta test
    seq = make_moving_soft_mask_sequence(4, 64, 64)
    delta = evaluate_mask_temporal_delta(seq[0], seq[1])
    assert delta["feathered_fraction_curr"] > 0.0
    assert delta["tracking_quality"] == "NOT_ASSESSED"
    assert 0.0 < delta["soft_iou"] < 1.0


def test_temporal_palette_ema_wrap_cut_and_recomputed_error():
    # 1. 0/360 circular wrap: 355 -> 5 halfway MUST be 0, NOT 180!
    mid = circular_ema_angle_deg(355.0, 5.0, 0.5)
    assert mid == pytest.approx(0.0, abs=1e-9)

    # 2. Real-time EMA depends on dt (seconds), NOT frame count!
    bins = (np.arange(36, dtype=np.float64) + 0.5) * 10.0
    area_a = np.zeros(36); area_a[0] = 0.20  # 20% at 5 deg
    cw_a = np.zeros(36); cw_a[0] = 0.04
    area_b = np.zeros(36); area_b[2] = 0.20  # 20% at 25 deg
    cw_b = np.zeros(36); cw_b[2] = 0.04

    t_24fps = TemporalPaletteTracker(tau_sec=1.0, cut_l1_threshold=1.5)
    t_48fps = TemporalPaletteTracker(tau_sec=1.0, cut_l1_threshold=1.5)
    t_24fps.update(timestamp_sec=0.0, bin_centers_deg=bins, area_share_per_bin=area_a, chroma_weighted_hist=cw_a, achromatic_share=0.80)
    t_48fps.update(timestamp_sec=0.0, bin_centers_deg=bins, area_share_per_bin=area_a, chroma_weighted_hist=cw_a, achromatic_share=0.80)

    # Advance 0.5 sec: 1 step at 0.5s vs 2 steps at 0.25s -> identical EMA!
    r1 = t_24fps.update(timestamp_sec=0.5, bin_centers_deg=bins, area_share_per_bin=area_b, chroma_weighted_hist=cw_b, achromatic_share=0.80)
    t_48fps.update(timestamp_sec=0.25, bin_centers_deg=bins, area_share_per_bin=area_b, chroma_weighted_hist=cw_b, achromatic_share=0.80)
    r2 = t_48fps.update(timestamp_sec=0.5, bin_centers_deg=bins, area_share_per_bin=area_b, chroma_weighted_hist=cw_b, achromatic_share=0.80)
    assert np.allclose(r1["ema_area_share_per_bin"], r2["ema_area_share_per_bin"], atol=1e-12)
    assert abs(r1["chromatic_area_share_of_frame"] - 0.20) < 1e-12  # NEVER 1.0!

    # Recomputed harmony error MUST match active_template & reported_angle_deg!
    check_err = evaluate_harmony_error_at_angle(
        bins, t_24fps.state.ema_cw_hist, r1["active_template"], r1["reported_angle_deg"]
    )
    assert r1["recomputed_error_deg"] == pytest.approx(check_err, abs=1e-12)

    # 3. Cut reset clears previous shot completely
    area_c = np.zeros(36); area_c[18] = 0.20
    cw_c = np.zeros(36); cw_c[18] = 0.04
    rcut = t_24fps.update(timestamp_sec=0.6, bin_centers_deg=bins, area_share_per_bin=area_c, chroma_weighted_hist=cw_c, achromatic_share=0.80, is_cut=True)
    assert rcut["cut_reset"] is True
    assert rcut["ema_area_share_per_bin"][0] == 0.0

    # 4. Missing evidence and neutral frame
    rne = t_24fps.update(timestamp_sec=0.7, bin_centers_deg=bins, area_share_per_bin=area_c, chroma_weighted_hist=cw_c, achromatic_share=0.80, evidence_valid=False)
    assert rne["status"] == "NO_EVIDENCE"
    rneut = t_24fps.update(timestamp_sec=0.8, bin_centers_deg=bins, area_share_per_bin=np.zeros(36), chroma_weighted_hist=np.zeros(36), achromatic_share=1.0, is_cut=True)
    assert rneut["status"] == "ACHROMATIC_NEUTRAL"
