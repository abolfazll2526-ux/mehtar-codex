"""Chapter 1 tests: OCIO, exposure, WB modes, brand logo, S-Log3, highlights, and ACES 1.3 RGC."""

from __future__ import annotations

import colour
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from mehtar_color.color_management.curves import (
    SLOG3_REFERENCE_CODES_10BIT,
    bt1886_eotf,
    slog3_decode,
    slog3_encode,
    srgb_eotf,
)
from mehtar_color.color_management.ocio_manager import (
    ACESCG_LUMA_WEIGHTS,
    MIDDLE_GRAY_REFERENCE,
    OCIOManager,
    apply_linear_exposure,
    apply_white_balance,
    composite_brand_graphic_post_odt,
)
from mehtar_color.color_management.rgc import (
    RGCParams,
    T_RA1_AP0_TO_AP1,
    T_RA2_AP1_TO_AP0,
    apply_rgc_aces2065,
    apply_rgc_acescg,
    rgc_compress_distance,
    rgc_decompress_distance,
)
from mehtar_color.core.buffer import (
    EncodingRange,
    HighlightClass,
    PipelinePath,
    ProfileCategory,
    SceneDisplayState,
    WhiteBalanceMode,
    make_buffer,
)
from mehtar_color.core.exceptions import (
    HighlightReconstructionBlockedError,
    InvalidColorSpaceStateError,
    OCIOConfigError,
    UnknownProfileTransformBlockedError,
)
from mehtar_color.highlight_diagnostics.diagnostics import (
    RAWModelSpec,
    check_core_not_gray_blob,
    diagnose_highlights,
    enforce_camera_subspace_in_acescg,
    reconstruct_raw_highlights_estimated,
)
from mehtar_color.validation_and_evidence.synthetic_scenes import make_synthetic_raw_highlight_frame


def test_ocio_config_validation_and_real_ids():
    mgr = OCIOManager()
    assert mgr.info.config_major_version >= 2
    assert mgr.resolve_colorspace("ACES2065-1") == "ACES2065-1"
    assert mgr.resolve_colorspace("ACEScg") == "ACEScg"
    assert mgr.resolve_colorspace("ACEScct") == "ACEScct"
    assert mgr.resolve_display_view("Rec.1886 Rec.709 - Display", "ACES 1.0 - SDR Video") == (
        "Rec.1886 Rec.709 - Display", "ACES 1.0 - SDR Video"
    )
    with pytest.raises(OCIOConfigError):
        mgr.resolve_colorspace("DefinitelyNotARealColorSpace_XYZ")


def test_ocio_idt_exposure_wb_modes_and_post_odt_logo():
    mgr = OCIOManager()
    # S-Log3 18% gray = 420/1023
    slog3_gray = np.full((8, 8, 3), 420.0 / 1023.0, dtype=np.float32)
    buf = make_buffer(
        slog3_gray,
        color_space="S-Log3 S-Gamut3.Cine",
        primaries="S-Gamut3.Cine",
        transfer_function="S-Log3",
        encoding_range=EncodingRange.FULL,
        scene_display_state=SceneDisplayState.SCENE_REFERRED,
        profile_category=ProfileCategory.LOG,
        pipeline_path=PipelinePath.SCENE_REFERRED,
    )
    ap0 = mgr.apply_idt(buf, "S-Log3 S-Gamut3.Cine", "ACES2065-1")
    cg = mgr.convert_buffer(ap0, "ACEScg")
    cct = mgr.convert_buffer(cg, "ACEScct")
    assert cct.color_space == "ACEScct"
    assert np.allclose(cg.data, 0.18, atol=2e-3)

    # Exposure 2**EV
    exp_p2 = apply_linear_exposure(cg, 2.0)
    exp_m1 = apply_linear_exposure(cg, -1.0)
    assert np.allclose(exp_p2.data, cg.data * 4.0, rtol=1e-6)
    assert np.allclose(exp_m1.data, cg.data * 0.5, rtol=1e-6)

    # White Balance 3 separate modes on non-uniform image
    grad = np.zeros((4, 4, 3), dtype=np.float32)
    grad[:, :2] = [0.18, 0.18, 0.18]
    grad[:, 2:] = [0.50, 0.25, 0.10]
    gbuf = make_buffer(
        grad, color_space="ACEScg", primaries="AP1", transfer_function="linear",
        encoding_range=EncodingRange.SCENE_UNBOUNDED, scene_display_state=SceneDisplayState.SCENE_REFERRED,
        profile_category=ProfileCategory.SCENE_LINEAR, pipeline_path=PipelinePath.SCENE_REFERRED,
    )
    gains = (1.6, 1.0, 0.7)
    wb_raw = apply_white_balance(gbuf, gains, WhiteBalanceMode.RAW_GAIN)
    wb_mid = apply_white_balance(gbuf, gains, WhiteBalanceMode.PRESERVE_MIDGRAY_LUMINANCE)
    wb_mean = apply_white_balance(gbuf, gains, WhiteBalanceMode.PRESERVE_FRAME_MEAN)

    w = ACESCG_LUMA_WEIGHTS / np.sum(ACESCG_LUMA_WEIGHTS)
    # 1. Raw gain alters 18% gray luminance
    assert not np.isclose(np.dot(wb_raw.data[0, 0], w), MIDDLE_GRAY_REFERENCE, atol=1e-3)
    # 2. Midgray-preserving keeps 18% gray luminance exact!
    assert np.isclose(np.dot(wb_mid.data[0, 0], w), MIDDLE_GRAY_REFERENCE, atol=1e-6)
    # 3. Frame-mean-preserving keeps frame mean luminance exact!
    y_before = float(np.dot(np.mean(gbuf.data, axis=(0, 1)), w))
    y_after = float(np.dot(np.mean(wb_mean.data, axis=(0, 1)), w))
    assert np.isclose(y_after, y_before, atol=1e-6)

    # Post-ODT brand logo compositing preserves exact brand color without tone mapping
    disp = mgr.apply_output_transform(cg, "Rec.1886 Rec.709 - Display", "ACES 1.0 - SDR Video", clamp_display_0_1=True)
    brand_srgb = np.array([0.88, 0.10, 0.31], dtype=np.float32)
    fg = np.broadcast_to(brand_srgb, disp.data.shape).copy()
    alpha = np.zeros(disp.data.shape[:2], dtype=np.float32)
    alpha[2:6, 2:6] = 1.0
    comp = composite_brand_graphic_post_odt(disp, fg, alpha, graphic_transfer="sRGB", target_display_transfer="BT.1886_EOTF")
    # Background pixels with alpha==0 MUST be bit-exact unchanged!
    assert np.array_equal(comp.data[0, 0], disp.data[0, 0])
    # Opaque logo decoded with BT.1886 matches brand sRGB linearized accurately!
    logo_lin, _ = bt1886_eotf(comp.data[3, 3])
    expected_lin = srgb_eotf(brand_srgb)
    assert np.allclose(logo_lin, expected_lin, atol=1e-5)

    # Pre-ODT call blocked!
    with pytest.raises(InvalidColorSpaceStateError):
        composite_brand_graphic_post_odt(cg, fg, alpha)


def test_slog3_reference_and_no_double_normalization():
    for code_10, expected_lin, label in SLOG3_REFERENCE_CODES_10BIT:
        ours = float(slog3_decode(code_10, input_domain="code_10bit"))
        ours_norm = float(slog3_decode(code_10 / 1023.0, input_domain="normalized_0_1"))
        ref_colour = float(colour.models.log_decoding_SLog3(code_10 / 1023.0))
        assert abs(ours - expected_lin) < 1e-6, label
        assert abs(ours - ours_norm) < 1e-12
        assert abs(ours - ref_colour) < 1e-9

    # Explicit proof: Sony full-range code 95 -> 0.0, NOT mistakenly limited-range remapped to 36.2!
    wrong_limited_code = (95.0 - 64.0) / 876.0 * 1023.0
    assert abs(wrong_limited_code - 36.202) < 0.01
    wrong_lin = float(slog3_decode(wrong_limited_code, input_domain="code_10bit"))
    assert wrong_lin < -0.005  # clearly broken negative reflectance
    assert abs(float(slog3_decode(95.0, input_domain="code_10bit")) - 0.0) < 1e-12

    # Round-trip across full range
    lin_vals = np.array([0.0, 0.005, 0.01125, 0.05, 0.18, 0.90, 4.0, 16.0])
    assert np.allclose(slog3_decode(slog3_encode(lin_vals)), lin_vals, atol=1e-11)

    # Guard against passing 10-bit integer codes into normalized_0_1 domain
    with pytest.raises(InvalidColorSpaceStateError):
        slog3_decode(np.array([95.0, 420.0]), input_domain="normalized_0_1")


def test_aces_rgc_exact_equations_and_ocio_cross_check():
    # 1. Cross-check T_RA1 / T_RA2 matrices with OCIO AP0 -> AP1
    mgr = OCIOManager()
    rng = np.random.default_rng(7)
    ap0_pts = rng.uniform(-0.1, 4.0, size=(32, 32, 3)).astype(np.float32)
    ocio_ap1, _, _ = mgr.convert_array(ap0_pts, "ACES2065-1", "ACEScg")
    our_ap1 = ap0_pts.astype(np.float64) @ T_RA1_AP0_TO_AP1.T
    assert np.max(np.abs(our_ap1 - ocio_ap1)) < 5e-5
    assert np.allclose(T_RA1_AP0_TO_AP1 @ T_RA2_AP1_TO_AP0, np.eye(3), atol=1e-14)

    # 2. Mandatory boundary: d == l -> dc == 1.0 EXACTLY
    p = RGCParams.official()
    dc_at_l = rgc_compress_distance(np.array(p.limit), p)
    assert np.allclose(dc_at_l, np.ones(3), atol=1e-14)

    # 3. Mandatory boundary: A == 0 and A < 0
    edge_pts = np.array([
        [0.0, 0.0, 0.0],
        [-0.5, -1.0, -2.0],
        [-0.2, -0.2, -0.2],
        [1.0, 0.0, -0.35],  # d_B = 1.35 > l_B=1.312 -> MUST remain slightly negative!
    ], dtype=np.float64)
    out_edge, _ = apply_rgc_acescg(edge_pts, p)
    assert np.all(np.isfinite(out_edge))
    assert np.allclose(out_edge[0], 0.0, atol=1e-15)
    assert out_edge[3, 2] < 0.0  # ACES 1.3 does NOT require removing all negatives!

    # 4. Inverse Equation 4b round-trip within valid band [t, t + s)
    s = p.scale_s()
    d_valid = np.array([p.threshold[0] + 0.02, p.threshold[1] + 0.10, p.threshold[2] + 0.05])
    dc_fwd = rgc_compress_distance(d_valid, p)
    assert np.all(dc_fwd < np.array(p.threshold) + s)
    d_inv = rgc_decompress_distance(dc_fwd, p)
    assert np.allclose(d_inv, d_valid, atol=1e-12)

    # 5. Direct comparison of our hand-written ACES 1.3 RGC against OCIO's official built-in Look!
    test_ap0 = np.array([
        [[0.18, 0.18, 0.18], [0.50, 0.25, 0.10], [0.02, 0.05, 2.50]],
        [[3.00, 0.01, 0.02], [0.01, 2.80, 0.01], [0.10, 0.10, 0.10]],
        [[1.00, -0.05, 0.02], [0.00, 0.00, 0.00], [0.80, 0.12, 0.04]],
    ], dtype=np.float32)
    ocio_rgc, _, _ = mgr.apply_look_array(test_ap0, "ACES2065-1", "ACES 1.3 Reference Gamut Compression")
    our_rgc, _ = apply_rgc_aces2065(test_ap0, p)
    max_diff = float(np.max(np.abs(our_rgc - ocio_rgc)))
    assert max_diff < 5e-5, f"RGC mismatch vs OCIO Look: {max_diff}"

    # 6. Official vs parametric creative separation
    p_art = RGCParams.parametric_creative((0.75, 0.75, 0.75), (1.20, 1.25, 1.35), 1.4)
    assert p.is_official_standard is True and p.to_dict()["transform_id"] is not None
    assert p_art.is_official_standard is False and p_art.to_dict()["transform_id"] is None


@given(
    scale=st.floats(min_value=0.05, max_value=10.0),
    rgb=st.tuples(
        st.floats(min_value=0.05, max_value=2.0),
        st.floats(min_value=-0.3, max_value=2.0),
        st.floats(min_value=-0.3, max_value=2.0),
    ),
)
@settings(max_examples=80, deadline=None)
def test_rgc_exposure_invariance_property(scale: float, rgb: tuple[float, float, float]):
    x = np.array(rgb, dtype=np.float64)
    lhs, _ = apply_rgc_acescg(scale * x)
    rhs_base, _ = apply_rgc_acescg(x)
    assert np.allclose(lhs, scale * rhs_base, rtol=1e-10, atol=1e-10)


def test_highlight_diagnostics_and_raw_reconstruction():
    # 1. ACEScg 0.98 and 2.5 are VALID linear values, NOT sensor saturation!
    cg_arr = np.array([[[0.18, 0.18, 0.18], [0.98, 0.98, 0.98], [2.5, 1.8, 0.9], [12.0, 11.0, 10.0]]], dtype=np.float32)
    cg_buf = make_buffer(
        cg_arr, color_space="ACEScg", primaries="AP1", transfer_function="linear",
        encoding_range=EncodingRange.SCENE_UNBOUNDED, scene_display_state=SceneDisplayState.SCENE_REFERRED,
        profile_category=ProfileCategory.LOG, pipeline_path=PipelinePath.SCENE_REFERRED,
        flags=__import__("mehtar_color.core.buffer", fromlist=["TransformFlags"]).TransformFlags(idt_applied=True, linearized=True),
    )
    rep = diagnose_highlights(cg_buf)
    assert rep.counts[HighlightClass.HARD_CLIP.value] == 0
    assert rep.acescg_gt_098_not_clipped_count == 3
    assert rep.acescg_gt_100_valid_linear_count == 2
    assert rep.reconstruction_allowed is False

    # 2. UNKNOWN profile -> probabilistic only
    unk_buf = make_buffer(
        np.full((4, 4, 3), 1.0, dtype=np.float32),
        color_space="UNKNOWN", primaries="UNKNOWN", transfer_function="UNKNOWN",
        encoding_range=EncodingRange.UNKNOWN, scene_display_state=SceneDisplayState.UNKNOWN,
        profile_category=ProfileCategory.UNKNOWN, pipeline_path=PipelinePath.BLOCKED_UNKNOWN,
        raw_encoding_ceiling=1.0,
    )
    rep_unk = diagnose_highlights(unk_buf)
    assert rep_unk.counts[HighlightClass.PROBABLE_CHANNEL_CLIP.value] == 16
    assert rep_unk.counts[HighlightClass.HARD_CLIP.value] == 0

    # 3. Valid RAW model -> pre-matrix linear estimation, subspace consistency, and NO gray-blob core!
    raw_frame = make_synthetic_raw_highlight_frame(64, 64)
    cam_to_aces = np.array([
        [0.92, 0.06, 0.02],
        [0.04, 0.90, 0.06],
        [0.01, 0.05, 0.94],
    ], dtype=np.float64)
    model = RAWModelSpec(
        sensor_black_level=(0.0, 0.0, 0.0),
        sensor_white_level=(4095.0, 4095.0, 4095.0),
        white_balance_gains=(1.2, 1.0, 1.5),
        camera_to_acescg_matrix=cam_to_aces,
        model_name="SyntheticRAW_12bit",
        is_native_sensor_bayer_or_raw=True,
    )
    aces_est, clipped_mask, info = reconstruct_raw_highlights_estimated(raw_frame, model)
    assert info["status"] == "ESTIMATED_NOT_DEFINITIVE"
    assert info["partial_clipped_pixels_estimated"] > 0
    hard_core = np.all(clipped_mask, axis=-1)
    orig_core_aces = ((raw_frame / 4095.0) * np.array([1.2, 1.0, 1.5])) @ cam_to_aces.T
    blob_check = check_core_not_gray_blob(orig_core_aces, aces_est, hard_core)
    assert blob_check["passed"] is True

    # Invertible subspace projection preserves unclipped camera channels exactly!
    known_cam = (raw_frame / 4095.0) * np.array([1.2, 1.0, 1.5])
    perturbed = aces_est + 0.08
    proj, sub_info = enforce_camera_subspace_in_acescg(perturbed, known_cam, clipped_mask, model)
    assert sub_info["max_unclipped_channel_deviation"] < 1e-12
    assert np.all(np.isfinite(proj))

    # Encoded RGB masquerading as RAW -> BLOCKED!
    bad_model = RAWModelSpec(
        (0, 0, 0), (4095, 4095, 4095), (1, 1, 1), cam_to_aces, "EncodedRGB", is_native_sensor_bayer_or_raw=False
    )
    with pytest.raises(HighlightReconstructionBlockedError):
        reconstruct_raw_highlights_estimated(raw_frame, bad_model)
