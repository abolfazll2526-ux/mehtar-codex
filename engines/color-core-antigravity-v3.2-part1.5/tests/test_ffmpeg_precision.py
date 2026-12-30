"""End-to-end FFmpeg / libzimg / codec precision tests (Chapter 1, Section 5)."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from mehtar_color.decode_encode.ffmpeg_io import (
    SUPERWHITE_TEST_CODES_10BIT,
    decode_frame_to_buffer,
    encode_raw_yuv10_to_codec,
    encode_rgb_sdr_rec709,
    get_path_status,
    make_synthetic_yuv444p10le_patch_bytes,
    pack_gbrpf32le,
    probe_ffmpeg_capabilities,
    probe_superwhite_paths,
    rgb_bt709_to_yuv10_limited,
    set_path_enabled,
    unpack_gbrpf32le,
    yuv10_limited_to_rgb_bt709,
)


def test_gbrpf32le_planar_roundtrip_asymmetric():
    # Strongly asymmetric R, G, B channels prove G,B,R planar order is exact!
    rgb = np.zeros((4, 6, 3), dtype=np.float32)
    rgb[..., 0] = 0.91  # R
    rgb[..., 1] = 0.13  # G
    rgb[..., 2] = 0.57  # B
    packed = pack_gbrpf32le(rgb)
    # First plane in gbrpf32le MUST be G (0.13)
    first_val = np.frombuffer(packed[:4], dtype="<f4")[0]
    assert abs(float(first_val) - 0.13) < 1e-7
    unpacked = unpack_gbrpf32le(packed, 4, 6)
    assert np.array_equal(rgb, unpacked)


def test_raw_bt709_limited_10bit_math_unclamped():
    y_codes = np.array([64, 502, 940, 960, 980, 1000, 1019], dtype=np.float64)
    cb = np.full_like(y_codes, 512.0)
    cr = np.full_like(y_codes, 512.0)
    rgb, stats = yuv10_limited_to_rgb_bt709(y_codes, cb, cr)
    expected = (y_codes - 64.0) / 876.0
    assert np.allclose(rgb[:, 0], expected, atol=1e-12)
    assert np.allclose(rgb[:, 1], expected, atol=1e-12)
    assert np.allclose(rgb[:, 2], expected, atol=1e-12)
    assert stats["clamped"] is False
    assert stats["count_gt_1"] == 4 * 3  # codes 960,980,1000,1019 across R,G,B!
    assert abs(stats["global_max"] - (1019.0 - 64.0) / 876.0) < 1e-12

    # Round-trip back to limited 10-bit codes
    y_rt, cb_rt, cr_rt, _ = rgb_bt709_to_yuv10_limited(rgb)
    assert np.allclose(y_rt, y_codes, atol=1e-10)
    assert np.allclose(cb_rt, 512.0, atol=1e-10)
    assert np.allclose(cr_rt, 512.0, atol=1e-10)


def test_ffmpeg_ffv1_prores_superwhites_and_path_probe(tmp_path: Path):
    caps = probe_ffmpeg_capabilities()
    assert caps["has_ffv1"] and caps["has_prores_ks"] and caps["has_zscale"]

    res = probe_superwhite_paths(work_dir=tmp_path, codes=SUPERWHITE_TEST_CODES_10BIT)
    # Raw Python FFV1 MUST be bit-exact (0 code error)!
    ffv1_raw = res["codecs"]["ffv1"]["raw_python_path"]
    assert ffv1_raw["passed"] is True
    assert ffv1_raw["max_code_error"] == 0.0

    # ProRes 4444 & HQ raw Python MUST preserve super-whites (>1.05 normalized)
    assert res["codecs"]["prores_4444"]["raw_python_path"]["passed"] is True
    assert res["codecs"]["prores_hq"]["raw_python_path"]["passed"] is True

    # Verify probe updated path registry accurately (and re-enable nothing falsely!)
    status = get_path_status()
    assert status["raw_python_yuv10"]["enabled"] is True
    # Record whether zscale passed or was automatically disabled!
    assert isinstance(status["zscale_yuv10"]["enabled"], bool)
    # Ensure FFV1 decode_frame_to_buffer preserves super-white & timing
    ffv1_path = res["codecs"]["ffv1"]["file"]
    buf = decode_frame_to_buffer(ffv1_path, frame_index=0)
    assert buf.metadata_extra["raw_y_code_max"] == 1019
    assert buf.metadata_extra["pre_clamp_stats"]["global_max"] > 1.08
    # Restore registry note untouched
    set_path_enabled("raw_python_yuv10", status["raw_python_yuv10"]["enabled"], status["raw_python_yuv10"]["reason"])


def test_sdr_rec709_encode_tags_and_pre_clamp_stats(tmp_path: Path):
    rng = np.random.default_rng(99)
    rgb = rng.uniform(-0.05, 1.12, size=(32, 32, 3)).astype(np.float32)
    out = tmp_path / "sdr_tagged.mkv"
    meta = encode_rgb_sdr_rec709(rgb, out, codec="ffv1", color_range="tv", dither="error_diffusion")
    assert meta["pre_clamp_stats"]["count_negative"] > 0
    assert meta["pre_clamp_stats"]["count_gt_1"] > 0
    assert meta["pre_clamp_stats"]["clamped"] is False
    tags = meta["ffprobe_tags"]
    assert tags["color_range"] == "tv"
    assert tags["color_space"] == "bt709"
    assert tags["color_primaries"] == "bt709"
    assert tags["color_transfer"] == "bt709"
