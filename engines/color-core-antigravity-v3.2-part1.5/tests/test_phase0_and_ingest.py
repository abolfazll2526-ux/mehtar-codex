"""Phase 0 & Ingest / Profile Audit tests."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from mehtar_color.core.buffer import (
    EncodingRange,
    PipelinePath,
    ProfileCategory,
    SceneDisplayState,
    make_buffer,
)
from mehtar_color.core.exceptions import (
    AggressiveInverseODTBlockedError,
    DoubleTransformError,
    InvalidColorSpaceStateError,
    UnknownProfileTransformBlockedError,
)
from mehtar_color.core.utils import compute_file_sha256
from mehtar_color.decode_encode.ffmpeg_io import (
    encode_raw_yuv10_to_codec,
    make_synthetic_yuv444p10le_patch_bytes,
)
from mehtar_color.ingest.profile_audit import (
    audit_media_profile,
    block_aggressive_inverse_odt,
    build_range_contract,
    require_destructive_transform_allowed,
)
from mehtar_color.color_management.ocio_manager import OCIOManager
from mehtar_color.color_management.rgc import apply_rgc_to_buffer


def test_color_buffer_contract_and_immutability():
    arr = np.full((16, 24, 3), 0.18, dtype=np.float32)
    buf = make_buffer(
        arr,
        color_space="ACEScg",
        primaries="AP1",
        transfer_function="linear",
        encoding_range=EncodingRange.SCENE_UNBOUNDED,
        scene_display_state=SceneDisplayState.SCENE_REFERRED,
        source_path="/tmp/fake_clip.mov",
        source_sha256="abc123",
        frame_index=7,
        pts=7007,
        pts_time_sec=7007 / 24000,
        time_base="1/24000",
        fps="24000/1001",
        profile_category=ProfileCategory.LOG,
        pipeline_path=PipelinePath.SCENE_REFERRED,
    )
    assert not buf.data.flags.writeable
    with pytest.raises(ValueError):
        buf.data[0, 0, 0] = 0.5
    assert buf.timing.pts == 7007
    assert buf.timing.fps == "24000/1001"
    assert abs(buf.timing.fps_float - 23.976023976) < 1e-6
    assert buf.timing.width == 24 and buf.timing.height == 16
    assert buf.timing.source_sha256 == "abc123"
    md = buf.metadata_dict()
    assert md["color_space"] == "ACEScg"
    assert md["primaries"] == "AP1"
    assert md["scene_display_state"] == "SCENE_REFERRED"


def test_double_transform_prevention():
    mgr = OCIOManager()
    buf = make_buffer(
        np.full((8, 8, 3), 0.41, dtype=np.float32),
        color_space="S-Log3 S-Gamut3.Cine",
        primaries="S-Gamut3.Cine",
        transfer_function="S-Log3",
        encoding_range=EncodingRange.FULL,
        scene_display_state=SceneDisplayState.SCENE_REFERRED,
        profile_category=ProfileCategory.LOG,
        pipeline_path=PipelinePath.SCENE_REFERRED,
    )
    acescg = mgr.apply_idt(buf, "S-Log3 S-Gamut3.Cine", "ACEScg")
    with pytest.raises(DoubleTransformError):
        mgr.apply_idt(acescg, "S-Log3 S-Gamut3.Cine", "ACEScg")

    acescg_rgc = apply_rgc_to_buffer(acescg)
    with pytest.raises(DoubleTransformError):
        apply_rgc_to_buffer(acescg_rgc)

    disp = mgr.apply_output_transform(acescg_rgc, "Rec.1886 Rec.709 - Display", "ACES 1.0 - SDR Video")
    with pytest.raises(DoubleTransformError):
        mgr.apply_output_transform(disp, "Rec.1886 Rec.709 - Display", "ACES 1.0 - SDR Video")


def test_range_contract_separation():
    lim10 = build_range_contract(EncodingRange.LIMITED, 10)
    full10 = build_range_contract(EncodingRange.FULL, 10)
    assert lim10.luma_min_code == 64 and lim10.luma_max_code == 940
    assert lim10.chroma_center_code == 512 and lim10.chroma_scale == 896
    assert lim10.valid_sdi_max_code == 1019
    assert full10.luma_min_code == 0 and full10.luma_max_code == 1023


def test_profile_audit_real_ffprobe_and_conflict_advisory(tmp_path: Path):
    raw_bytes, w, h, _ = make_synthetic_yuv444p10le_patch_bytes()
    # 1. File named 'camera_slog3_test.mkv' but tagged bt709 -> conflict MUST become ADVISORY and UNKNOWN!
    conflict_file = tmp_path / "camera_slog3_test.mkv"
    encode_raw_yuv10_to_codec(
        raw_bytes, w, h, conflict_file, codec="ffv1",
        color_range="tv", color_primaries="bt709", color_transfer="bt709", color_space="bt709",
    )
    sha_before = compute_file_sha256(conflict_file)
    audit = audit_media_profile(conflict_file)
    sha_after = compute_file_sha256(conflict_file)
    assert sha_before == sha_after
    assert audit.input_unmodified is True
    assert audit.profile_category == ProfileCategory.UNKNOWN
    assert audit.pipeline_path == PipelinePath.BLOCKED_UNKNOWN
    assert any(a.code == "PROFILE_CUE_CONFLICT" and a.severity == "ADVISORY" for a in audit.advisories)
    with pytest.raises(UnknownProfileTransformBlockedError):
        require_destructive_transform_allowed(audit)

    # 2. Cleanly tagged SDR file -> SAFE_SDR, aggressive inverse ODT FORBIDDEN!
    sdr_file = tmp_path / "graded_delivery.mkv"
    encode_raw_yuv10_to_codec(
        raw_bytes, w, h, sdr_file, codec="ffv1",
        color_range="tv", color_primaries="bt709", color_transfer="bt709", color_space="bt709",
    )
    sdr_audit = audit_media_profile(sdr_file)
    assert sdr_audit.profile_category == ProfileCategory.SDR
    assert sdr_audit.pipeline_path == PipelinePath.SAFE_SDR
    with pytest.raises(AggressiveInverseODTBlockedError):
        block_aggressive_inverse_odt(sdr_audit)

    # 3. Filename-only slog3 with NO color tags -> UNKNOWN (filename alone NEVER authorizes IDT!)
    fake_probe = {
        "streams": [{"codec_type": "video", "codec_name": "ffv1", "pix_fmt": "yuv444p10le", "width": w, "height": h}],
        "format": {"tags": {}},
    }
    fn_only = audit_media_profile(conflict_file, ffprobe_data_override=fake_probe)
    assert fn_only.profile_category == ProfileCategory.UNKNOWN
    assert fn_only.destructive_transform_allowed is False

    # 4. HLG tagged file -> SCENE_REFERRED
    hlg_probe = {
        "streams": [{"codec_type": "video", "codec_name": "ffv1", "pix_fmt": "yuv444p10le",
                     "color_transfer": "arib-std-b67", "color_primaries": "bt2020", "color_space": "bt2020nc",
                     "color_range": "tv", "width": w, "height": h}],
        "format": {"tags": {}},
    }
    hlg_audit = audit_media_profile(sdr_file, ffprobe_data_override=hlg_probe)
    assert hlg_audit.profile_category == ProfileCategory.HLG
    assert hlg_audit.pipeline_path == PipelinePath.SCENE_REFERRED
    require_destructive_transform_allowed(hlg_audit)


def test_corrupted_profile_audit_missing_file():
    with pytest.raises(FileNotFoundError):
        audit_media_profile("/tmp/definitely_missing_mehtar_clip_12345.mov")


def test_linear_op_rejects_display_buffer():
    from mehtar_color.color_management.ocio_manager import apply_linear_exposure

    disp = make_buffer(
        np.full((4, 4, 3), 0.5, dtype=np.float32),
        color_space="Rec.1886 Rec.709 - Display",
        primaries="BT.709",
        transfer_function="BT.1886_EOTF",
        encoding_range=EncodingRange.DISPLAY_0_1,
        scene_display_state=SceneDisplayState.DISPLAY_REFERRED,
        profile_category=ProfileCategory.SDR,
        pipeline_path=PipelinePath.SAFE_SDR,
    )
    with pytest.raises(InvalidColorSpaceStateError):
        apply_linear_exposure(disp, 1.0)
