"""FFmpeg / libzimg high-precision 10-bit & float32 I/O pipeline (Chapter 1, Section 5)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import json
import subprocess
import tempfile
import numpy as np

from ..core.buffer import (
    ColorBuffer,
    EncodingRange,
    ENGINE_VERSION,
    ProfileCategory,
    PipelinePath,
    SceneDisplayState,
    compute_pre_clamp_stats,
    make_buffer,
)
from ..core.exceptions import NumericalPipelineError
from ..core.utils import compute_file_sha256

# Standard ITU-R BT.709 coefficients
BT709_KR = 0.2126
BT709_KB = 0.0722
BT709_KG = 1.0 - BT709_KR - BT709_KB  # 0.7152

# Required test code values from MEHTAR spec
SUPERWHITE_TEST_CODES_10BIT: tuple[int, ...] = (64, 502, 940, 960, 980, 1000, 1019)

# Runtime status registry for paths (failing paths are automatically disabled!)
_PATH_STATUS: dict[str, dict[str, Any]] = {
    "raw_python_yuv10": {"enabled": True, "reason": "untested"},
    "zscale_yuv10": {"enabled": True, "reason": "untested"},
}


def get_path_status() -> dict[str, dict[str, Any]]:
    return {k: dict(v) for k, v in _PATH_STATUS.items()}


def set_path_enabled(path_name: str, enabled: bool, reason: str) -> None:
    _PATH_STATUS[path_name] = {"enabled": enabled, "reason": reason}


# --- gbrpf32le planar packing/unpacking (exact G, B, R order!) ---

def pack_gbrpf32le(rgb: np.ndarray) -> bytes:
    """Pack (H, W, 3) float32 RGB array into FFmpeg planar gbrpf32le bytes (G, B, R order)."""
    arr = np.asarray(rgb, dtype="<f4")
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3), got {arr.shape}")
    g = np.ascontiguousarray(arr[..., 1])
    b = np.ascontiguousarray(arr[..., 2])
    r = np.ascontiguousarray(arr[..., 0])
    return g.tobytes() + b.tobytes() + r.tobytes()


def unpack_gbrpf32le(raw_bytes: bytes, height: int, width: int) -> np.ndarray:
    """Unpack FFmpeg planar gbrpf32le bytes (G, B, R order) into (H, W, 3) float32 RGB."""
    plane_elems = height * width
    expected = plane_elems * 3 * 4
    if len(raw_bytes) != expected:
        raise NumericalPipelineError(
            f"gbrpf32le byte count mismatch: got {len(raw_bytes)}, expected {expected} for {width}x{height}"
        )
    planes = np.frombuffer(raw_bytes, dtype="<f4").reshape(3, height, width)
    g, b, r = planes[0], planes[1], planes[2]
    return np.stack([r, g, b], axis=-1).astype(np.float32, copy=True)


# --- Raw 10-bit BT.709 limited-range YCbCr <-> R'G'B' (unclamped!) ---

def yuv10_limited_to_rgb_bt709(
    y_code: np.ndarray,
    cb_code: np.ndarray,
    cr_code: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Exact 10-bit limited BT.709 YCbCr to non-linear R'G'B' without premature clamping.

    Formulas (mandatory spec):
        Y  = (Ycode - 64) / 876
        Cb = (Cbcode - 512) / 896
        Cr = (Crcode - 512) / 896
    """
    y = (np.asarray(y_code, dtype=np.float64) - 64.0) / 876.0
    cb = (np.asarray(cb_code, dtype=np.float64) - 512.0) / 896.0
    cr = (np.asarray(cr_code, dtype=np.float64) - 512.0) / 896.0

    r = y + 2.0 * (1.0 - BT709_KR) * cr
    b = y + 2.0 * (1.0 - BT709_KB) * cb
    g = y - (2.0 * BT709_KR * (1.0 - BT709_KR) / BT709_KG) * cr - (
        2.0 * BT709_KB * (1.0 - BT709_KB) / BT709_KG
    ) * cb
    rgb = np.stack([r, g, b], axis=-1)
    stats = compute_pre_clamp_stats(rgb, clamped=False).to_dict()
    return rgb, stats


def rgb_bt709_to_yuv10_limited(
    rgb: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Convert non-linear BT.709 R'G'B' (unclamped) to 10-bit limited float codes."""
    arr = np.asarray(rgb, dtype=np.float64)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    y = BT709_KR * r + BT709_KG * g + BT709_KB * b
    cb = (b - y) / (2.0 * (1.0 - BT709_KB))
    cr = (r - y) / (2.0 * (1.0 - BT709_KR))
    y_code = 64.0 + 876.0 * y
    cb_code = 512.0 + 896.0 * cb
    cr_code = 512.0 + 896.0 * cr
    pre_stats = {
        "y_code_min": float(np.min(y_code)),
        "y_code_max": float(np.max(y_code)),
        "cb_code_min": float(np.min(cb_code)),
        "cb_code_max": float(np.max(cb_code)),
        "cr_code_min": float(np.min(cr_code)),
        "cr_code_max": float(np.max(cr_code)),
        "clamped": False,
    }
    return y_code, cb_code, cr_code, pre_stats


def _run_cmd(cmd: list[str], input_bytes: bytes | None = None) -> bytes:
    proc = subprocess.run(
        cmd,
        input=input_bytes,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise NumericalPipelineError(
            f"FFmpeg command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"stderr: {proc.stderr.decode('utf-8', errors='replace')[:1200]}"
        )
    return proc.stdout


def probe_ffmpeg_capabilities() -> dict[str, Any]:
    ver = subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0]
    filters = subprocess.check_output(["ffmpeg", "-hide_banner", "-filters"], text=True, stderr=subprocess.DEVNULL)
    codecs = subprocess.check_output(["ffmpeg", "-hide_banner", "-codecs"], text=True, stderr=subprocess.DEVNULL)
    return {
        "ffmpeg_version": ver,
        "has_zscale": " zscale " in filters,
        "has_colorspace": " colorspace " in filters,
        "has_tonemap": " tonemap " in filters,
        "has_ffv1": " ffv1 " in codecs,
        "has_prores_ks": "prores_ks" in codecs,
        "has_prores": " prores " in codecs,
        "has_rawvideo": " rawvideo " in codecs,
    }


def make_synthetic_yuv444p10le_patch_bytes(
    codes: tuple[int, ...] = SUPERWHITE_TEST_CODES_10BIT,
    patch_w: int = 16,
    patch_h: int = 16,
) -> tuple[bytes, int, int, np.ndarray]:
    """Create raw yuv444p10le bytes with horizontal neutral patches at exact Y codes (Cb=Cr=512)."""
    width = len(codes) * patch_w
    height = patch_h
    y_plane = np.zeros((height, width), dtype="<u2")
    cb_plane = np.full((height, width), 512, dtype="<u2")
    cr_plane = np.full((height, width), 512, dtype="<u2")
    for idx, code in enumerate(codes):
        y_plane[:, idx * patch_w : (idx + 1) * patch_w] = int(code)
    return (
        y_plane.tobytes() + cb_plane.tobytes() + cr_plane.tobytes(),
        width,
        height,
        y_plane,
    )


def encode_raw_yuv10_to_codec(
    raw_yuv_bytes: bytes,
    width: int,
    height: int,
    output_path: str | Path,
    *,
    codec: str,
    pix_fmt: str = "yuv444p10le",
    fps: str = "24",
    color_range: str = "tv",
    color_primaries: str = "bt709",
    color_transfer: str = "bt709",
    color_space: str = "bt709",
) -> Path:
    """Encode raw 10-bit YUV into FFV1 (.mkv) or ProRes (.mov) preserving color tags & 10-bit precision."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-f", "rawvideo",
        "-pix_fmt", pix_fmt,
        "-s", f"{width}x{height}",
        "-r", fps,
        "-color_range", color_range,
        "-color_primaries", color_primaries,
        "-color_trc", color_transfer,
        "-colorspace", color_space,
        "-i", "pipe:0",
    ]
    if codec == "ffv1":
        cmd += ["-c:v", "ffv1", "-level", "3", "-pix_fmt", pix_fmt]
    elif codec == "prores_4444":
        cmd += ["-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuv444p10le", "-vendor", "apl0"]
    elif codec == "prores_hq":
        cmd += ["-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le", "-vendor", "apl0"]
    else:
        raise ValueError(f"Unsupported codec: {codec}")

    cmd += [
        "-color_range", color_range,
        "-color_primaries", color_primaries,
        "-color_trc", color_transfer,
        "-colorspace", color_space,
        str(out),
    ]
    _run_cmd(cmd, input_bytes=raw_yuv_bytes)
    return out


def decode_frame_raw_yuv10(
    media_path: str | Path,
    frame_index: int = 0,
    pix_fmt: str = "yuv444p10le",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Decode a single video frame as raw 10-bit planar Y, Cb, Cr uint16 arrays (raw Python path)."""
    if not _PATH_STATUS["raw_python_yuv10"]["enabled"]:
        raise NumericalPipelineError(
            f"raw_python_yuv10 path disabled: {_PATH_STATUS['raw_python_yuv10']['reason']}"
        )
    # First inspect geometry and exact frame PTS via ffprobe
    probe = json.loads(
        subprocess.check_output(
            [
                "ffprobe", "-v", "quiet", "-print_format", "json",
                "-show_streams", "-show_frames",
                "-read_intervals", f"%+#{frame_index + 1}",
                str(media_path),
            ],
            text=True,
        )
    )
    vstream = next(s for s in probe["streams"] if s.get("codec_type") == "video")
    width, height = int(vstream["width"]), int(vstream["height"])
    frames = [f for f in probe.get("frames", []) if f.get("media_type") == "video"]
    fmeta = frames[frame_index] if frame_index < len(frames) else {}

    cmd = [
        "ffmpeg", "-v", "error",
        "-i", str(media_path),
        "-vf", f"select=eq(n\\,{frame_index})",
        "-vframes", "1",
        "-f", "rawvideo",
        "-pix_fmt", pix_fmt,
        "pipe:1",
    ]
    raw = _run_cmd(cmd)
    if pix_fmt == "yuv444p10le":
        cw, ch = width, height
    elif pix_fmt == "yuv422p10le":
        cw, ch = width // 2, height
    else:
        raise ValueError(f"Unsupported 10-bit planar pix_fmt: {pix_fmt}")

    y_bytes = width * height * 2
    c_bytes = cw * ch * 2
    expected = y_bytes + 2 * c_bytes
    if len(raw) != expected:
        raise NumericalPipelineError(f"Decoded byte mismatch: got {len(raw)}, expected {expected}")

    y = np.frombuffer(raw[:y_bytes], dtype="<u2").reshape(height, width).copy()
    cb = np.frombuffer(raw[y_bytes : y_bytes + c_bytes], dtype="<u2").reshape(ch, cw).copy()
    cr = np.frombuffer(raw[y_bytes + c_bytes :], dtype="<u2").reshape(ch, cw).copy()
    timing = {
        "width": width,
        "height": height,
        "pts": int(fmeta["pts"]) if fmeta.get("pts") is not None else None,
        "pts_time_sec": float(fmeta["pts_time"]) if fmeta.get("pts_time") is not None else None,
        "time_base": vstream.get("time_base"),
        "fps": vstream.get("r_frame_rate"),
        "pix_fmt_decoded": pix_fmt,
    }
    return y, cb, cr, timing


def decode_frame_gbrpf32le_zscale(
    media_path: str | Path,
    *,
    frame_index: int = 0,
    in_matrix: str = "709",
    in_range: str = "limited",
    in_transfer: str = "709",
    in_primaries: str = "709",
    out_range: str = "full",
    out_transfer: str = "709",
    out_primaries: str = "709",
    dither: str = "none",
    enforce_enabled: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Decode via FFmpeg libzimg zscale into float32 planar gbrpf32le (unpacked G,B,R -> R,G,B)."""
    if enforce_enabled and not _PATH_STATUS["zscale_yuv10"]["enabled"]:
        raise NumericalPipelineError(
            f"zscale_yuv10 path disabled: {_PATH_STATUS['zscale_yuv10']['reason']}"
        )
    probe = json.loads(
        subprocess.check_output(
            [
                "ffprobe", "-v", "quiet", "-print_format", "json",
                "-show_streams", str(media_path),
            ],
            text=True,
        )
    )
    vstream = next(s for s in probe["streams"] if s.get("codec_type") == "video")
    width, height = int(vstream["width"]), int(vstream["height"])
    vf = (
        f"select=eq(n\\,{frame_index}),"
        f"zscale=matrixin={in_matrix}:rangein={in_range}:transferin={in_transfer}:primariesin={in_primaries}"
        f":matrix=gbr:range={out_range}:transfer={out_transfer}:primaries={out_primaries}:dither={dither},"
        f"format=gbrpf32le"
    )
    cmd = [
        "ffmpeg", "-v", "error",
        "-i", str(media_path),
        "-vf", vf,
        "-vframes", "1",
        "-f", "rawvideo",
        "-pix_fmt", "gbrpf32le",
        "pipe:1",
    ]
    raw = _run_cmd(cmd)
    rgb = unpack_gbrpf32le(raw, height, width)
    pre_stats = compute_pre_clamp_stats(rgb, clamped=False).to_dict()
    return rgb, {
        "width": width,
        "height": height,
        "fps": vstream.get("r_frame_rate"),
        "time_base": vstream.get("time_base"),
        "pre_clamp_stats": pre_stats,
        "filter": vf,
    }


def decode_frame_to_buffer(
    media_path: str | Path,
    *,
    frame_index: int = 0,
    color_space: str = "BT.709",
    primaries: str = "BT.709",
    transfer_function: str = "BT.709_OETF",
    profile_category: ProfileCategory = ProfileCategory.SDR,
    pipeline_path: PipelinePath = PipelinePath.SAFE_SDR,
    scene_display_state: SceneDisplayState = SceneDisplayState.DISPLAY_REFERRED,
    encoding_range: EncodingRange = EncodingRange.LIMITED,
    pix_fmt: str = "yuv444p10le",
) -> ColorBuffer:
    """Decode a 10-bit video frame into a float32 ColorBuffer via the raw Python path (no 8-bit CV2!)."""
    path = Path(media_path)
    sha = compute_file_sha256(path)
    y, cb, cr, timing = decode_frame_raw_yuv10(path, frame_index=frame_index, pix_fmt=pix_fmt)
    if cb.shape != y.shape:
        # Nearest/repeat chroma upsample for 4:2:2 diagnostics without altering luma codes
        cb = np.repeat(cb, 2, axis=1)[:, : y.shape[1]]
        cr = np.repeat(cr, 2, axis=1)[:, : y.shape[1]]
    rgb64, stats = yuv10_limited_to_rgb_bt709(y, cb, cr)
    return make_buffer(
        rgb64.astype(np.float32),
        color_space=color_space,
        primaries=primaries,
        transfer_function=transfer_function,
        encoding_range=encoding_range,
        scene_display_state=scene_display_state,
        bit_depth="10->32f",
        transform_version=f"mehtar_raw_yuv10_v{ENGINE_VERSION}",
        source_path=str(path),
        source_sha256=sha,
        frame_index=frame_index,
        pts=timing["pts"],
        pts_time_sec=timing["pts_time_sec"],
        time_base=timing["time_base"],
        fps=timing["fps"],
        profile_category=profile_category,
        pipeline_path=pipeline_path,
        raw_encoding_ceiling=1.0,
        metadata_extra={
            "decode_path": "raw_python_yuv10",
            "pre_clamp_stats": stats,
            "pix_fmt_decoded": pix_fmt,
            "raw_y_code_min": int(np.min(y)),
            "raw_y_code_max": int(np.max(y)),
        },
    )


def encode_rgb_sdr_rec709(
    rgb_display_0_1: np.ndarray,
    output_path: str | Path,
    *,
    fps: str = "24",
    codec: str = "ffv1",
    color_range: str = "tv",
    dither: str = "error_diffusion",
) -> dict[str, Any]:
    """Encode display-referred Rec.709 R'G'B' [0,1] float32 via gbrpf32le + zscale with explicit tags & dithering."""
    arr = np.asarray(rgb_display_0_1, dtype=np.float32)
    h, w, _ = arr.shape
    pre_stats = compute_pre_clamp_stats(arr, clamped=False).to_dict()
    arr_clamped = np.clip(arr, 0.0, 1.0)
    raw_bytes = pack_gbrpf32le(arr_clamped)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    vf = (
        f"zscale=matrixin=gbr:rangein=full:transferin=709:primariesin=709"
        f":matrix=709:range={'limited' if color_range == 'tv' else 'full'}:transfer=709:primaries=709:dither={dither},"
        f"format=yuv444p10le"
    )
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo",
        "-pix_fmt", "gbrpf32le",
        "-s", f"{w}x{h}",
        "-r", fps,
        "-i", "pipe:0",
        "-vf", vf,
    ]
    if codec == "ffv1":
        cmd += ["-c:v", "ffv1", "-level", "3", "-pix_fmt", "yuv444p10le"]
    elif codec == "prores_4444":
        cmd += ["-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuv444p10le", "-vendor", "apl0"]
    else:
        raise ValueError(f"Unsupported SDR output codec: {codec}")
    cmd += [
        "-color_range", color_range,
        "-colorspace", "bt709",
        "-color_primaries", "bt709",
        "-color_trc", "bt709",
        str(out),
    ]
    _run_cmd(cmd, input_bytes=raw_bytes)
    probe = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_streams", str(out)],
            text=True,
        )
    )
    vstream = next(s for s in probe["streams"] if s.get("codec_type") == "video")
    return {
        "output_path": str(out),
        "pre_clamp_stats": pre_stats,
        "clamped_for_sdr_encode": True,
        "dither": dither,
        "filter": vf,
        "ffprobe_tags": {
            "codec_name": vstream.get("codec_name"),
            "pix_fmt": vstream.get("pix_fmt"),
            "color_range": vstream.get("color_range"),
            "color_space": vstream.get("color_space"),
            "color_primaries": vstream.get("color_primaries"),
            "color_transfer": vstream.get("color_transfer"),
        },
    }


def probe_superwhite_paths(
    work_dir: str | Path | None = None,
    codes: tuple[int, ...] = SUPERWHITE_TEST_CODES_10BIT,
) -> dict[str, Any]:
    """Run real FFmpeg FFV1 & ProRes round-trips comparing raw Python vs zscale super-white preservation.

    Automatically disables any path that clips or corrupts super-white codes (>940).
    """
    patch_w, patch_h = 16, 16
    raw_bytes, w, h, _ = make_synthetic_yuv444p10le_patch_bytes(codes, patch_w, patch_h)
    results: dict[str, Any] = {"test_codes": list(codes), "codecs": {}}

    tmp_ctx = tempfile.TemporaryDirectory() if work_dir is None else None
    base = Path(tmp_ctx.name) if tmp_ctx else Path(work_dir)
    base.mkdir(parents=True, exist_ok=True)
    try:
        for codec, ext, pfmt in [
            ("ffv1", ".mkv", "yuv444p10le"),
            ("prores_4444", ".mov", "yuv444p10le"),
            ("prores_hq", ".mov", "yuv422p10le"),
        ]:
            out_file = base / f"superwhite_{codec}{ext}"
            encode_raw_yuv10_to_codec(raw_bytes, w, h, out_file, codec=codec, pix_fmt="yuv444p10le")

            # Path A: Raw Python 10-bit decode
            y_dec, cb_dec, cr_dec, _ = decode_frame_raw_yuv10(out_file, 0, pix_fmt=pfmt)
            if cb_dec.shape != y_dec.shape:
                cb_dec = np.repeat(cb_dec, 2, axis=1)[:, : y_dec.shape[1]]
                cr_dec = np.repeat(cr_dec, 2, axis=1)[:, : y_dec.shape[1]]
            raw_rgb, raw_pre_stats = yuv10_limited_to_rgb_bt709(y_dec, cb_dec, cr_dec)
            raw_rows = []
            raw_max_code_err = 0.0
            for idx, c in enumerate(codes):
                measured_code = float(np.median(y_dec[:, idx * patch_w + 4 : (idx + 1) * patch_w - 4]))
                measured_rgb = float(np.median(raw_rgb[:, idx * patch_w + 4 : (idx + 1) * patch_w - 4, 1]))
                expected_rgb = (c - 64.0) / 876.0
                err = abs(measured_code - c)
                raw_max_code_err = max(raw_max_code_err, err)
                raw_rows.append({
                    "expected_code": c,
                    "measured_code": measured_code,
                    "code_error": measured_code - c,
                    "expected_norm_y": expected_rgb,
                    "measured_rgb_g": measured_rgb,
                    "norm_error": measured_rgb - expected_rgb,
                })
            # Lossless FFV1 must be exact (0); lossy ProRes allows tiny quantization (<=2 codes)
            tol = 0.0 if codec == "ffv1" else 2.5
            raw_pass = raw_max_code_err <= tol and any(
                r["measured_rgb_g"] > 1.05 for r in raw_rows if r["expected_code"] == 1019
            )

            # Path B: zscale -> gbrpf32le (run with enforce_enabled=False so probe always measures truth)
            z_info: dict[str, Any]
            try:
                z_rgb, z_meta = decode_frame_gbrpf32le_zscale(
                    out_file,
                    frame_index=0,
                    in_matrix="709",
                    in_range="limited",
                    in_transfer="709",
                    in_primaries="709",
                    out_range="full",
                    out_transfer="709",
                    out_primaries="709",
                    dither="none",
                    enforce_enabled=False,
                )
                z_rows = []
                z_max_norm_err = 0.0
                for idx, c in enumerate(codes):
                    expected_norm = (c - 64.0) / 876.0
                    measured_g = float(np.median(z_rgb[:, idx * patch_w + 4 : (idx + 1) * patch_w - 4, 1]))
                    err = abs(measured_g - expected_norm)
                    z_max_norm_err = max(z_max_norm_err, err)
                    z_rows.append({
                        "expected_code": c,
                        "expected_norm_y": expected_norm,
                        "measured_rgb_g": measured_g,
                        "norm_error": measured_g - expected_norm,
                    })
                z_pass = z_max_norm_err <= (0.003 if codec == "ffv1" else 0.006) and any(
                    r["measured_rgb_g"] > 1.05 for r in z_rows if r["expected_code"] == 1019
                )
                z_info = {
                    "passed": z_pass,
                    "max_norm_error": z_max_norm_err,
                    "pre_clamp_stats": z_meta["pre_clamp_stats"],
                    "patches": z_rows,
                }
            except Exception as exc:
                z_pass = False
                z_info = {"passed": False, "error": str(exc), "patches": []}

            results["codecs"][codec] = {
                "file": str(out_file),
                "pix_fmt_decoded": pfmt,
                "raw_python_path": {
                    "passed": raw_pass,
                    "max_code_error": raw_max_code_err,
                    "tolerance_codes": tol,
                    "pre_clamp_stats": raw_pre_stats,
                    "patches": raw_rows,
                },
                "zscale_path": z_info,
            }
    finally:
        if tmp_ctx:
            tmp_ctx.cleanup()

    # Disable any failing path globally!
    raw_all_ok = all(v["raw_python_path"]["passed"] for v in results["codecs"].values())
    z_all_ok = all(v["zscale_path"]["passed"] for v in results["codecs"].values())
    set_path_enabled(
        "raw_python_yuv10",
        raw_all_ok,
        "Verified super-white preservation across FFV1 and ProRes" if raw_all_ok else "Failed super-white check on one or more codecs",
    )
    set_path_enabled(
        "zscale_yuv10",
        z_all_ok,
        "Verified super-white preservation across FFV1 and ProRes" if z_all_ok else "Disabled automatically: zscale clipped/shifted super-white codes or failed conversion",
    )
    results["path_status_after_probe"] = get_path_status()
    return results
