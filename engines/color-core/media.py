from core import *
import subprocess as sp
from pathlib import Path
from reference.EXTRACTED_UNTESTED.mehtar_ch1_scene_science import (
    decode_yuv444p10le_bt709_limited_unclamped as decode,
    gbrpf32_bytes_to_rgb as unpack,
)


def command(args, data=None):
    print(*args, flush=True)
    return sp.run(args, input=data, stdout=sp.PIPE, check=True).stdout


def probe(path):
    return json.loads(
        command(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_streams",
                "-show_format",
                "-of",
                "json",
                str(Path(path).resolve(strict=True)),
            ]
        )
    )


def audit(info, declared=None):
    v = info["streams"][0]
    hint = {
        "arib-std-b67": "HLG",
        "bt709": "SDR",
        "log100": "LOG",
        "log316": "LOG",
    }.get(v.get("color_transfer"), "UNKNOWN")
    if v.get("codec_name") in ("rawvideo", "dng", "cinemadng"):
        hint = "RAW?"
    return dict(
        hint=hint,
        declared=declared,
        decision="UNKNOWN",
        conflict="ADVISORY" if declared and declared != hint else None,
    )


tags = (
    "-color_range tv -colorspace bt709 -color_trc bt709 -color_primaries bt709".split()
)
ff = ["ffmpeg", "-nostdin", "-v", "error", "-n"]


def pack(x):
    return x.transpose(2, 0, 1)[[1, 2, 0]].astype("<f4").tobytes()


def synthetic(folder):
    folder = Path(folder)
    folder.mkdir(exist_ok=False)
    codes = np.array([64, 502, 940, 960, 980, 1000, 1019])
    h, w = 64, 448
    plane = np.full((3, h, w), 512, "<u2")
    plane[0] = codes.repeat(64)
    results = {}
    for name, codec, pix in [
        ("ffv1.mkv", "ffv1 -level 3", "444"),
        ("pr444.mkv", "prores_ks -profile:v 4", "444"),
        ("pr422.mkv", "prores_ks -profile:v 3", "422"),
    ]:
        path = str(folder / name)
        fmt = "yuv" + pix + "p10le"
        command(
            ff
            + ["-f", "rawvideo", "-pix_fmt", "yuv444p10le", "-s", "448x64", "-r", "25"]
            + tags
            + ["-i", "pipe:0", "-c:v"]
            + codec.split()
            + ["-pix_fmt", fmt]
            + tags
            + [path],
            plane.tobytes() * 3,
        )
        info = probe(path)
        v = info["streams"][0]
        require(
            all(
                v.get(k) == "bt709"
                for k in ("color_space", "color_transfer", "color_primaries")
            )
            and v["color_range"] == "tv"
            and v["width"] == w
            and v["height"] == h
            and Fraction(v["avg_frame_rate"]) == 25
        )
        timestamps = command(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "frame=pts",
                "-of",
                "json",
                path,
            ]
        )
        pts = [i["pts"] for i in json.loads(timestamps)["frames"]]
        require(
            [p * Fraction(v["time_base"]) for p in pts]
            == [Fraction(i, 25) for i in range(3)]
        )
        src = ff + ["-i", path]
        raw = command(src + ["-pix_fmt", "yuv444p10le", "-f", "rawvideo", "pipe:1"])
        data = np.frombuffer(raw, "<u2").reshape(3, 3, h, w)
        ref = (codes - 64) / 876
        rec = {
            "pts": pts,
            "stream": v,
            "codes": codes.tolist(),
            "expected": ref.tolist(),
        }
        for route in ["python", "zscale"]:
            if route == "python":
                rgb = np.stack([decode(a) for a in data])
            else:
                z = command(
                    src
                    + [
                        "-vf",
                        "zscale=matrixin=709:rangein=limited:range=full:matrix=gbr,format=gbrpf32le",
                        "-f",
                        "rawvideo",
                        "pipe:1",
                    ]
                )
                rgb = np.stack(
                    [
                        unpack(t.tobytes(), h, w)
                        for t in np.frombuffer(z, "<f4").reshape(3, 3, h, w)
                    ]
                )
            centers = rgb.reshape(3, h, 7, 64, 3)[:, :, :, 16:48, :]
            err = float(np.abs(centers - ref[None, None, :, None, None]).max())
            rec[route] = {
                "enabled": err < (1e-5 if name.startswith("ff") else 0.004),
                "max_error": err,
                "means": centers.mean((0, 1, 3, 4), dtype=float).tolist(),
            }
        results[name] = rec
        print(name, rec["python"], rec["zscale"])
    (folder / "video.json").write_text(json.dumps(results, indent=2))
    return results


def export709(b, path):
    require(b.space == DISPLAY and valid(b.rgb) and b.frame.pts == 0)
    path = Path(path).absolute()
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    require(path.suffix == ".mkv")
    h, w = b.rgb.shape[:2]
    encoded = command(
        ff
        + [
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gbrpf32le",
            "-s",
            f"{w}x{h}",
            "-r",
            str(b.frame.fps),
            "-i",
            "pipe:0",
            "-vf",
            "zscale=matrixin=gbr:rangein=full:matrix=709:range=limited:dither=error_diffusion,format=yuv444p10le,setparams=range=limited:color_primaries=bt709:color_trc=bt709:colorspace=bt709",
            "-c:v",
            "ffv1",
        ]
        + tags
        + ["-f", "matroska", "pipe:1"],
        pack(b.rgb),
    )
    require(len(encoded) > 0)
    with path.open("xb") as stream:
        stream.write(encoded)


if __name__ == "__main__":
    import sys

    print(json.dumps(probe(sys.argv[1]), indent=2))


def read_sdr(path, proof, route, calibration):
    """Stream contract for tested BT709 CFR fixtures. No file mutation."""
    path = Path(path).resolve(strict=True)
    info = probe(path)
    v = info["streams"][0]
    require(
        v.get("color_range") == "tv"
        and all(
            v.get(k) == "bt709"
            for k in ("color_space", "color_transfer", "color_primaries")
        )
    )
    key = {
        ("ffv1", "yuv444p10le"): "ffv1.mkv",
        ("prores", "yuv444p12le"): "pr444.mkv",
        ("prores", "yuv422p10le"): "pr422.mkv",
    }.get((v["codec_name"], v["pix_fmt"]))
    require(
        key
        and route in ("python", "zscale")
        and calibration[key][route]["enabled"] is True
    )
    require(
        type(proof) == str and proof.startswith("SDR-confirmed:") and len(proof) > 18
    )
    pts = json.loads(
        command(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "frame=pts",
                "-of",
                "json",
                str(path),
            ]
        )
    )["frames"]
    h, w = v["height"], v["width"]
    src = digest(Path(path).read_bytes())
    extra = (
        ["-pix_fmt", "yuv444p10le"]
        if route == "python"
        else [
            "-vf",
            "zscale=matrixin=709:rangein=limited:range=full:matrix=gbr,format=gbrpf32le",
        ]
    )
    raw = command(
        ff
        + ["-i", str(path), "-map", "0:v:0", "-fps_mode", "passthrough"]
        + extra
        + ["-f", "rawvideo", "pipe:1"]
    )
    size = h * w * 3 * (2 if route == "python" else 4)
    require(len(raw) == size * len(pts) and src == digest(Path(path).read_bytes()))
    for i, row in enumerate(pts):
        data = raw[i * size : (i + 1) * size]
        x = (
            decode(np.frombuffer(data, "<u2").reshape(3, h, w))
            if route == "python"
            else unpack(data, h, w)
        )
        f = Frame(
            src,
            row["pts"],
            Fraction(v["time_base"]),
            Fraction(v["avg_frame_rate"]),
            proof,
        )
        yield ingest(x, f, DISPLAY, "expanded")
