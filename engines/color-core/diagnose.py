"""Reproduce the three historical observations without modifying the source tests."""

from media import *
import tempfile
import reference.EXTRACTED_UNTESTED.mehtar_ch2_perceptual_science as old
from perception import *


def investigate():
    a = np.full((3, 64, 448), 512, dtype="<u2")
    a[0] = np.repeat([64, 502, 940, 960, 980, 1000, 1019], 64)
    with tempfile.TemporaryDirectory() as d:
        for mode in (False, True):
            path = d + "/" + str(mode) + ".mkv"
            command(
                ff
                + [
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "yuv444p10le",
                    "-s",
                    "448x64",
                    "-r",
                    "24",
                ]
                + (tags if mode else [])
                + [
                    "-i",
                    "pipe:0",
                    "-c:v",
                    "ffv1",
                    "-level",
                    "3",
                    "-pix_fmt",
                    "yuv444p10le",
                ]
                + tags
                + [path],
                a.tobytes(),
            )
            y = command(
                ff + ["-i", path, "-pix_fmt", "yuv444p10le", "-f", "rawvideo", "pipe:1"]
            )
            print(
                "explicit input tags",
                mode,
                "codes",
                np.frombuffer(y, "<u2").reshape(a.shape)[0, 32, 32::64],
            )
    l = 0.75 + np.random.default_rng(7).normal(0, 0.015, (32, 32))
    x = rgb(cart(l, 0.19, 140))
    print("green min / max / outside Rec709", x.min(), x.max(), (~inside(x)).sum())
    bands = np.array(
        [[0.8, 0.05, 48], [0.65, 0.08, 52], [0.48, 0.09, 50], [0.28, 0.07, 45]], "f"
    )
    inp = old.oklab_to_linear_rgb(
        old.oklch_to_oklab(np.tile(np.repeat(bands, 16, 0)[None], (64, 1, 1)))
    )
    b = old.DisplayImageState(
        rgb=np.clip(inp, 0, 1), transfer_state="display_linear_rec709"
    )
    p = old.ProtectionBundle(skin_mask=np.ones((64, 64), bool), verified=True)
    y = old.compress_gamut_wall_chroma_optional(b, protection=p, genre="luxury")
    print(
        "old skin unequal pixels",
        np.any(b.rgb != y.rgb, -1).sum(),
        "of 4096, max abs",
        abs(b.rgb - y.rgb).max(),
        "max dE00",
        old.ciede2000_from_linear_states(b, y).max(),
    )


if __name__ == "__main__":
    investigate()
