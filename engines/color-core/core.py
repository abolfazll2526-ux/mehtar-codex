from dataclasses import dataclass, replace
from functools import lru_cache
from fractions import Fraction
import hashlib, json
import numpy as np
import PyOpenColorIO as ocio
from reference.EXTRACTED_UNTESTED.mehtar_ch1_scene_science import (
    apply_aces_rgc_official_v13 as rgc,
    slog3_oetf_inverse_to_camera_linear as _slog,
)


def slog(x):
    code = np.asarray(x, dtype=float) * 1023
    return _slog(
        np.where(abs(code - code.round()) < 0.00004, code.round(), code) / 1023
    )


CONFIG = "studio-config-v2.2.0_aces-v1.3_ocio-v2.4"
cfg = ocio.Config.CreateFromBuiltinConfig(CONFIG)
cfg.validate()
SONY = "S-Log3 S-Gamut3.Cine"
AP0, AP1, CCT = "ACES2065-1", "ACEScg", "ACEScct"
DISPLAY = "Rec.1886 Rec.709 - Display"
VIEW = "ACES 1.0 - SDR Video"
LINEAR = "Linear Rec.709 (sRGB)"


def require(ok, msg="invalid or unknown"):
    if not ok:
        raise ValueError(msg)


for n in (SONY, AP0, AP1, CCT, DISPLAY, LINEAR):
    require(n in list(cfg.getColorSpaceNames()))
require(VIEW in list(cfg.getViews(DISPLAY)))


@lru_cache(None)
def proc(src, dst):
    if dst == "LOOK":
        return cfg.getProcessor(
            ocio.LookTransform(
                src=src, dst=src, looks="ACES 1.3 Reference Gamut Compression"
            )
        ).getDefaultCPUProcessor()
    if dst == DISPLAY:
        return cfg.getProcessor(
            src, DISPLAY, VIEW, ocio.TRANSFORM_DIR_FORWARD
        ).getDefaultCPUProcessor()
    return cfg.getProcessor(src, dst).getDefaultCPUProcessor()


def convert(x, src, dst):
    y = np.array(x, dtype=np.float32, order="C", copy=True)
    proc(src, dst).applyRGB(y)
    return y


def digest(x):
    return hashlib.sha256(x).hexdigest()


def valid(x):
    return np.isfinite(x).all() and x.min() >= 0 and x.max() <= 1


def numeric(v):
    return type(v) in (int, float) and np.isfinite(v)


@dataclass(frozen=True)
class DisplaySpec:
    white: float = 100.0
    black: float = 0.0
    illuminant: str = "D65"

    def __post_init__(self):
        require(
            numeric(self.white)
            and numeric(self.black)
            and self.white > self.black >= 0
            and self.illuminant == "D65"
        )


@dataclass(frozen=True)
class Frame:
    source: str
    pts: int
    tb: Fraction
    fps: Fraction
    evidence: str

    def __post_init__(self):
        require(
            type(self.pts) == int
            and all(isinstance(t, Fraction) and t > 0 for t in (self.tb, self.fps))
        )
        require(
            len(self.source) == 64
            and len(bytes.fromhex(self.source)) == 32
            and type(self.evidence) == str
            and len(self.evidence.strip()) >= 8
            and "UNKNOWN" not in self.evidence.upper()
        )


META = {
    SONY: ("S-Gamut3.Cine", "SLog3", "scene"),
    AP0: ("AP0", "linear", "scene"),
    AP1: ("AP1", "linear", "scene"),
    CCT: ("AP1", "ACEScct", "scene"),
    DISPLAY: ("BT709", "BT1886", "display"),
    LINEAR: ("BT709", "linear-black-normalized", "display"),
}


@dataclass(frozen=True, init=False)
class ColorBuffer:
    rgb: np.ndarray
    frame: Frame
    space: str
    history: tuple
    spec: DisplaySpec

    def __init__(self, *a, **k):
        raise ValueError("use ingest")

    @property
    def key(self):
        return (self.frame, self.rgb.shape, self.space, self.spec, digest(self.rgb))

    def describe(self):
        p, t, d = META[self.space]
        return dict(
            space=self.space,
            primaries=p,
            transfer=t,
            domain=d,
            range="camera-code/1023" if self.space == SONY else "float-unclamped",
            bits=32,
            source=self.frame.source,
            pts=self.frame.pts,
            timebase=str(self.frame.tb),
            fps=str(self.frame.fps),
            shape=self.rgb.shape,
            history=self.history,
            config=CONFIG,
            ocio=ocio.__version__,
            display=vars(self.spec),
            sha256=self.key[-1],
        )

    def step(self, op, **kw):
        x, s = self.rgb, self.space
        require(op not in [a[0] for a in self.history], "duplicate " + op)
        routes = {
            "IDT": (SONY, AP0),
            "AP1": (AP0, AP1),
            "CCT": (AP1, CCT),
            "BACK": (CCT, AP1),
            "ODT": (AP1, DISPLAY),
        }
        if op in routes:
            src, s = routes[op]
            require(src == self.space and not kw)
            y = convert(x, src, s)
        elif op == "SDR_PREVIEW":
            require(
                s == DISPLAY and "ODT" in dict(self.history) and kw == {"consent": True}
            )
            kw.update(
                pre_min=float(x.min()),
                pre_max=float(x.max()),
                samples=int(((x < 0) | (x > 1)).sum()),
            )
            y = np.clip(x, 0, 1)
        elif op == "EOTF":
            require(
                s == DISPLAY and valid(x) and not kw,
                "display range, resolve before EOTF",
            )
            b = (self.spec.black / self.spec.white) ** (1 / 2.4)
            y = ((b + x * (1 - b)) ** 2.4 - b**2.4) / (1 - b**2.4)
            s = LINEAR
            y = np.where(x == 0, 0, np.where(x == 1, 1, y))
        elif op == "RGC":
            require(s == AP1 and not kw)
            y = convert(x, s, "LOOK")
        elif op == "EV":
            require(s == AP1 and numeric(kw["ev"]) and abs(kw["ev"]) <= 16)
            y = x * 2.0 ** kw["ev"]
        elif op == "WB":
            require(s == AP1)
            g = np.asarray(kw["gain"])
            mode = kw["mode"]
            require(
                g.shape == (3,)
                and g.dtype.kind in "fiu"
                and (g > 0).all()
                and mode in ("gray", "mean", "raw")
            )
            y = x * g
            if mode != "raw":
                ref = (
                    np.full(3, 0.18) if mode == "gray" else x.mean((0, 1), dtype=float)
                )
                w = np.array([0.2722287168, 0.6740817658, 0.0536895174])
                require(ref @ w > 0 and (ref * g) @ w > 0)
                y *= (ref @ w) / ((ref * g) @ w)
        else:
            raise ValueError(op)
        return _new(y, self.frame, s, self.history + ((op, json.dumps(kw)),), self.spec)


def _new(x, f, s, h, spec):
    x = np.asarray(x, dtype="<f4")
    require(x.ndim == 3 and x.shape[-1] == 3 and x.size and np.isfinite(x).all())
    b = object.__new__(ColorBuffer)
    for k, v in zip(
        ("rgb", "frame", "space", "history", "spec"),
        (np.frombuffer(x.tobytes(), "<f4").reshape(x.shape), f, s, h, spec),
    ):
        object.__setattr__(b, k, v)
    return b


def ingest(x, f, profile, scale, spec=DisplaySpec()):
    require(type(f) == Frame and type(spec) == DisplaySpec and type(x) == np.ndarray)
    if profile == SONY:
        require(scale == "full10" and x.dtype == np.uint16 and x.max() <= 1023)
        x = x / 1023.0
    else:
        require(profile == DISPLAY and scale == "expanded" and x.dtype.kind == "f")
    return _new(x, f, profile, (("ingest", scale),), spec)


def highlights(b, ceiling=None):
    x = b.rgb
    if b.space == DISPLAY:
        return {"superwhite": x > 1, "floor": x < 0, "at_display_limit": x == 1}
    if b.space != SONY or not numeric(ceiling) or not 0 < ceiling <= 1:
        return "UNKNOWN"
    n = (x >= ceiling).sum(-1)
    return {
        "possible_channel": (n > 0) & (n < 3),
        "hard_code": n == 3,
        "sensor": "UNKNOWN",
    }


def raw_estimate(x, M, ceiling, model):
    from scipy.ndimage import gaussian_filter

    require(
        isinstance(model, str)
        and model.startswith("CALIBRATED:")
        and len(model) > 15
        and numeric(ceiling)
        and ceiling > 0
    )
    require(
        x.ndim == 3
        and x.shape[-1] == 3
        and x.dtype.kind == "f"
        and np.isfinite(x).all()
        and M.shape == (3, 3)
        and np.linalg.cond(M) < 1e5
    )
    hit = x >= ceiling
    ref = ~hit.any(-1)
    live = ~hit.all(-1)
    blur = lambda a: gaussian_filter(a.astype(float), 1)
    support = blur(ref)
    avg = np.stack([blur(v * ref) for v in x.transpose(2, 0, 1)], -1)
    denom = np.where(hit, 0, avg).sum(-1, keepdims=True)
    scale = np.where(hit, 0, x).sum(-1, keepdims=True) / np.maximum(denom, 1e-12)
    out = np.where(
        hit & live[..., None] & (support[..., None] > 0.1) & (denom > 1e-8),
        np.maximum(x, avg * scale),
        x,
    )
    return out, out @ M.T


def composite(b, graphic, alpha):
    """Graphic already encoded for identical calibrated Rec.709 target."""
    require(
        b.space == DISPLAY
        and graphic.space == DISPLAY
        and b.spec == graphic.spec
        and b.rgb.shape == graphic.rgb.shape
    )
    require(
        valid(alpha)
        and alpha.shape == b.rgb.shape[:2]
        and valid(b.rgb)
        and valid(graphic.rgb)
    )
    require("COMPOSITE" not in dict(b.history))
    q = (b.spec.black / b.spec.white) ** (1 / 2.4)
    a = alpha[..., None]
    y = (
        (
            (1 - a) * (q + (1 - q) * b.rgb) ** 2.4
            + a * (q + (1 - q) * graphic.rgb) ** 2.4
        )
        ** (1 / 2.4)
        - q
    ) / (1 - q)
    y = np.where(a == 1, graphic.rgb, np.where(a == 0, b.rgb, y))
    return _new(
        y, b.frame, DISPLAY, b.history + (("COMPOSITE", graphic.key[-1]),), b.spec
    )
