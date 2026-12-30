from core import *
import cv2
from skimage.color import deltaE_ciede2000 as de00
from reference.EXTRACTED_UNTESTED.mehtar_ch2_perceptual_science import (
    _M_RGB_TO_LMS,
    _M_LMS_TO_OKLAB,
    MATSUDA_TEMPLATES,
)

A, B = _M_RGB_TO_LMS.astype(float), _M_LMS_TO_OKLAB.astype(float)
I, J = np.linalg.inv(A), np.linalg.inv(B)


def ok(x):
    return np.cbrt(x @ A.T) @ B.T


def rgb(x):
    return ((x @ J.T) ** 3) @ I.T


def polar(x):
    l, a, b = np.moveaxis(x, -1, 0)
    return l, np.hypot(a, b), np.degrees(np.arctan2(b, a)) % 360


def cart(l, c, h):
    r = np.deg2rad(h % 360)
    return np.stack(np.broadcast_arrays(l, c * np.cos(r), c * np.sin(r)), -1)


def lab(b):
    require(b.space == LINEAR)
    m = np.array(
        [
            [0.4123907993, 0.3575843394, 0.1804807884],
            [0.2126390059, 0.7151686788, 0.0721923154],
            [0.0193308187, 0.1191947798, 0.9505321522],
        ]
    )
    t = (b.rgb @ m.T) / m.sum(1)
    d = 6 / 29
    x, y, z = np.moveaxis(
        np.where(t > d**3, np.cbrt(t), t / (3 * d * d) + 4 / 29), -1, 0
    )
    return np.stack([116 * y - 16, 500 * (x - y), 200 * (y - z)], -1)


def inside(x):
    return ((x >= 0) & (x <= 1)).all(-1)


def limit(l, h, n=25, lo=0.0, hi=0.6):
    require(valid(np.asarray(l)) and np.isfinite(h).all())
    for _ in range(n):
        mid = (lo + hi) / 2
        good = inside(rgb(cart(l, mid, h)))
        lo, hi = np.where(good, mid, lo), np.where(good, hi, mid)
    return lo


@lru_cache(None)
def table():
    return limit(np.linspace(0, 1, 129)[:, None], np.arange(360)[None, :])


def fast(l, h, c):
    l, h, c = np.broadcast_arrays(l, h, c)
    require(valid(l) and np.isfinite(h).all() and np.isfinite(c).all())
    a = l * 128
    i = np.minimum(a.astype(int), 127)
    j = (h % 360).astype(int)
    t = table()

    def lerp(j):
        return t[i, j] * (1 - (a - i)) + t[i + 1, j] * (a - i)

    p = lerp(j) * (1 - h % 1) + lerp((j + 1) % 360) * (h % 1)
    lo = np.maximum(0, p - 0.0002)
    hi = p + 0.0002
    bad = (
        (p < 0.01)
        | (c >= 0.9 * lo)
        | ~inside(rgb(cart(l, lo, h)))
        | inside(rgb(cart(l, hi, h)))
    )
    p = np.array(p)
    if bad.any():
        p[bad] = limit(l[bad], h[bad])
    return p


GENRES = {
    "luxury": 0.018,
    "industrial": 0.025,
    "children": 0.015,
    "interview": 0.02,
    "fog": 0.012,
}


def palette(b, stride=1, semantic=None, chroma=None, genre="interview"):
    if chroma is None:
        chroma = GENRES[genre]
    require(
        b.space == LINEAR
        and type(stride) == int
        and stride > 0
        and numeric(chroma)
        and chroma > 0
    )
    x = b.rgb[::stride, ::stride]
    l, c, h = polar(ok(x))
    m = c >= chroma

    def hist(w):
        return np.bincount((h[m] % 360 // 5).astype(int), weights=w[m], minlength=72)

    area = hist(np.ones_like(l)) / l.size
    weight = hist(c).astype(float)
    weight /= max(weight.sum(), 1e-12)
    sem = "NOT_ASSESSED"
    if semantic is not None:
        require(semantic.key == b.key and semantic.state == "VERIFIED_PRESENT")
        validate(semantic, b)
        w = semantic.mask[::stride, ::stride]
        if w.sum() > 0:
            sem = hist(w) / w.sum()
    blur = lambda v: cv2.GaussianBlur(v, (0, 0), 3)
    score = abs(l - blur(l)) + abs(c - blur(c)) + abs(cv2.Laplacian(l, cv2.CV_64F))
    return dict(
        area=area,
        neutral=float(1 - m.mean()),
        chroma=weight,
        semantic=sem,
        saliency=score,
        opponent=np.minimum(weight, np.roll(weight, 36)).sum(),
        gaze="NOT_ASSESSED",
    )


def cost(name, angle):
    h = np.arange(2.5, 360, 5)
    return np.minimum.reduce(
        [
            np.maximum(0, abs((h - angle - o + 180) % 360 - 180) - w)
            for o, w in MATSUDA_TEMPLATES[name]
        ]
    )


angles = np.arange(0, 360, 5)[:, None]
costs = {k: cost(k, angles) for k in MATSUDA_TEMPLATES}


class Tracker:
    last = None

    def update(self, f, h, cut=False):
        require(h.shape == (72,) and valid(h) and type(cut) == bool)
        dt = float((f.pts - self.last.pts) * f.tb) if self.last else 0
        if (
            cut
            or dt <= 0
            or self.last.source != f.source
            or self.last.tb != f.tb
            or not h.any()
        ):
            self.hist = h.copy()
            self.name = None
        else:
            self.hist += (h - self.hist) * (1 - np.exp(-dt / 0.35))
        self.last = f
        if not h.any():
            return "NEUTRAL", None, None
        weights = self.hist / self.hist.sum()
        scores = {
            k: d @ weights + 0.08 * sum(w for _, w in MATSUDA_TEMPLATES[k])
            for k, d in costs.items()
        }
        k = min(scores, key=lambda k: scores[k].min())
        if self.name and scores[self.name].min() <= scores[k].min() + 1:
            k = self.name
        a = float(scores[k].argmin() * 5)
        if self.name:
            a = (
                self.a + np.clip((a - self.a + 180) % 360 - 180, -100 * dt, 100 * dt)
            ) % 360
        self.name, self.a = k, a
        return k, a, float(cost(k, a) @ weights)


KINDS = {"skin", "product", "brand", "logo", "emissive", "important", "hard_clip"}


@dataclass(frozen=True)
class Record:
    key: tuple
    state: str
    evidence: str
    mask: np.ndarray | None = None
    kind: str = "roi"

    def __post_init__(self):
        if type(self.mask) == np.ndarray and self.mask.dtype.kind == "f":
            m = self.mask
            object.__setattr__(
                self, "mask", np.frombuffer(m.tobytes(), m.dtype).reshape(m.shape)
            )


def validate(r, b):
    require(
        type(r) == Record
        and r.key == b.key
        and type(r.evidence) == str
        and r.evidence.startswith("review:")
        and len(r.evidence[7:].strip()) >= 8
        and "UNKNOWN" not in r.evidence.upper()
    )
    m = r.mask
    if r.state == "VERIFIED_ABSENT":
        require(m is None)
    else:
        require(
            r.state == "VERIFIED_PRESENT"
            and type(m) == np.ndarray
            and m.shape == b.rgb.shape[:2]
            and m.dtype.kind == "f"
            and valid(m)
            and m.any()
        )


def locks(b, bundle):
    require(type(bundle) == dict and set(bundle) == KINDS)
    out = np.zeros(b.rgb.shape[:2])
    for name, r in bundle.items():
        validate(r, b)
        require(r.kind == name)
        if r.mask is not None:
            out = np.maximum(out, r.mask)
    return out


def pressure(b, bundle, roi):
    require(b.space == LINEAR)
    validate(roi, b)
    require(roi.kind == "roi" and roi.mask is not None)
    lock = locks(b, bundle)
    l, c, h = polar(ok(b.rgb))
    bound = fast(l, h, c)
    texture = abs(c - cv2.GaussianBlur(c, (0, 0), 1.5))
    return (
        (c > 0.95 * bound)
        & (c > 0.03)
        & (texture > 0.004)
        & (lock < 1)
        & (roi.mask > 0)
    )


def correct(b, bundle, roi, approval):
    require(approval is True and "CHROMA" not in dict(b.history))
    m = pressure(b, bundle, roi)
    x = b.rgb.copy()
    if m.any():
        l, c, h = polar(ok(x[m]))
        strength = (1 - locks(b, bundle)[m]) * roi.mask[m]
        y = rgb(cart(l, c * (1 - 0.12 * strength), h))
        require(inside(y).all(), "gamut")
        x[m] = y
    import core

    return core._new(x, b.frame, b.space, b.history + (("CHROMA", "approved"),), b.spec)
