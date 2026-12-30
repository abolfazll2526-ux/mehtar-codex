import pytest, media, os
from pathlib import Path
from hypothesis import given, strategies as st, settings
from perception import *
from PIL import Image

out = Path(os.environ.get("OUTPUT", "run"))
out.mkdir(exist_ok=True)


def save(name, **kw):
    print(name, kw)
    (out / (name + ".json")).write_text(
        json.dumps(kw, indent=2, default=lambda x: x.tolist())
    )


def frame(i=0):
    return Frame("a" * 64, i, Fraction(1, 25), Fraction(25), "synthetic chart")


def display(x, i=0, spec=DisplaySpec()):
    return ingest(np.asarray(x, dtype="f"), frame(i), DISPLAY, "expanded", spec)


def host(x, i=0):
    return display(np.array(x) ** (1 / 2.4), i).step("EOTF")


def log():
    x = np.array([95, 171, 420, 598, 940, 1019], np.uint16)
    return ingest(np.tile(x[None, :, None], (2, 1, 3)), frame(), SONY, "full10")


def test_sony():
    from colour.models import log_decoding_SLog3

    x = log()
    ref = log_decoding_SLog3(x.rgb.astype(float))
    a = slog(x.rgb)
    b = x.step("IDT").step("AP1")
    save(
        "sony",
        manual=a[0, :, 0],
        ref=ref[0, :, 0],
        ocio=b.rgb[0, :, 0],
        buffer=b.describe(),
    )
    assert np.allclose(a, ref, rtol=2e-6, atol=1e-7) and np.allclose(
        a, b.rgb, rtol=1e-5, atol=1e-6
    )
    assert (
        a[0, 0, 0] == 0
        and abs(a[0, 2, 0] - 0.18) < 1e-6
        and abs(a[0, 3, 0] - 0.90083967) < 1e-6
    )
    assert np.allclose(b.step("CCT").step("BACK").rgb, b.rgb, rtol=1e-5, atol=1e-6)


def test_rgc():
    x = np.random.default_rng(11).uniform(-0.5, 2, (128, 128, 3)).astype("f")
    x[0, :2] = [[0, 0, 0], [-0.4, -0.1, -0.7]]
    err = np.abs(rgc(x) - convert(x, AP1, "LOOK")).max()
    lim = np.ones((1, 3, 3)) - np.diag([1.147, 1.264, 1.312])
    save("rgc", max_abs=err, limit=rgc(lim), negative=rgc(x)[0, 1])
    assert err < 2e-6 and np.allclose(np.diag(rgc(lim)[0]), 0, atol=1e-7)
    assert not rgc(np.array([[[0.0, -0.5, -1.0]]])).any()


def test_linear_ops():
    b = log().step("IDT").step("AP1")
    assert np.array_equal(b.step("EV", ev=1).rgb, b.rgb * 2)
    w = np.array([0.2722287168, 0.6740817658, 0.0536895174])
    g = [1.2, 1, 0.7]
    for mode in ("raw", "gray", "mean"):
        x = b.step("WB", mode=mode, gain=g).rgb
        if mode == "raw":
            assert np.allclose(x, b.rgb * g)
        elif mode == "gray":
            assert np.allclose(x[0, 2] @ w, b.rgb[0, 2] @ w)
        else:
            assert np.allclose((x @ w).mean(), (b.rgb @ w).mean())
    assert highlights(b) == "UNKNOWN" and highlights(log(), 0.99)["hard_code"][0, -1]
    assert highlights(log()) == "UNKNOWN"


def test_raw():
    x = np.ones((9, 9, 3)) * [0.8, 0.4, 0.2]
    x[3, 3] = [1, 0.8, 0.4]
    x[4, 4] = 1
    m = np.eye(3) + 0.15
    y, z = raw_estimate(x, m, 1, "CALIBRATED:synthetic")
    dx = (z - x @ m.T) @ np.linalg.inv(m).T
    assert (
        abs(dx[x < 1]).max() < 1e-12
        and dx.min() > -1e-12
        and y[3, 3, 0] > 1
        and np.array_equal(y[4, 4], x[4, 4])
    )
    with pytest.raises(ValueError):
        raw_estimate(x, m, 1, "UNKNOWN")
    with pytest.raises(ValueError):
        raw_estimate(x, m * 0, 1, "CALIBRATED:synthetic")


def test_ocio_chain():
    b = log()
    for op in ["IDT", "AP1", "RGC", "ODT", "EOTF"]:
        if op == "EOTF":
            assert b.rgb.max() > 1
            with pytest.raises(ValueError):
                b.step(op)
            b = b.step("SDR_PREVIEW", consent=True)
        b = b.step(op)
        with pytest.raises(ValueError):
            b.step(op)
    assert b.space == LINEAR and b.frame == frame()
    assert valid(b.rgb)
    save("chain", metadata=b.describe(), oklab=ok(b.rgb))
    with pytest.raises(ValueError):
        b.rgb.setflags(write=True)
    with pytest.raises(ValueError):
        display(b.rgb).step("IDT")
    with pytest.raises(ValueError):
        display(b.rgb).step("ODT")


@pytest.mark.parametrize(
    "profile", ["UNKNOWN", "RAW", "HLG", "LOG", "SDR", None, False]
)
def test_unknown(profile):
    with pytest.raises(ValueError):
        ingest(log().rgb, frame(), profile, "expanded")
    with pytest.raises(ValueError):
        ingest(log().rgb, frame(), SONY, "limited")
    assert (
        media.audit({"streams": [{"color_transfer": "bt709"}]}, "LOG")["conflict"]
        == "ADVISORY"
    )


def test_bt():
    x = np.linspace(0, 1, 63).reshape(3, 7, 3)
    for black in [0, 0.1]:
        b = display(x, 0, DisplaySpec(100, black)).step("EOTF")
        k = 100 ** (1 / 2.4) - black ** (1 / 2.4)
        assert np.allclose(
            b.rgb,
            ((x * k + black ** (1 / 2.4)) ** 2.4 - black) / (100 - black),
            atol=3e-7,
        )
    assert np.allclose(lab(host(np.ones_like(x))), [100, 0, 0], atol=1e-6)
    assert np.allclose(
        lab(host(np.eye(3)[None]))[0, 0], [53.2371, 80.0901, 67.2033], atol=0.001
    )
    with pytest.raises(ValueError):
        display(x * 1.01).step("EOTF")
    with pytest.raises(ValueError):
        DisplaySpec(1, 1)
    with pytest.raises(ValueError):
        display(x * np.nan)


def test_sharma():
    v = np.loadtxt("sharma.txt")
    d = de00(v[:, :3], v[:, 3:6])
    e = abs(d - v[:, 6])
    save("sharma34", measured=d, expected=v[:, 6], max_error=e.max())
    assert len(e) == 34 and e.max() < 0.0001


@settings(max_examples=100, derandomize=True, database=None)
@given(st.lists(st.floats(0, 1), min_size=3, max_size=3))
def test_roundtrip(v):
    a = np.asarray(v)
    assert np.max(abs(rgb(cart(*polar(ok(a)))) - a)) < 1e-6


def test_green():
    x = rgb(cart(0.75, 0.19, 140))
    c = limit(0.75, 140)
    assert (
        np.allclose(x, [0.12634, 0.58813, 0.07131], atol=0.00002)
        and abs(c - 0.24144) < 0.0001
    )
    assert abs(ok(np.ones(3))[1:]).max() < 1e-6
    l = 0.75 + np.random.default_rng(7).normal(0, 0.015, (32, 32))
    y = rgb(cart(l, 0.19, 140))
    b = host(y)
    p, r = bundle(b)
    save("green", rgb=x, cmax=c, min_noisy=y.min(), max_noisy=y.max())
    assert (
        valid(y)
        and not pressure(b, p, r).any()
        and correct(b, p, r, True).rgb.tobytes() == b.rgb.tobytes()
    )


def test_cusp():
    rnd = np.random.default_rng(42)
    l = rnd.random(100000)
    h = rnd.random(len(l)) * 360
    ref = limit(l, h, 32)
    a = fast(l, h, ref * 0.5)
    near = fast(l, h, ref * 0.96)
    e = abs(a - ref)
    en = abs(near - ref)
    bad = (~inside(rgb(cart(l, near, h)))).sum()
    save(
        "lut",
        max_error=e.max(),
        rmse=np.sqrt(np.mean(e**2)),
        near=en.max(),
        outliers=bad,
    )
    assert e.max() < 0.00021 and en.max() < 3e-8 and bad == 0
    assert np.array_equal(limit(l[:100], 0), limit(l[:100], 360))


def bundle(b):
    r = Record(b.key, "VERIFIED_ABSENT", "review:synthetic chart")
    return {k: replace(r, kind=k) for k in KINDS}, replace(
        r, state="VERIFIED_PRESENT", mask=np.ones(b.rgb.shape[:2])
    )


def chart(i=0):
    a = np.indices((64, 80)).sum(0) % 2
    x = np.where(a[..., None], [1.0, 0.0, 0.0], [0.35, 0.35, 0.35])
    for j, lc in enumerate(
        [(0.8, 0.05, 48), (0.65, 0.08, 52), (0.48, 0.09, 50), (0.28, 0.07, 45)]
    ):
        x[:16, 20 * j : 20 * (j + 1)] = rgb(cart(*lc))
    return host(x, i)


def test_locks():
    metrics = []
    for i in range(5):
        b = chart(i)
        p, r = bundle(b)
        for k, (a, z) in zip(
            sorted(KINDS),
            [(17, 21), (21, 25), (25, 29), (29, 30), (30, 37), (37, 42), (42, 47)],
        ):
            m = np.zeros((64, 80))
            m[a + i : z + i, :] = 1
            m[z + i] = 0.5
            if k == "skin":
                m[:16] = 1
            if k == "logo":
                m[:, 4:] = 0
            p[k] = replace(r, mask=m, kind=k)
        lock = locks(b, p)
        mask = pressure(b, p, r)
        y = correct(b, p, r, True)
        changed = np.any(y.rgb != b.rgb, axis=-1)
        assert np.array_equal(mask, changed) and changed.any() and valid(y.rgb)
        for k, v in p.items():
            sel = v.mask == 1
            assert sel.any() and b.rgb[sel].tobytes() == y.rgb[sel].tobytes()
        assert b.rgb[~mask].tobytes() == y.rgb[~mask].tobytes()
        assert de00(lab(b), lab(y))[lock == 1].max() == 0
        a, c, h = polar(ok(b.rgb[mask]))
        aa, cc, hh = polar(ok(y.rgb[mask]))
        assert (
            abs(a - aa).max() < 1e-6 and abs((h - hh + 180) % 360 - 180).max() < 0.001
        )
        assert np.allclose(cc / c, 1 - 0.12 * (1 - lock[mask]), atol=1e-6)
        metrics.append(
            dict(
                frame=i,
                locked=int((lock == 1).sum()),
                edited=int(mask.sum()),
                locked_mismatch=int(changed[lock == 1].sum()),
                soft=int(((lock > 0) & (lock < 1) & mask).sum()),
            )
        )
        if i == 0:
            np.savez_compressed(
                out / "before_after.npz",
                before=b.rgb,
                after=y.rgb,
                lock=lock,
                selected=mask,
            )
            Image.fromarray(
                np.rint(255 * np.hstack([b.rgb, y.rgb]) ** (1 / 2.4)).astype("uint8")
            ).resize((800, 320), 0).save(out / "preview.png")
        with pytest.raises(ValueError):
            correct(chart(i + 1), p, r, True)
    save("locks", frames=metrics)
    assert sum(t["soft"] for t in metrics) > 0


@pytest.mark.parametrize(
    "bad",
    [
        "nan",
        "shape",
        "over",
        "negative",
        "source",
        "unknown",
        "missing",
        "false",
        "empty",
        "bool",
        "none",
        "time",
        "unapproved",
    ],
)
def test_fail_closed(bad):
    b = chart()
    p, r = bundle(b)
    r = replace(r, kind="skin")
    p["skin"] = {
        "nan": replace(r, mask=r.mask * np.nan),
        "shape": replace(r, mask=r.mask[:2]),
        "over": replace(r, mask=r.mask * 2),
        "negative": replace(r, mask=-r.mask),
        "source": replace(r, key=host(np.ones((1, 1, 3))).key),
        "unknown": replace(r, state="UNKNOWN"),
        "missing": None,
        "false": replace(r, evidence=True),
        "empty": replace(r, mask=r.mask * 0),
        "bool": True,
        "none": None,
        "time": replace(r, key=chart(1).key),
        "unapproved": r,
    }[bad]
    if bad == "missing":
        del p["skin"]
    with pytest.raises(ValueError):
        correct(b, p, replace(r, kind="roi"), bad != "unapproved")


def test_palette():
    x = np.ones((80, 100, 3)) * 0.5
    x[:, :20] = [1, 0, 0]
    b = host(x)
    p, r = bundle(b)
    q = palette(b, semantic=replace(r, mask=(x[..., 0] == 1).astype(float)))
    assert (
        q["area"].sum() == 0.2
        and q["neutral"] == 0.8
        and q["semantic"].sum() == 1
        and q["chroma"].sum() == 1
    )
    assert palette(b)["semantic"] == "NOT_ASSESSED"
    assert palette(b, 4)["area"].sum() == 0.2
    assert q["saliency"].max() > 0 and q["gaze"] == "NOT_ASSESSED"
    for color in [[0.87, 0.81, 0.93], [0.53, 0.55, 0.56], [0.5, 0.5, 0.5], [1, 0, 0]]:
        b = host(np.tile(color, (32, 32, 1)))
        p, r = bundle(b)
        assert not pressure(b, p, r).any()


def test_time():
    t = Tracker()
    h = np.eye(72)
    k, a, e = t.update(frame(), h[71])
    for i in range(1, 12):
        k, z, e = t.update(frame(i), h[0])
        assert abs((z - a + 180) % 360 - 180) <= 4 and np.isclose(
            e, cost(k, z) @ t.hist / t.hist.sum()
        )
        a = z
    t.update(frame(12), h[18], True)
    assert np.array_equal(t.hist, h[18])
    t.update(frame(14), h[0])
    assert np.isclose(t.hist[18], np.exp(-0.08 / 0.35))
    assert t.update(frame(15), np.zeros(72))[0] == "NEUTRAL"


def test_codec(tmp_path):
    tmp_path = tmp_path / "codec"
    stats = media.synthetic(tmp_path)
    for name, v in stats.items():
        path = tmp_path / name
        sha = digest(path.read_bytes())
        for route in ["python", "zscale"]:
            assert v[route]["enabled"]
            buffers = list(media.read_sdr(path, "SDR-confirmed:fixture", route, stats))
            assert len(buffers) == 3 and [b.frame.pts for b in buffers] == v["pts"]
            for b in buffers:
                assert highlights(b)["superwhite"][32, -30].all()
                with pytest.raises(ValueError):
                    b.step("EOTF")
        assert sha == digest(path.read_bytes())
        stats[name]["python"]["enabled"] = False
        with pytest.raises(ValueError):
            list(media.read_sdr(path, "SDR-confirmed:fixture", "python", stats))


def test_gbr_output(tmp_path):
    x = np.zeros((64, 64, 3), dtype="f")
    x[:] = [0.2, 0.4, 0.7]
    g = x.copy()
    g[:] = [0.95, 0.05, 0.12]
    mask = np.zeros(x.shape[:2])
    mask[:8, :8] = 1
    mask[8] = 0.5
    b = composite(display(x), display(g), mask)
    assert np.array_equal(b.rgb[mask == 1], g[mask == 1]) and np.array_equal(
        b.rgb[mask == 0], x[mask == 0]
    )
    assert np.array_equal(media.unpack(media.pack(x), 64, 64), x)
    path = tmp_path / "delivery.mkv"
    media.export709(b, path)
    v = media.probe(path)["streams"][0]
    assert (
        v["color_range"] == "tv"
        and v["pix_fmt"] == "yuv444p10le"
        and all(
            v[k] == "bt709"
            for k in ["color_transfer", "color_primaries", "color_space"]
        )
    )
    raw = media.command(
        media.ff
        + ["-i", str(path), "-pix_fmt", "yuv444p10le", "-f", "rawvideo", "pipe:1"]
    )
    y = media.decode(np.frombuffer(raw, "<u2").reshape(3, 64, 64))
    save("export", max_error=abs(y - b.rgb).max(), tags=v)
    assert abs(y - b.rgb).max() < 0.004
    (out / "delivery.mkv").write_bytes(path.read_bytes())
    sha = digest(path.read_bytes())
    with pytest.raises(FileExistsError):
        media.export709(b, path)
    assert digest(path.read_bytes()) == sha


def test_provenance():
    b = chart()
    p, r = bundle(b)
    p["product"] = p["skin"]
    with pytest.raises(ValueError):
        correct(b, p, r, True)
    with pytest.raises(ValueError):
        r.mask.setflags(write=True)
    for k in KINDS:
        p, r = bundle(b)
        p[k] = replace(p[k], state="UNKNOWN")
        with pytest.raises(ValueError):
            correct(b, p, r, True)
    with pytest.raises(ValueError):
        Frame("a" * 64, 0, Fraction(1, 25), Fraction(25), "UNKNOWN!")
    with pytest.raises(ValueError):
        Frame("a" * 64, True, Fraction(1, 25), Fraction(25), "synthetic")
    with pytest.raises(ValueError):
        ingest(log().rgb, frame(), SONY, "full10")
    with pytest.raises(ValueError):
        log().step("EOTF")
    with pytest.raises(ValueError):
        log().step("SDR_PREVIEW", consent=True)


def test_proxy():
    report = {}
    for name in GENRES:
        x = np.ones((128, 240, 3)) * [0.8, 0.82, 0.83]
        x[:, 48:96] = {
            "luxury": [0.65, 0.52, 0.38],
            "children": [0.98, 0.7, 0.8],
            "industrial": [0.3, 0.47, 0.56],
            "interview": [0.5, 0.3, 0.22],
            "fog": [0.68, 0.7, 0.73],
        }[name]
        x[5:8, 5:8] = [1, 0, 0]
        b = host(x)
        a = palette(b, genre=name)
        d = palette(b, 4, genre=name)
        report[name] = dict(
            area_L1=abs(a["area"] - d["area"]).sum(),
            logo_pixels=9,
            neutral=a["neutral"],
            proxy_neutral=d["neutral"],
        )
        assert report[name]["area_L1"] < 0.001 and a["area"].sum() > 0
    save("proxy", results=report)


def test_temporal_resets():
    tr = Tracker()
    v = np.eye(72)
    tr.update(frame(), v[0])
    for i, f in enumerate(
        [
            replace(frame(1), source="f" * 64),
            replace(frame(2), source="f" * 64, tb=Fraction(1, 30)),
            frame(0),
        ],
        1,
    ):
        tr.update(f, v[i])
        assert np.array_equal(tr.hist, v[i])


def test_near_cusps():
    for h in [29.23, 142.495, 264.052, 0, 360]:
        l = np.linspace(0.001, 0.999, 500)
        c = limit(l, h, 32)
        y = fast(l, h, c * 0.96)
        assert np.max(abs(y - c)) < 3e-8 and inside(rgb(cart(l, y, h))).all()


def test_ramp():
    v = np.linspace(0.01, 0.99, 512)
    b = host(np.tile(v[None, :, None], (8, 1, 3)))
    p, r = bundle(b)
    y = correct(b, p, r, True)
    assert np.array_equal(b.rgb, y.rgb) and np.all(np.diff(y.rgb[0, :, 0]) > 0)
    x = chart()
    p, r = bundle(x)
    a = correct(x, p, r, True)
    z = chart(1)
    p, r = bundle(z)
    b = correct(z, p, r, True)
    assert np.array_equal(a.rgb, b.rgb)


def test_mov_unknown(tmp_path):
    src = Path("evidence/initial/pr444.mov")
    if src.exists():
        with pytest.raises(ValueError):
            list(media.read_sdr(src, "SDR-confirmed:fixture", "python", {}))
    else:
        pytest.fail("missing regression fixture")


def test_reference_primary():
    assert np.allclose(
        ok(np.eye(3)),
        [
            [0.627955, 0.224863, 0.125846],
            [0.86644, -0.233888, 0.179498],
            [0.452014, -0.032457, -0.311528],
        ],
        atol=2e-6,
    )


def test_code_domain():
    x = np.array(
        [[[64, 502, 940, 960, 980, 1000, 1019]], [[512] * 7], [[512] * 7]],
        dtype=np.uint16,
    )
    y = media.decode(x)
    assert abs(y[0, -1, 0] - 955 / 876) < 1e-7
    assert np.array_equal(y[0, :3, 0], [0, 0.5, 1])
    with pytest.raises(ValueError):
        ingest(x.transpose(1, 2, 0), frame(), SONY, "expanded")


def test_safe_sdr():
    x = np.linspace(0, 1, 102 * 3, dtype="f").reshape(6, 17, 3)
    b = display(x)
    assert np.array_equal(x, b.rgb)
    e = b.step("EOTF")
    assert np.allclose(e.rgb, x**2.4)
    for op in ("IDT", "ODT", "RGC", "EOTF", "AP1"):
        with pytest.raises(ValueError):
            e.step(op)
    with pytest.raises(ValueError):
        palette(log())
    with pytest.raises(ValueError):
        palette(b)


def test_white_edges():
    x = np.ones((8, 8, 3), dtype="f")
    b = host(x)
    p, r = bundle(b)
    assert np.array_equal(correct(b, p, r, True).rgb, b.rgb)
    assert np.allclose(palette(b)["neutral"], 1)
