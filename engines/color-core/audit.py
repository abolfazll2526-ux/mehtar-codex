"""Static inventory and integrity checks on a user-supplied recovery archive."""

from pathlib import Path
import zipfile, hashlib, json, ast, io, sys


def sha(b):
    return hashlib.sha256(b).hexdigest()


def inspect_archive(filename):
    raw = Path(filename).read_bytes()
    assert (
        sha(raw) == "5c3f8fad6a253e6a67ec70f459e4ca9ab429bfce31e40bb92cb524757cb68e37"
    )
    z = zipfile.ZipFile(io.BytesIO(raw))
    assert z.testzip() is None
    checked = {}
    for line in z.read("SHA256SUMS.txt").decode().splitlines():
        key, name = line.split(maxsplit=1)
        b = z.read(name)
        assert sha(b) == key
        entry = checked[name] = {"sha256": key, "bytes": len(b)}
        if name.endswith((".txt", ".md", ".py")):
            s = b.decode("utf-8-sig")
            entry["lines"] = len(s.splitlines())
            entry["headings"] = [
                t[:100]
                for t in s.splitlines()
                if t.startswith(("# ", "## ", "### ", "بخش "))
            ]
        if name.endswith(".py"):
            tree = ast.parse(s)
            entry["units"] = [
                dict(
                    name=n.name,
                    start=n.lineno,
                    end=n.end_lineno,
                    checks=sum(
                        isinstance(x, (ast.Assert, ast.Raise)) for x in ast.walk(n)
                    ),
                    calls=sorted(
                        set(
                            ast.unparse(x.func)[:80]
                            for x in ast.walk(n)
                            if isinstance(x, ast.Call)
                        )
                    ),
                )
                for n in ast.walk(tree)
                if isinstance(n, (ast.ClassDef, ast.FunctionDef))
            ]
            assert (
                Path("reference") / Path(name).parent.name / Path(name).name
            ).read_bytes() == b
    meta = json.loads(z.read("00-MISSING-ORIGINALS.json"))
    inner = next(n for n in checked if n.endswith(meta["recovered"]["name"]))
    assert sha(z.read(inner)) == meta["recovered"]["sha256"]
    sub = zipfile.ZipFile(io.BytesIO(z.read(inner)))
    assert len(sub.namelist()) == 2 and sub.testzip() is None
    for name in sub.namelist():
        assert sub.read(name) == z.read(str(Path(inner).parent / Path(name).name))
    print(
        json.dumps(
            dict(
                sha256=sha(raw),
                crc="OK",
                count=len(checked),
                entries=checked,
                absent=[
                    x["name"]
                    for x in meta["originals_not_in_this_archive"]
                    if x["reported_sha256"]
                    not in [v["sha256"] for v in checked.values()]
                ],
            ),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    inspect_archive(sys.argv[1])
