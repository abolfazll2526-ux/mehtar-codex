"""Read-only probe or independent local verification."""

import argparse, os, subprocess, sys, json
from pathlib import Path
from media import probe, audit, synthetic


def main():
    p = argparse.ArgumentParser()
    s = p.add_subparsers(dest="mode", required=True)
    s.add_parser("probe").add_argument("file")
    s.add_parser("verify").add_argument("new_folder")
    s.add_parser("codec").add_argument("new_folder")
    s.add_parser("benchmark")
    a = p.parse_args()
    if a.mode == "probe":
        info = probe(a.file)
        print(json.dumps({"audit": audit(info), "probe": info}, indent=2))
    elif a.mode == "verify":
        out = Path(a.new_folder).absolute()
        out.mkdir()
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-p",
                "no:cacheprovider",
                "-vv",
                "-s",
                "test_rebuild.py",
            ],
            env=dict(os.environ, OUTPUT=str(out)),
            cwd=Path(__file__).parent,
            check=True,
        )
    elif a.mode == "codec":
        res = synthetic(a.new_folder)
        if not all(v[k]["enabled"] for v in res.values() for k in ("python", "zscale")):
            raise SystemExit(1)
    else:
        from bench import bench

        bench()


if __name__ == "__main__":
    main()
