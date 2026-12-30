import sys, resource, time, subprocess, json
from pathlib import Path

start = time.monotonic()
proc = subprocess.run(
    [
        sys.executable,
        "-m",
        "pytest",
        "-p",
        "no:cacheprovider",
        "-vv",
        "-s",
        *sys.argv[1:],
    ]
)
print(
    json.dumps(
        dict(
            seconds=time.monotonic() - start,
            maxrss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
            exitcode=proc.returncode,
        )
    )
)
sys.exit(proc.returncode)
