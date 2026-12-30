import os,platform,shutil,subprocess,sys
from pathlib import Path
from .contracts import safe,atomic
from .manifest import build
from .state import make

def fingerprint(out):
    versions={}
    for t in ('ffmpeg','ffprobe','git'):
        versions[t]=subprocess.check_output([t,'--version' if t=='git' else '-version'],text=True,timeout=10).splitlines()[0]
    return dict(os=platform.freedesktop_os_release()['PRETTY_NAME'],kernel=platform.release(),
        python=sys.version,architecture=platform.machine(),cpu=next((l.split(':')[-1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),'UNKNOWN'),
        logical=os.cpu_count(),affinity=len(os.sched_getaffinity(0)),ram_bytes=os.sysconf('SC_PAGE_SIZE')*os.sysconf('SC_PHYS_PAGES'),
        disk_bytes=shutil.disk_usage(out)._asdict(),gpu_nodes=[str(p) for p in Path('/dev').glob('nvidia[0-9]*')]+[str(p) for p in Path('/dev/dri').glob('render*')],
        nvidia_smi=bool(shutil.which('nvidia-smi')),gpu_compute='NOT_ASSESSED',tools=versions)

def run(root,out,scope):
    root,out=safe(root),safe(out)
    if root==out or root in out.parents or out in root.parents:raise ValueError('overlap')
    m=build(root,scope)
    s=make(m)
    out.mkdir(parents=True,exist_ok=True)
    for name in ['input_manifest.json','state.json','environment.json']:safe(out/name)
    atomic(out/'environment.json',fingerprint(out))
    atomic(out/'input_manifest.json',m)
    atomic(out/'state.json',s)
    return s
