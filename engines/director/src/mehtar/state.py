import hashlib,uuid
from . import __version__
from .contracts import validate,load,safe,encode
from .manifest import PASS,verify

def ready(m):
    return all(r['status']==PASS for r in m['core']['sources'])

def make(m,run_id=None):
    s=dict(phase=0,version=__version__,scope=m['core']['scope'],core_sha256=m['core_sha256'],
           manifest_sha256=hashlib.sha256(encode(m)+b'\n').hexdigest(),run_id=run_id or uuid.uuid4().hex,
           applied=False,render_executed=False,phase1='NOT_ASSESSED',owner_approved=False,
           art='NOT_ASSESSED',employer_reference_is_criterion=False,status=PASS if ready(m) else 'BLOCKED')
    validate('phase_status',s)
    return s

def read(out):
    out=safe(out)
    s=load(safe(out/'state.json'))
    validate('phase_status',s)
    p=safe(out/'input_manifest.json')
    if hashlib.sha256(p.read_bytes()).hexdigest()!=s['manifest_sha256'] or make(verify(p),s['run_id'])!=s:
        raise ValueError('inconsistent state')
    return s
