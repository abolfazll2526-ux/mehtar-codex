import hashlib, os, stat, subprocess, json
from .contracts import digest, validate, safe, load
from . import __version__

STANDARD='57fb5a747ce43ae38fc8c2c8eab6c2b0f11f4be891005d8716864c24a1fbb721'
REAL={'STANDARD':'MEHTAR-Standard-v1.0.zip',**{k:k+'.mp4' for k in ('C1517','C1531','C1532','C1534')}}
FIX={'FIXTURE':'نمونه.txt'}
SYN='SYNTHETIC_FIXTURE_ONLY'
PASS='EXECUTED_PASS'

def inspect(root,key,name):
    p=safe(root/name)
    row=dict(source_id=key,canonical_name=name,exists=p.exists(),permission='FIXTURE_ONLY' if key=='FIXTURE' else 'READ_ONLY',
             mime=None,sha256=None,bytes=None,status='BLOCKED',reason='MISSING')
    if not row['exists']: return row
    if not p.is_file():raise ValueError('nonregular')
    with os.fdopen(os.open(p,os.O_RDONLY|os.O_NOFOLLOW),'rb') as f:
        before=os.fstat(f.fileno())
        if not stat.S_ISREG(before.st_mode):raise ValueError('type')
        h=hashlib.sha256()
        n=0
        for chunk in iter(lambda:f.read(1048576),b''):
            n+=len(chunk)
            h.update(chunk)
        row.update(bytes=n,sha256=h.hexdigest(),reason='CORRUPT' if n else 'EMPTY',mime='application/octet-stream')
        if key=='STANDARD':
            ok=h.hexdigest()==STANDARD
            mime='application/zip'
        elif key=='FIXTURE':
            ok=h.digest()==hashlib.sha256('مهتر'.encode()).digest()
            mime='text/plain'
        else:
            f.seek(0)
            ok=f.read(8)[4:]==b'ftyp'
            mime='video/mp4'
            if ok:
                r=subprocess.run(['ffprobe','-v','error','-protocol_whitelist','file','-f','mov','-select_streams','v:0','-show_entries','stream=codec_type,width,height','-of','json',str(p)],capture_output=True,timeout=20)
                ok=r.returncode==0 and not r.stderr and any(s.get('width',0)>0 and s.get('height',0)>0 for s in json.loads(r.stdout)['streams'])
        after=p.stat()
        if (before.st_dev,before.st_ino,before.st_ctime_ns,before.st_size)!=(after.st_dev,after.st_ino,after.st_ctime_ns,n):
            raise ValueError('changed')
        if ok: row.update(status=PASS,reason=None,mime=mime)
    return row

def build(root,scope):
    root=safe(root)
    if not root.is_dir():raise ValueError('input root')
    names=FIX if scope==SYN else REAL
    rows=[]
    for k,v in names.items():
        if any(p.name.casefold()==v.casefold() and p.name!=v for p in root.iterdir()):
            raise ValueError('noncanonical or ambiguous')
        rows.append(inspect(root,k,v))
    core=dict(version=__version__,scope=scope,sources=rows)
    obj=dict(core=core,core_sha256=digest(core),input_root=str(root))
    check(obj)
    return obj

def check(obj):
    validate('input_manifest',obj)
    c=obj['core']
    if digest(c)!=obj['core_sha256']:raise ValueError('digest')
    names=FIX if c['scope']==SYN else REAL
    pairs=[(r['source_id'],r['canonical_name']) for r in c['sources']]
    if pairs!=list(names.items()):raise ValueError('ID/name mismatch')

def verify(path):
    obj=load(safe(path))
    check(obj)
    if build(obj['input_root'],obj['core']['scope'])!=obj:raise ValueError('changed manifest or input')
    return obj
