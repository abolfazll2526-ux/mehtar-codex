"""Run from project root with path to extracted source bundle."""
from pathlib import Path
import hashlib,json,sys,zipfile
root=Path(sys.argv[1])
def sha(b):return hashlib.sha256(b).hexdigest()
def check(b,h,n):
    if len(b)!=n or sha(b)!=h: raise ValueError(h)
for l in (root/'SHA256SUMS.txt').read_text().splitlines():
    h,f=l.split(maxsplit=1)
    b=(root/f).read_bytes()
    check(b,h,len(b))
    print('SHA OK',f,h)
for r in json.loads((root/'SOURCE-MANIFEST.json').read_text())['sources']:
    b=(root/r['path']).read_bytes()
    check(b,r['verified_sha256'],r['bytes'])
    if 'expected_sha256' in r:check(b,r['expected_sha256'],r['bytes'])
    else:
        s=b.decode()
        print('HISTORICAL_REPORT',r['path'],len(s),'chars',s.count('NOT_ASSESSED'),'NOT_ASSESSED mentions')
with zipfile.ZipFile(next((root/'02-Standard').glob('*.zip'))) as z:
    if z.testzip():raise ValueError('CRC')
    for f,m in json.loads(z.read('MANIFEST.json')).items():
        if f=="validation":print("reported",m);continue
        check(z.read(f),m['sha256'],m['bytes'])
        p=root/'02-Standard'/f
        if p.exists() and p.read_bytes()!=z.read(f):raise ValueError(f)
        print('inner OK',f)
    a=json.loads(z.read('MEHTAR-Standard-Rules-v1.0.json'))
    seen=set()
    for section in a['sections']:
        for r in section['rules']:
            if r['id'] in seen or not all(r[k].strip() for k in ['requirement_fa','verification_fa','title_fa','kind','scope']): raise ValueError(r['id'])
            seen.add(r['id'])
            print(r['id'],r['kind'],r['scope'],r['title_fa'],sha(json.dumps(r,sort_keys=True).encode()))
    if len(seen)!=105:raise ValueError('rule count')
road=json.loads((root/'04-Contracts/roadmap.json').read_text())
for p in road['phases']:print(p['id'],p['name'],p['outputs'])
if not set(map(str,range(17)))<={p['id'] for p in road['phases']}:raise ValueError('roadmap')
print(road['acceptance'])
