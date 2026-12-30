import os, subprocess, json, hashlib
from pathlib import Path
import pytest
from jsonschema import ValidationError,Draft202012Validator
from mehtar import manifest as m, state, preflight
from mehtar.contracts import atomic,load,encode,digest
from mehtar.cli import FUTURE

@pytest.fixture
def data(tmp_path):
    root=tmp_path/'ورودی'
    root.mkdir()
    p=root/m.FIX['FIXTURE']
    p.write_text('مهتر')
    return root,tmp_path/'خروجی',p

def cli(code,*args):
    r=subprocess.run(['mehtar',*args],capture_output=True,text=True)
    assert r.returncode==code,(r.stdout,r.stderr)
    return r.stdout.strip()

def test_fixture_roundtrip(data):
    root,out,p=data
    before=(p.read_bytes(),p.stat().st_mtime_ns)
    s=json.loads(cli(0,'preflight','--input-root',root,'--output-root',out,'--fixture-only'))
    assert s['scope']==m.SYN and not s['applied'] and not s['render_executed']
    assert json.loads(cli(0,'status','--output-root',out))==s
    assert json.loads(cli(0,'verify-manifest','--manifest',out/'input_manifest.json'))['scope']==m.SYN
    assert before==(p.read_bytes(),p.stat().st_mtime_ns)
    assert 'نمونه.txt' in (out/'input_manifest.json').read_text()
    assert len(list(out.iterdir()))==3
    p.write_text('تغییر')
    cli(1,'verify-manifest','--manifest',out/'input_manifest.json')
    cli(1,'status','--output-root',out)

def test_deterministic(data):
    root,out,p=data
    out.mkdir()
    (out/p.name).write_bytes(p.read_bytes())
    assert m.build(root,m.SYN)['core_sha256']==m.build(out,m.SYN)['core_sha256']

@pytest.mark.parametrize('raw,reason',[(None,'MISSING'),(b'','EMPTY'),(b'junk','CORRUPT'),(b'0000ftypinvalid','CORRUPT')])
def test_invalid_media(data,raw,reason):
    root,out,p=data
    if raw is not None:(root/'C1517.mp4').write_bytes(raw)
    d=m.build(root,'PROJECT_INPUTS')
    assert d['core']['sources'][1]['reason']==reason and not state.ready(d)

@pytest.mark.parametrize('raw',[None,b'',b'no'])
def test_bad_cli(data,raw):
    root,out,p=data
    if raw is None:p.unlink()
    else:p.write_bytes(raw)
    cli(1,'preflight','--input-root',root,'--output-root',out,'--fixture-only')
    cli(1,'status','--output-root',out)

@pytest.mark.parametrize('case',['duplicate','traversal','extra','digest','nan','scope','id'])
def test_contract(data,case):
    root,out,p=data
    a=m.build(root,m.SYN)
    c=a['core']
    row=c['sources'][0]
    if case=='duplicate':c['sources'].append(dict(row,bytes=3))
    if case=='traversal':row['canonical_name']='../x'
    if case=='extra':row['new']=1
    if case=='nan':row['bytes']=float('nan')
    if case=='scope':c['scope']='PROJECT_INPUTS'
    if case=='id':row['source_id']='C1532'
    with pytest.raises((ValueError,ValidationError)):
        a['core_sha256']='a'*64 if case=='digest' else digest(c)
        m.check(a)

@pytest.mark.parametrize('v',['NaN','Infinity','-Infinity','1e999','{"a":1,"a":2}','{'])
def test_strict_json(data,v):
    p=data[2]
    p.write_text(v)
    with pytest.raises(ValueError):load(p)

@pytest.mark.parametrize('case',['same','nested','parent','up','link','outlink','child','filelink'])
def test_paths(data,case):
    root,out,p=data
    if case=='same':out=root
    if case=='nested':out=root/'x'
    if case=='parent':out=root.parent
    if case=='up':out=out/'..'/'bad'
    if case=='link':
        p.unlink()
        p.symlink_to(out)
    if case=='outlink':out.symlink_to(root)
    if case=='child':
        out.mkdir()
        (out/'state.json').symlink_to(p)
    if case=='filelink':
        p.rename(out)
        p.symlink_to(out)
    with pytest.raises(ValueError):preflight.run(root,out,m.SYN)

@pytest.mark.parametrize('cmd',FUTURE)
def test_future(cmd,tmp_path):
    assert cli(2,cmd,'--output-root',tmp_path)=='NOT_ASSESSED'
    assert not list(tmp_path.iterdir())

def test_atomic_failure(data,monkeypatch):
    p=data[2]
    def fail(*_):raise OSError()
    monkeypatch.setattr(os,'replace',fail)
    with pytest.raises(OSError):atomic(p,{})
    assert p.read_text()=='مهتر' and len(list(p.parent.iterdir()))==1

@pytest.mark.parametrize('key',['applied','render_executed','owner_approved','employer_reference_is_criterion'])
def test_invalid_state(data,key):
    root,out,p=data
    s=preflight.run(root,out,m.SYN)
    s[key]=True
    atomic(out/'state.json',s)
    with pytest.raises(ValidationError):state.read(out)

def test_schemas():
    for f in Path('schemas').glob('*.json'):
        Draft202012Validator.check_schema(load(f))
        assert f.read_bytes()==(Path('src/mehtar')/f.name).read_bytes()

def test_ambiguous(data):
    root,out,p=data
    (root/'C1517.MP4').write_bytes(b'x')
    with pytest.raises(ValueError):m.build(root,'PROJECT_INPUTS')

def test_source_standard(tmp_path):
    if not os.environ.get('MEHTAR_INPUT'):pytest.skip('original standard required')
    root=Path(os.environ['MEHTAR_INPUT'])
    p=root/m.REAL['STANDARD']
    before=(hashlib.sha256(p.read_bytes()).hexdigest(),p.stat().st_mtime_ns)
    assert before[0]==m.STANDARD
    out=tmp_path/'audit'
    s=json.loads(cli(1,'preflight','--input-root',root,'--output-root',out))
    assert s['status']=='BLOCKED'
    rows=m.verify(out/'input_manifest.json')['core']['sources']
    assert rows[0]['status']==m.PASS and all(i['reason']=='MISSING' for i in rows[1:])
    assert before==(hashlib.sha256(p.read_bytes()).hexdigest(),p.stat().st_mtime_ns)
