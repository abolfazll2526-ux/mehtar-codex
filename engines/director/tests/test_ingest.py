import pytest,subprocess
from mehtar.ingest import *

def dirs(p):
    for n in ('logs','proxies','audio_16k','frame_maps','raw'):(p/n).mkdir(parents=True)
    return p

def synthetic(p,kind='cfr'):
    out=p/'fixture.mov'
    cmd=['ffmpeg','-v','error','-f','lavfi','-i',('color=c=red:' if kind=='repeat' else 'testsrc2=')+'size=96x64:rate=25:duration=0.6']
    if kind=='offset':cmd+=['-itsoffset','0.12','-f','lavfi','-i','sine=duration=0.6:sample_rate=48000','-c:a','pcm_s16le']
    if kind=='vfr':cmd+=['-vf',"select='not(eq(n,5))'"]
    subprocess.run(cmd+['-fps_mode','passthrough','-c:v','libx264','-bf','0','-threads','1',out],check=True)
    return out

@pytest.mark.parametrize('kind',['vfr','cfr','repeat','offset'])
def test_synthetic(tmp_path,kind):
    p=synthetic(tmp_path,kind)
    before=(sha(p),p.stat().st_mtime_ns)
    out=dirs(tmp_path/'one')
    a=process(p,out,'TEST',before[0])
    assert before==(sha(p),p.stat().st_mtime_ns)
    assert a['cadence']==('VFR' if kind=='vfr' else 'CFR')
    assert a['frames']==(14 if kind=='vfr' else 15)
    assert a['mapping']['end_drift_s']=='0'
    assert a['pixel_matches']==a['frames']
    if kind=='offset':
        assert a['audio']['mismatch'] and F(a['audio']['start_offset_s'])==F(3,25)
    else: assert a['audio']=={'status':'NO_AUDIO'} and not list((out/'audio_16k').iterdir())
    if kind=='repeat':assert a['duplicates']==14
    if kind=='cfr':
        out2=dirs(tmp_path/'two')
        process(p,out2,'TEST',before[0])
        for file in ['frame_maps/TEST.json','proxies/TEST.mp4','raw/TEST/original.sha']:
            assert sha(out/file)==sha(out2/file)

@pytest.mark.parametrize('case',['empty','truncated','hash','damaged'])
def test_corruption(tmp_path,case):
    p=synthetic(tmp_path)
    b=p.read_bytes()
    if case=='empty':p.write_bytes(b'')
    if case=='truncated':p.write_bytes(b[:len(b)//2])
    if case=='damaged':
        i=b.index(b'mdat')+4
        p.write_bytes(b[:i]+bytes(1000)+b[i+1000:])
    with pytest.raises(ValueError):process(p,dirs(tmp_path/'x'),'TEST','0'*64 if case=='hash' else sha(p))

@pytest.mark.parametrize('rows',[[0,1,1],[1,0],[1,None],[],[0,0.2]])
def test_wrong_pts(rows):
    with pytest.raises(ValueError):timeline([dict(pts=x) for x in rows],F(1,25))

def test_drift():
    ts=[F(i*1001,30000) for i in range(30001)]
    assert compare(ts,[t+7 for t in ts])['max_error_s']=='0'
    assert compare(ts,[F(i,30) for i in range(len(ts))])['end_drift_s']=='-1'
    assert avcheck(0,10,0,F(101,10),F(1,25))['mismatch']
    with pytest.raises(ValueError):compare(ts,ts[:-1])

def test_reject_duplicate():
    with pytest.raises(ValueError):unique([dict(source_id='X')]*2,'source_id')

def test_missing_real(tmp_path):
    with pytest.raises(ValueError):ingest(tmp_path,tmp_path.parent/'missing-input')
    with pytest.raises(ValueError):ingest(tmp_path,tmp_path/'nested')

def test_wrong_metadata(tmp_path,monkeypatch):
    import mehtar.ingest as mod
    monkeypatch.setattr(mod,'probe',lambda *args:{'streams':[dict(codec_type='video',width=1,height=1,avg_frame_rate='0/1')]})
    with pytest.raises(ValueError):streams(None,None)

def test_missing_tail():
    with pytest.raises(ValueError):compare([F(i,25) for i in range(132)],[F(i,25) for i in range(131)])

def test_rollover():
    from mehtar.verify_ingest import tc25
    assert tc25('23:59:59:24',1)=='00:00:00:00'
    with pytest.raises(ValueError):tc25('23:59:59:25',1)

def test_real_shin():
    root=os.getenv('SHIN_ROOT')
    if not root:pytest.skip('set SHIN_ROOT for source recheck')
    from mehtar.verify_ingest import verify
    d=Path('workspace/phase1')
    result=verify(d,root)
    assert {k:r['frames'] for k,r in result.items()}=={'C1565':132,'C1568':300,'C1570':132}
    s=load(d/'state.json')
    assert set(s['historical'].values())=={'BLOCKED'} and not s['applied'] and not s['render_executed']
    assert s['phase2']=='NOT_ASSESSED' and not s['employer_reference_is_criterion']

def test_bad_index(tmp_path):
    from mehtar.verify_ingest import verify
    atomic(tmp_path/'state.json',{'evidence_index_sha256':'0'*64})
    atomic(tmp_path/'evidence_index.json',[])
    with pytest.raises(ValueError):verify(tmp_path)
