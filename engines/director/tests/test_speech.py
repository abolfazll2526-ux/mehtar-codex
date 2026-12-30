from mehtar.review import *
import pytest
@pytest.mark.parametrize('x,y',[('مي روم','می‌روم'),('كودك','کودک'),('25','۲۵'),('٢۵','۲۵'),('خونه','خونه'),('می‌خوام','می‌خوام')])
def test_fa(x,y):assert norm(x)==y
@pytest.mark.parametrize('x,y',[(-1,2),(4,4),(5,2),(1,800)])
def test_times(x,y):
    with pytest.raises(ValueError):bounds(x,y,640)
def test_interval():
    assert bounds(0,640,700)['frames_inclusive']==[0,0]
    assert bounds(639,641,700)['frames_inclusive']==[0,1]
def test_cancel():
    x=np.linspace(-1,1,100)
    assert channels(np.stack([x,-x],1))['phase_risk']
def test_unavailable(tmp_path,monkeypatch):
    import mehtar.speech as m
    monkeypatch.setattr(m,'W',tmp_path)
    with pytest.raises(FileNotFoundError):m.init('tiny')
@pytest.mark.parametrize('field',['project','speaker','audio_sha256'])
def test_split(field):
    a=dict(speaker='A',project='X',audio_sha256='a',approved=True,split='train')
    b=dict(speaker='B',project='Y',audio_sha256='b',approved=True,split='test')
    assert partition([a,b])
    b[field]=a[field]
    with pytest.raises(ValueError):partition([a,b])
def test_unapproved():
    with pytest.raises(ValueError):partition([dict(approved=False)])
@pytest.mark.parametrize('case',['silence','noise','overlap'])
def test_challenge(tmp_path,case):
    y=np.zeros(32000)
    if case=='noise':y=np.random.default_rng(44).normal(0,.01,32000)
    if case=='overlap':y=sum(pcm(D/'audio'/(k+'-raw.wav'))[:32000] for k in keys[:2])/2
    p=tmp_path/'challenge.wav'
    with wave.open(str(p),'wb') as f:
        f.setparams((1,2,16000,0,'NONE','NONE'));f.writeframes((y*32767).astype('<i2').tobytes())
    r=init('silero')(p)
    print('SYNTHETIC_FIXTURE_ONLY',case,r)
    assert bool(r)==(case=='overlap')
    assert all('speaker' not in v for v in spans(r,len(y)))
def test_real_outputs():
    words=load(D/'words.json')
    assert len(words)==18
    for k in keys:
        for w in words[k+'-raw-tiny']:
            assert w['clip_hash']==sha(D/w['evidence']) and w['speaker']=='UNKNOWN'
        assert load(D/'benchmark.json')['WER']==NA
        assert (D/(k+'.srt')).read_text().count('-->')==len(words[k+'-raw-tiny'])
