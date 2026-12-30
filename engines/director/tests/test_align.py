import pytest
from mehtar.align import *
@pytest.mark.parametrize('tokens',[[1,1],[1,2,2],[1,2]])
def test_ctc(tokens):
    truth=[0]
    for i in tokens:truth.extend([i,0])
    lp=np.eye(3)[truth]*10
    states=viterbi(lp,tokens)
    assert list(states)==list(range(len(truth)))
def test_impossible():
    with pytest.raises(ValueError):viterbi(np.ones((2,3)),[1,1])
def test_exact():
    f=dict(time_base='1/30000',frames=[dict(frame_index=i,source_pts=i*1001,start_s=str(F(i*1001,30000)),end_s=str(F((i+1)*1001,30000))) for i in range(3)])
    assert mapping(0,533,f)['frames']==[0,0]
    assert mapping(0,534,f)['frames']==[0,1]
    with pytest.raises(ValueError):mapping(-1,2,f)
def test_network():
    def rows(s):return [dict(id=str(i),normalized=w) for i,w in enumerate(s.split())]
    assert not list(differences(rows('۲۵ درصد'),rows('بیست و پنج درصد')))
    for a,b,op in [('الف','الف ب','insert'),('الف ب','الف','delete'),('شین','شیم','replace')]:
        assert list(differences(rows(a),rows(b)))[0]['operation']==op
def test_real():
    before=load(O/'before.json');after=load(O/'after.json')
    assert len(before)==len(after)==49
    for k in keys:
        assert sha(O/'logits'/(k+'.npy'))==load(O/'benchmark.json')[k]['logits_sha256']
        assert sha(Path('phase2/audio')/(k+'-raw.wav'))==load(O/'benchmark.json')[k]['wav_sha256']
    for w,r in zip(before,after):
        assert w['raw']==r['raw'] and not r['approved']
        assert r['candidate'][1]>r['candidate'][0]>=0
        if w['raw']=='استفاده':assert w['samples']==[172800,173440] and r['candidate']==[171200,178640]
        if w['raw'] in ('شیم','۲۵','درصد','بشیم.'):assert r['boundary']=='UNKNOWN'
def test_alerts():
    assert len(load(O/'legacy_alerts.json'))==54
    for a in load(O/'legacy_alerts.json')+load(O/'network.json'):
        assert 0<=a['samples'][0]<a['samples'][1]<=len(pcm(Path('phase2/audio')/(a['source']+'-raw.wav')))
