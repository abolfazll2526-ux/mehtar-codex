import json,sys,time,resource,wave,subprocess,os,dataclasses,math
from pathlib import Path
import numpy as np
from .contracts import atomic,load
from .ingest import sha,require
D=Path('phase2')
W=Path(os.getenv('WEIGHTS','../weights'))
keys=['C1565','C1568','C1570']
def channels(x):
    rms=lambda y:float(np.sqrt(np.mean(y*y)))
    levels=list(map(rms,x.T))
    m=x.mean(1)
    risk=rms(m)<.45*max(levels)
    return dict(rms=levels,correlation=float(np.corrcoef(x.T)[0,1]) if all(np.std(x,axis=0)) else None,peak=float(abs(x).max()),clip_samples=int((abs(x)>=32767/32768).sum()),phase_risk=risk,choice=int(np.argmax(levels)) if risk else 'mix')

def prepare():
    from .verify_ingest import verify
    root=Path(os.environ['SHIN_ROOT'])
    verify('workspace/phase1',root)
    report={}
    for k in keys:
        path=root/(k+'.MP4')
        data=subprocess.check_output(['ffmpeg','-v','error','-xerror','-i',path,'-map','0:a:0','-f','s16le','-'])
        x=np.frombuffer(data,'<i2').astype(float).reshape(-1,2)/32768
        a=report[k]=channels(x)
        a['source_sha256']=sha(path)
        raw=D/'audio'/f'{k}-raw.wav'
        filt='anull' if not a['phase_risk'] else 'pan=mono|c0=c'+str(a['choice'])
        def convert(src,filter,dst):
            subprocess.run(['ffmpeg','-y','-v','error','-i',src,'-af',filter,'-ar','16000','-ac','1','-c:a','pcm_s16le',dst],check=True)
        convert(path,filt,raw)
        y=pcm(raw)
        a['quiet_20ms_rms_p10']=float(np.percentile(np.sqrt(np.mean(y.reshape(-1,320)**2,axis=1)),10))
        gain=min(3,.85/max(abs(y).max(),1e-8))
        a['gain']=float(gain)
        clean=D/'audio'/f'{k}-clean.wav'
        convert(raw,f'highpass=f=65,volume={gain},alimiter=limit=0.95:level=false:latency=true',clean)
        require(len(y)==len(pcm(clean))==len(x)//3,'length')
        a['hashes']=[sha(raw),sha(clean)]
    atomic(D/'channels.json',report)

def pcm(p):
    with wave.open(str(p)) as f:return np.frombuffer(f.readframes(f.getnframes()),'<i2').astype(np.float32)/32768

def init(name):
    if name=='tiny':
        import tinyasr
        model=tinyasr.Model(W/'fa.tzf.gz',vad=W/'vad.gz',offline=True,threads=2)
        def run(p):
            r=model.transcribe(p,language='fa')
            return dict(text=r.text,words=[dataclasses.asdict(w) for w in r.words],pieces=dataclasses.asdict(r))
    elif name=='whisper':
        from faster_whisper import WhisperModel
        model=WhisperModel(str(W/'wh'),device='cpu',compute_type='int8',cpu_threads=5,local_files_only=True)
        def run(p):
            segs=list(model.transcribe(pcm(p),language='fa',beam_size=5,word_timestamps=True,condition_on_previous_text=False,vad_filter=False)[0])
            return dict(text=''.join(s.text for s in segs),words=[dict(text=w.word,start=w.start,end=w.end,uncalibrated=w.probability) for s in segs for w in s.words],segments=[dataclasses.asdict(s) for s in segs])
    elif name=='vosk':
        import vosk
        model=vosk.Model(str(W/'vosk-model-small-fa-0.42'))
        def run(p):
            rec=vosk.KaldiRecognizer(model,16000)
            rec.SetWords(True)
            with wave.open(str(p)) as f:rec.AcceptWaveform(f.readframes(f.getnframes()))
            r=json.loads(rec.FinalResult())
            return dict(text=r['text'],words=[dict(text=w['word'],start=w['start'],end=w['end'],uncalibrated=w['conf']) for w in r.get('result',[])],native=r)
    elif name=='silero':
        from faster_whisper.vad import get_speech_timestamps,VadOptions,get_vad_model
        get_vad_model()
        def run(p):
            return get_speech_timestamps(pcm(p),VadOptions(threshold=.5,min_speech_duration_ms=120,min_silence_duration_ms=180,speech_pad_ms=40))
    else:raise ValueError('unknown model')
    return run

def bench(name):
    t=time.perf_counter()
    run=init(name)
    cold=time.perf_counter()-t
    for p in sorted((D/'audio').glob('*.wav')):
        sec=len(pcm(p))/16000
        t=time.perf_counter()
        r=run(p)
        elapsed=time.perf_counter()-t
        atomic(D/'raw'/f'{p.stem}-{name}.json',dict(model=name,load_s=cold,seconds=elapsed,rtf=elapsed/sec,peak_process_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,result=r))
        print(p.stem,r if name=='silero' else r['text'],flush=True)
if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    else:bench(sys.argv[1])
