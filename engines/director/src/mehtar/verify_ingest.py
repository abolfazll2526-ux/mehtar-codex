"""Offline verification of the independent Shin dataset and its proxies."""
from pathlib import Path
from fractions import Fraction as F
from .contracts import load,safe,digest
from .ingest import sha,require,unique,framehash
import subprocess,hashlib,wave

def tc25(base,i):
    h,m,s,f=map(int,base.split(':'))
    require(0<=h<24 and 0<=m<60 and 0<=s<60 and 0<=f<25,'RTMD timecode')
    n=(((h*60+m)*60+s)*25+f+i)%(24*3600*25)
    return f'{n//90000:02}:{n//1500%60:02}:{n//25%60:02}:{n%25:02}'

def verify(out,inputs=None):
    d=safe(out)
    state=load(safe(d/'state.json'))
    index=safe(d/'evidence_index.json')
    require(state['evidence_index_sha256']==sha(index) and state['phase']==1 and state['status']=='EXECUTED_PASS','index hash')
    rows=load(index)
    unique(rows,'evidence_id')
    unique(rows,'path')
    for r in rows:
        p=safe(d/r['path'])
        require(d in p.parents and p.stat().st_size==r['bytes'] and sha(p)==r['sha256'],'evidence bytes')
    require({p.relative_to(d).as_posix() for p in d.rglob('*') if p.is_file()}=={r['path'] for r in rows}|{'state.json','evidence_index.json'},'coverage')
    manifest=load(d/'manifest.json')
    sources=load(d/'source_index.json')
    unique(sources,'source_id')
    require(manifest['core']['sources']==sources and manifest['core_sha256']==digest(manifest['core']),'core')
    pins={r['name']:r for r in load(Path(__file__).with_name('shin.json')) if r['bytes']}
    require({r['name'] for r in sources}==set(pins),'dataset')
    result={}
    for s in sources:
        name=s['name']
        k=s['source_id']
        require(Path(name).stem==k and pins[name]['sha256']==s['sha256'] and pins[name]['id']==s['drive_id'],'pin')
        raw=d/'raw'/k
        meta=load(raw/'metadata.json')['streams']
        rt=next(x for x in meta if x.get('codec_tag_string')=='rtmd')
        base=rt['tags']['timecode']
        fr=load(raw/'frames.json')
        pf=load(raw/'proxy_frames.json')
        mp=load(d/'frame_maps'/(k+'.json'))
        vv=mp['frames']
        require(len(fr)==len(pf)==len(vv) and mp['source_hash']==s['sha256'],'count')
        require(F(meta[0]['avg_frame_rate'])==25,'camera TC rate')
        rtpts=[x['pts']*F(rt['time_base']) for x in load(raw/'packets.json') if x['stream_index']==rt['index']]
        require(len(rtpts)==len(fr),'rtmd count')
        codes=[]
        for i,(u,v,w) in enumerate(zip(fr,pf,vv)):
            t=u['pts']*F(mp['time_base'])
            require(t==rtpts[i]==F(i,25)==v['pts']*F(mp['proxy_time_base'])==F(w['start_s']),'time')
            require(w['frame_index']==w['proxy_index']==i and w['source_pts']==u['pts'] and w['proxy_pts']==v['pts'],'index')
            require(F(w['pcm_sample_exact'])==i*640 and F(w['end_s'])==F(i+1,25),'audio sample')
            codes.append(tc25(base,i))
        with wave.open(str(d/'audio_16k'/(k+'.wav'))) as w:
            require(w.getnframes()==len(fr)*640,'wav length')
            pcm=w.readframes(w.getnframes())
        if inputs is not None:
            orig=safe(safe(inputs)/name)
            require(sha(orig)==s['sha256'],'source')
            reread=subprocess.check_output(['ffmpeg','-v','error','-xerror','-i',orig,'-map','0:a:0','-ac','1','-ar','16000','-f','s16le','-'])
            require(pcm==reread,'audio reproducibility')
        heights=load(raw/'proxy_metadata.json')['streams'][0]
        size=heights['width']*heights['height']*3//2
        proxy=subprocess.check_output(['ffmpeg','-v','error','-xerror','-i',d/'proxies'/(k+'.mp4'),'-map','0:v:0','-fps_mode','passthrough','-f','rawvideo','-pix_fmt','yuv420p','-'])
        require(len(proxy)==size*len(fr),'decoded frames')
        hashes=[hashlib.sha256(proxy[i:i+size]).hexdigest() for i in range(0,len(proxy),size)]
        require(hashes==framehash(raw/'scaled.sha')==framehash(raw/'proxy.sha'),'decoded proxy')
        result[k]=dict(frames=len(fr),camera_tc_inferred_from_rtmd_start_and_pts=codes,pcm_recheck='EXECUTED_PASS' if inputs else 'NOT_ASSESSED',verified_proxy_frames=len(hashes))
    return result
