"""Phase 1 only. All time calculations use exact rational seconds."""
import hashlib,json,subprocess,sys,time,resource,wave,shutil,tempfile,os
from fractions import Fraction as F
from pathlib import Path
from .contracts import atomic,load,safe,digest
from . import __version__

def require(ok,why):
    if not ok: raise ValueError(why)

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def unique(rows,key):
    require(len({r[key] for r in rows})==len(rows),'duplicate '+key)

def invoke(cmd,log):
    with log.open('a') as f:
        print(json.dumps(list(map(str,cmd))),file=f,flush=True)
        r=subprocess.run(cmd,capture_output=True,timeout=600)
        print('exit',r.returncode,r.stderr.decode(errors='replace'),file=f)
    require(not r.returncode and not r.stderr,'decode/probe failed')
    return r.stdout

def probe(p,log,opts):
    return json.loads(invoke(['ffprobe','-v','error','-protocol_whitelist','file',*opts,'-of','json',p],log))

def streams(p,log):
    meta=probe(p,log,['-show_streams','-show_format'])
    vv=[s for s in meta['streams'] if s['codec_type']=='video']
    aa=[s for s in meta['streams'] if s['codec_type']=='audio']
    require(len(vv)==1 and len(aa)<=1,'ambiguous streams')
    v=vv[0]
    for k in ('width','height','avg_frame_rate','r_frame_rate','time_base','duration_ts'):
        require(F(v[k])>0,'invalid '+k)
    require(v.get('codec_name') and F(meta['format']['duration'])>0,'metadata')
    if aa:
        for k in ('sample_rate','channels','time_base','duration_ts'):
            require(F(aa[0][k])>0,'audio metadata')
    return meta,v,aa[0] if aa else None

def packets(p,log):
    rows=probe(p,log,['-show_packets','-show_entries','packet=stream_index,pts,dts,duration,pos,size,flags'])['packets']
    require(all('C' not in x['flags'] for x in rows),'corrupt packet')
    return rows

def frames(p,log):
    return probe(p,log,['-select_streams','v:0','-show_frames','-show_entries','frame=pts,pkt_dts,pkt_pos,duration,key_frame,pict_type'])['frames']

def timeline(rows,tb):
    pts=[r['pts'] for r in rows]
    require(pts and tb>0 and all(type(x)==int for x in pts),'invalid PTS')
    gaps=[b-a for a,b in zip(pts,pts[1:])]
    require(all(x>0 for x in gaps),'nonmonotonic PTS')
    return [x*tb for x in pts],('VFR' if len(set(gaps))>1 else 'CFR' if len(gaps)>1 else 'NOT_ASSESSED')

def compare(src,dst):
    require(len(src)==len(dst)>0,'frame count')
    delta=[(b-dst[0])-(a-src[0]) for a,b in zip(src,dst)]
    return dict(max_error_s=str(max(map(abs,delta))),end_drift_s=str(delta[-1]),
                sum_abs_error_s=str(sum(map(abs,delta))))

def avcheck(start,end,a0,a1,limit):
    return dict(start_offset_s=str(a0-start),end_offset_s=str(a1-end),
                drift_s=str((a1-a0)-(end-start)),threshold_s=str(limit),
                mismatch=max(abs(a0-start),abs(a1-end),abs((a1-a0)-(end-start)))>limit)

def framehash(path):
    return [s.split(',')[-1].strip() for s in path.read_text().splitlines() if s and not s.startswith('#')]

def process(p,out,key,expected):
    start=time.perf_counter()
    require(p.is_file() and p.stat().st_size>0,'missing or empty')
    h=sha(p)
    require(h==expected,'hash mismatch')
    log=out/'logs'/(key+'.log')
    raw=out/'raw'/key
    raw.mkdir()
    meta,v,a=streams(p,log)
    atomic(raw/'metadata.json',meta)
    pack=packets(p,log)
    atomic(raw/'packets.json',pack)
    vf=frames(p,log)
    atomic(raw/'frames.json',vf)
    tb=F(v['time_base'])
    ts,mode=timeline(vf,tb)
    require(len(ts)==int(v.get('nb_frames',len(ts))),'truncated video')
    vp=[r for r in pack if r['stream_index']==v['index']]
    bypos={r['pos']:r for r in vp}
    require(len(bypos)==len(vp) and all(type(r.get('dts'))==int for r in vp),'bad DTS')
    require(all(l['dts']<r['dts'] for l,r in zip(vp,vp[1:])),'DTS order')
    end=ts[-1]+vf[-1]['duration']*tb
    require(end>ts[-1] and abs(end-ts[0]-v['duration_ts']*tb)<=tb,'duration mismatch')
    ff=['ffmpeg','-nostdin','-v','error','-xerror','-err_detect','explode','-threads','4','-protocol_whitelist','file','-i',p]
    # Validate every decoded frame and audio sample before admission.
    invoke(ff+['-map','0:v:0','-map','0:a:0?','-f','null','-'],log)
    proxy=out/'proxies'/(key+'.mp4')
    wav=out/'audio_16k'/(key+'.wav')
    filt="scale='if(gt(iw,ih),480,-2)':'if(gt(iw,ih),-2,480)':flags=area,format=yuv420p,setpts=PTS-STARTPTS"
    fh=['-fps_mode','passthrough','-f','framehash','-hash','sha256']
    invoke(ff+['-map','0:v:0','-vf',filt,'-fps_mode','passthrough','-bsf:v','setts=duration='+str(vf[-1]['duration']),'-enc_time_base',str(tb),
               '-video_track_timescale',str(tb.denominator),'-c:v','libx264','-qp','0','-threads','3','-preset','ultrafast','-map_metadata','-1',proxy,
               '-map','0:v:0','-vf',filt,*fh,raw/'scaled.sha',
               '-map','0:v:0',*fh,raw/'original.sha']+
               (['-map','0:a:0','-ac','1','-ar','16000','-c:a','pcm_s16le',wav] if a else []),log)
    pm,pv,_=streams(proxy,log)
    pf=frames(proxy,log)
    atomic(raw/'proxy_metadata.json',pm)
    atomic(raw/'proxy_frames.json',pf)
    ptb=F(pv['time_base'])
    pts,_=timeline(pf,ptb)
    stats=compare(ts,pts)
    require(pts[0]==0 and stats['max_error_s']=='0','timebase drift')
    require(pts[-1]+pf[-1]['duration']*ptb==end-ts[0],'proxy tail mismatch')
    invoke(['ffmpeg','-v','error','-xerror','-i',proxy,'-map','0:v:0',*fh,raw/'proxy.sha'],log)
    original=framehash(raw/'original.sha')
    scaled=framehash(raw/'scaled.sha')
    require(len(original)==len(scaled)==len(ts) and scaled==framehash(raw/'proxy.sha'),'pixel mismatch')
    sync={'status':'NO_AUDIO'}
    a0=None
    if a:
        ar=[r for r in pack if r['stream_index']==a['index']]
        atb=F(a['time_base'])
        a0=a['start_pts']*atb
        a1=a0+a['duration_ts']*atb
        with wave.open(str(wav)) as w:
            require((w.getframerate(),w.getnchannels(),w.getsampwidth())==(16000,1,2),'PCM format')
            count=w.getnframes()
        sync=avcheck(ts[0],end,a0,a1,1/F(v['avg_frame_rate']))
        gaps=[i for i,(l,r) in enumerate(zip(ar,ar[1:])) if l['pts']+l['duration']!=r['pts']]
        sync.update(samples=count,start_s=str(a0),duration_error_s=str(F(count,16000)-(a1-a0)),packet_discontinuities=gaps)
        require(not gaps and abs(F(count,16000)-(a1-a0))<=F(1,16000),'audio duration or continuity')
    seen={}
    mapping=[]
    for i,(r,t) in enumerate(zip(vf,ts)):
        packet=bypos[r['pkt_pos']]
        require(packet['pts']==r['pts'],'packet mismatch')
        j=seen.setdefault(original[i],i)
        mapping.append(dict(frame_index=i,frame_id=f'{key}:{i}',source_pts=r['pts'],source_dts=packet['dts'],
            start_s=str(t),end_s=str(ts[i+1] if i+1<len(ts) else end),proxy_pts=pf[i]['pts'],proxy_index=i,
            pcm_sample_exact=str((t-a0)*16000) if a0 is not None else None,duplicate_of=j if j!=i else None))
    atomic(out/'frame_maps'/(key+'.json'),dict(source_id=key,source_hash=h,time_base=str(tb),
        proxy_time_base=str(ptb),interval='[start,end)',frames=mapping))
    require(sha(p)==h,'modified source')
    return dict(source_id=key,sha256=h,sha256_after=sha(p),bytes=p.stat().st_size,frames=len(ts),duration_s=str(end-ts[0]),
        fps=v['avg_frame_rate'],time_base=str(tb),cadence=mode,duplicates=len(ts)-len(seen),corrupt_detected=0,
        mapping=stats,pixel_matches=len(ts),audio=sync,wall_s=time.perf_counter()-start,
        worker_peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        max_child_peak_KiB=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)

def ingest(root,out):
    root,out=safe(root),safe(out)
    require(root.is_dir() and not out.exists() and root not in out.parents and out not in root.parents,'need separate fresh output')
    entries=[r for r in load(Path(__file__).with_name('shin.json')) if r['disposition']=='CANDIDATE']
    unique(entries,'name')
    unique(entries,'id')
    unique(entries,'sha256')
    require({r['name'] for r in entries}=={'C1565.MP4','C1568.MP4','C1570.MP4'},'dataset')
    for r in entries:
        p=safe(root/r['name'])
        require(p.is_file() and p.stat().st_size==r['bytes']>0 and sha(p)==r['sha256'],'candidate invalid')
    out.parent.mkdir(parents=True,exist_ok=True)
    d=Path(tempfile.mkdtemp(dir=out.parent,prefix='.ingest-'))
    try:
        for name in ['logs','raw','frame_maps','proxies','audio_16k']:(d/name).mkdir()
        results=[]
        for r in entries:
            key=Path(r['name']).stem
            print('checking',key,file=sys.stderr,flush=True)
            sub=subprocess.check_output([sys.executable,'-m','mehtar.ingest',root/r['name'],d,key,r['sha256']])
            results.append(json.loads(sub))
        unique(results,'source_id')
        atomic(d/'benchmarks.json',results)
        sources=[dict(source_id=Path(r['name']).stem,drive_id=r['id'],sha256=r['sha256'],bytes=r['bytes'],name=r['name'],mime='video/mp4',status='EXECUTED_PASS') for r in entries]
        atomic(d/'source_index.json',sources)
        core=dict(dataset='SHIN_INDEPENDENT',kind='REAL_USER_MEDIA',version=__version__,sources=sources)
        atomic(d/'manifest.json',dict(core=core,core_sha256=digest(core)))
        evidence=[]
        for p in sorted(d.rglob('*')):
            if not p.is_file():continue
            rel=str(p.relative_to(d))
            key=next((s['source_id'] for s in sources if s['source_id'] in rel),None)
            evidence.append(dict(evidence_id='e-'+digest(rel),source_id=key,path=rel,sha256=sha(p),bytes=p.stat().st_size))
        unique(evidence,'evidence_id')
        atomic(d/'evidence_index.json',evidence)
        for r in entries:require(sha(safe(root/r['name']))==r['sha256'],'changed')
        s=dict(version=__version__,phase=1,status='EXECUTED_PASS',dataset='SHIN_INDEPENDENT',evidence_index_sha256=sha(d/'evidence_index.json'),
            historical={k:'BLOCKED' for k in ['C1517','C1531','C1532','C1534']},applied=False,render_executed=False,
            phase2='NOT_ASSESSED',art='NOT_ASSESSED',owner_approved=False,employer_reference_is_criterion=False)
        atomic(d/'state.json',s)
        d.rename(out)
        return s
    except BaseException:
        shutil.rmtree(d,ignore_errors=True)
        raise

if __name__=='__main__':
    p,d,key,h=sys.argv[1:]
    require(key in ('C1565','C1568','C1570'),'key')
    print(json.dumps(process(safe(p),safe(d),key,h)))
