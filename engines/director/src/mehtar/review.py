import csv,re,unicodedata,difflib,statistics,collections
from .speech import *
NA='NOT_ASSESSED'
models=['tiny','whisper','vosk']
def norm(s):
    s=unicodedata.normalize('NFKC',s).translate(str.maketrans('يىك٠١٢٣٤٥٦٧٨٩0123456789','ییک۰۱۲۳۴۵۶۷۸۹۰۱۲۳۴۵۶۷۸۹'))
    return re.sub(r'^(ن?می) +',r'\1‌',re.sub('[ً-ْـ]','',s).strip(' .،؟!\n'))
def bounds(a,b,n):
    require(0<=a<b<=n,'invalid sample interval')
    return dict(samples=[a,b],frames_inclusive=[a//640,(b-1)//640],frame_pts=[a//640*1000,((b-1)//640)*1000],exact_pts=[str(F(i*25,16)) for i in (a,b)])
from fractions import Fraction as F
def partition(rows):
    groups={}
    for r in rows:
        require(r['approved'] is True and r['split'] in ('train','validation','test'),'approval')
        for field in ('speaker','project','audio_sha256'):
            v=r[field]
            require(v and v!='UNKNOWN' and groups.setdefault((field,v),r['split'])==r['split'],'leak')
    return groups
def stamp(n):
    ms=round(n/16)
    return f'{ms//3600000:02}:{ms//60000%60:02}:{ms//1000%60:02},{ms%1000:03}'
def spans(v,n):
    cursor=0
    out=[]
    for s in v:
        a,b=s['start'],s['end']
        require(cursor<=a<b<=n,'VAD')
        if cursor<a:out.append(dict(type='non_speech_candidate',**bounds(cursor,a,n)))
        out.append(dict(type='speech_candidate',**bounds(a,b,n)))
        cursor=b
    if cursor<n:out.append(dict(type='non_speech_candidate',**bounds(cursor,n,n)))
    return out
def review():
    lex=load('config/lexicon.json')
    important=set(' '.join(x for k,v in lex.items() if k!='suggest' for x in v).split())
    benchmark=dict(WER=NA,CER=NA,P95=NA,boundary_error=NA,clean_vs_raw_accuracy=NA,hybrid_accuracy=NA,runs={},comparison={})
    allwords={}; vad={};conf=[];segments={};csvrows=[]
    for k in keys:
        audio=D/'audio'/(k+'-raw.wav')
        n=len(pcm(audio))
        with wave.open(str(audio)) as f:data=f.readframes(n)
        start=time.perf_counter()
        for variant in ['raw','clean']:
            rid=k+'-'+variant
            for name in models+['silero']:
                tag=rid+'-'+name
                x=load(D/'raw'/(tag+'.json'))
                r=x.pop('result')
                benchmark['runs'][tag]=x
                if name=='silero':
                    vad[rid]=spans(r,n)
                    continue
                out=allwords[tag]=[]
                for i,w in enumerate(r['words']):
                    a,b=[round(w[z]*16000) for z in ('start','end')]
                    text=norm(w['text'])
                    row=dict(id=f'{tag}:{i}',raw=w['text'],normalized=text,suggestion=lex['suggest'].get(text),speaker='UNKNOWN',status='UNREVIEWED')
                    if 0<=a<b<=n: row.update(bounds(a,b,n))
                    else: row['timing']='INVALID'
                    out.append(row)
        base=allwords[k+'-raw-tiny']
        def seq(rows):return [w['normalized'].replace('‌','') for w in rows]
        for w in base:w['support']=['tiny']
        for tag,other in allwords.items():
            if not tag.startswith(k) or tag==k+'-raw-tiny':continue
            sm=difflib.SequenceMatcher(None,seq(base),seq(other),autojunk=False)
            benchmark['comparison'][tag]=dict(reference='raw-tiny candidate',sequence_similarity=sm.ratio())
            for op,i,j,x,y in sm.get_opcodes():
                if op=='equal':
                    if '-raw-' in tag:
                        for u,v in zip(base[i:j],other[x:y]):
                            if 'samples' in u and 'samples' in v and max(abs(a-b) for a,b in zip(u['samples'],v['samples']))<=6400:
                                u['support'].append(tag.split('-')[-1])
                            else:conf.append(dict(source=k,type='boundary_review',ids=[u['id'],v['id']]))
                    continue
                items=base[i:j]+other[x:y]
                critical=any(w['normalized'] in important or w['suggestion'] or re.search(r'\d',w['normalized']) for w in items)
                conf.append(dict(source=k,type=op,against=tag,priority='HIGH' if critical else 'REVIEW',ids=[w['id'] for w in items],primary=seq(base[i:j]),alternative=seq(other[x:y])))
        cues=[];segments[k]=[]
        for i,w in enumerate(base):
            a,b=w['samples']
            support=sum(max(0,min(b,s['samples'][1])-max(a,s['samples'][0])) for s in vad[k+'-raw'] if s['type']=='speech_candidate')
            w.update(vad_fraction=support/(b-a),decision='AGREEMENT_REVIEW' if len(w['support'])>=2 and support else 'UNCERTAIN_REVIEW')
            if not support or w['suggestion']:conf.append(dict(source=k,type='lexicon_or_VAD',ids=[w['id']],priority='HIGH'))
            rel=f'evidence/{k}-{i:03}.wav'
            lo,hi=max(0,a-4000),min(n,b+4000)
            with wave.open(str(D/rel),'wb') as f:
                f.setparams((1,2,16000,0,'NONE','NONE'));f.writeframes(data[lo*2:hi*2])
            w.update(evidence=rel,clip_samples=[lo,hi],clip_hash=sha(D/rel))
            csvrows.append([k,w['id'],w['raw'],w['normalized'],w['suggestion'],a,b,rel,w['decision']]+['']*9)
            cues.append(f"{i+1}\n{stamp(a)} --> {stamp(b)}\n{w['raw']}\n")
        (D/(k+'.srt')).write_text('\n'.join(cues))
        for s in vad[k+'-raw']:
            a,b=s['samples']
            segments[k].append(dict(**s,speaker='UNKNOWN',overlap=NA,restart=NA,stumble=NA,unintelligible=NA,word_ids=[w['id'] for w in base if w['samples'][0]<b and w['samples'][1]>a]))
        elapsed=time.perf_counter()-start
        benchmark['runs'][k+'-hybrid-postprocess']=dict(seconds=elapsed,rtf=elapsed*16000/n,peak_process_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,words=len(base),multi_support=sum(len(w['support'])>1 for w in base))
    for key,obj in dict(benchmark=benchmark,words=allwords,vad=vad,segments=segments,conflict_register=conf).items():atomic(D/(key+'.json'),obj)
    with (D/'review.csv').open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.writer(f);wr.writerow('source,id,raw,normalized,suggestion,start_sample,end_sample,clip,status,human_text,human_start,human_end,speaker,overlap,stumble,restart,unintelligible,approval'.split(','));wr.writerows(csvrows)
if __name__=='__main__':review()
