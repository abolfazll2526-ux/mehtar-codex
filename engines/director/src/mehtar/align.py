from .acoustic import *
from fractions import Fraction as F
from itertools import groupby
import re,difflib

def viterbi(lp,tokens):
    T=len(lp)
    z=np.zeros(2*len(tokens)+1,dtype=int)
    z[1::2]=tokens
    d=np.full(len(z),-np.inf)
    d[0]=0
    skip=(z!=0)&(z!=np.roll(z,2))
    skip[:2]=False
    trace=[]
    for row in lp:
        v=np.stack([d,np.r_[-np.inf,d[:-1]],np.where(skip,np.roll(d,2),-np.inf)])
        trace.append(v.argmax(0))
        d=v.max(0)+row[z]
    j=len(z)-2+int(d[-1]>d[-2])
    require(np.isfinite(d[j]),'impossible alignment')
    states=[]
    for r in trace[::-1]:
        states.append(j)
        j-=r[j]
    return np.array(states[::-1])

def mapping(a,b,fmap):
    require(0<=a<b,'interval')
    ticks=[F(s,16000)/F(fmap['time_base']) for s in (a,b)]
    frames=[f for f in fmap['frames'] if F(f['end_s'])>F(a,16000) and F(f['start_s'])<F(b,16000)]
    require(frames and F(b,16000)<=F(fmap['frames'][-1]['end_s']),'out of range')
    return dict(exact_pts=list(map(str,ticks)),frames=[frames[i]['frame_index'] for i in (0,-1)],frame_pts=[frames[i]['source_pts'] for i in (0,-1)])
def token(w):
    x=w['normalized'].replace('‌','')
    return 'بیست|و|پنج' if x=='۲۵' else x
def canonical(rows):
    out=[];i=0
    while i<len(rows):
        if [token(w) for w in rows[i:i+3]]==['بیست','و','پنج']:
            out.append(('بیست|و|پنج',rows[i:i+3]));i+=3
        else:out.append((token(rows[i]),rows[i:i+1]));i+=1
    return out
def differences(base,other):
    l,r=map(canonical,(base,other))
    sm=difflib.SequenceMatcher(None,[a for a,_ in l],[a for a,_ in r],autojunk=False)
    for op,a,b,c,d in sm.get_opcodes():
        if op=='equal':continue
        yield dict(operation=op,ending=b==len(l) or d==len(r),ids=[w['id'] for _,ws in l[a:b]+r[c:d] for w in ws],primary=[x for x,_ in l[a:b]],alternative=[x for x,_ in r[c:d]])
def run():
    vocab=load(O/'vocab.json')
    reverse={v:k for k,v in vocab.items()}
    words=load('phase2/words.json')
    lookup={w['id']:w for ws in words.values() for w in ws}
    before=[];aligned=[];network=[];greedy={}
    for k in keys:
        t=time.perf_counter()
        fm=load('workspace/phase1/frame_maps/'+k+'.json')
        rows=words[k+'-raw-tiny']
        before.extend(rows)
        for tag,other in words.items():
            if tag.startswith(k) and tag!=k+'-raw-tiny':
                network.extend(dict(source=k,against=tag,**v) for v in differences(rows,other))
        scores=np.load(O/'logits'/(k+'.npy')).astype(float)
        scores-=np.logaddexp.reduce(scores,axis=1)[:,None]
        greedy[k]=''.join(reverse[i] for i,g in groupby(scores.argmax(1)) if i).replace('|',' ')
        chars=''; ranges=[]
        for w in rows:
            if chars:chars+='|'
            a=len(chars);chars+=token(w);ranges.append(range(a,len(chars)))
        tokens=[vocab[c] for c in chars]
        path=viterbi(scores,tokens)
        for i,(w,rg) in enumerate(zip(rows,ranges)):
            spans=[]
            for j in rg:
                if chars[j]=='|':continue
                q=np.flatnonzero(path==2*j+1)
                spans.append(dict(char=chars[j],first=int(q[0]),last=int(q[-1]),peak=float(np.exp(scores[q,tokens[j]].max()))))
            a=320*spans[0]['first'];b=320*spans[-1]['last']+400
            flags=[]
            if b-a<1280 or sum(z['peak']>=.1 for z in spans)<len(spans)*.5:flags.append('weak')
            if min(spans[0]['peak'],spans[-1]['peak'])<.05:flags.append('edge')
            if max(abs(x-y) for x,y in zip([a,b],w['samples']))>6400:flags.append('shift')
            if w['normalized'] in ('شیم','۲۵','درصد') or (k=='C1570' and i==len(rows)-1):flags.append('critical_text')
            aligned.append(dict(source=k,id=w['id'],raw=w['raw'],before=w['samples'],candidate=[a,b],boundary='UNKNOWN' if flags else 'CTC_CANDIDATE',approved=False,flags=flags,chars=spans,**mapping(a,b,fm)))
        print(k,greedy[k],time.perf_counter()-t,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    old=load('phase2/conflict_register.json')
    for j,c in enumerate(old+network):
        rr=[lookup[x] for x in c['ids']]
        c.update(alert_id=j+1,samples=[min(w['samples'][0] for w in rr),max(w['samples'][1] for w in rr)],texts=[w['raw'] for w in rr],approved=False)
    for n,x in dict(before=before,after=aligned,legacy_alerts=old,network=network,greedy=greedy).items():atomic(O/(n+'.json'),x)
if __name__=='__main__':run()
