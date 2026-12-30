import cv2 as cv,numpy as np, json, math, pathlib, subprocess as sp, hashlib
from scipy.spatial import Delaunay
from scipy.ndimage import gaussian_filter
cv.setNumThreads(2)
P=pathlib.Path
START,COUNT,REF=410,75,447
ROI=(850,1910,520,290)
HOLDS=np.array([[1029.,1967.],[1273.,1988.],[1118.,2078.]],np.float32)
cap=cv.VideoCapture('C1610.MP4')
cap.set(cv.CAP_PROP_POS_FRAMES,START)
W,H=map(int,[cap.get(cv.CAP_PROP_FRAME_WIDTH),cap.get(cv.CAP_PROP_FRAME_HEIGHT)])
fps=cap.get(cv.CAP_PROP_FPS);assert (W,H,fps)==(2160,3840,25)
frames=np.memmap('gray-native.dat',dtype=np.uint8,mode='w+',shape=(COUNT,H,W))
for i in range(COUNT):
 ok,b=cap.read();assert ok
 frames[i]=cv.cvtColor(b,cv.COLOR_BGR2GRAY)
frames.flush();cap.release()
r=REF-START;a=frames[r]
mask=np.zeros_like(a);x,y,w,h=ROI;mask[y:y+h,x:x+w]=255
for hld in HOLDS:cv.circle(mask,tuple(hld.astype(int)),42,0,-1)
seed=cv.goodFeaturesToTrack(a,maxCorners=160,qualityLevel=.008,minDistance=18,mask=mask,blockSize=5).reshape(-1,2)
n=len(seed);assert n>=25
PTS=np.full((COUNT,n,2),np.nan,dtype=np.float32);PTS[r]=seed
FB=np.full((COUNT,n),np.nan,dtype=np.float32)
STATUS=np.full((COUNT,n),'not_attempted',dtype='<U24');STATUS[r]='reference'
MOTION={};REFERR=np.full((COUNT,n),np.nan)
# crop in native coordinates; no resampling. Padding allows adjacent-frame displacement.
def step(a,b,p):
 xmin,ymin=np.floor(p.min(0)-180).astype(int);xmax,ymax=np.ceil(p.max(0)+180).astype(int)
 xmin,ymin=max(0,xmin),max(0,ymin);xmax,ymax=min(W,xmax),min(H,ymax)
 off=np.array([xmin,ymin],dtype=np.float32)
 A=np.ascontiguousarray(a[ymin:ymax,xmin:xmax]);B=np.ascontiguousarray(b[ymin:ymax,xmin:xmax]);pp=(p-off).reshape(-1,1,2)
 args=dict(winSize=(35,35),maxLevel=3,criteria=(cv.TERM_CRITERIA_EPS|cv.TERM_CRITERIA_COUNT,40,.005),minEigThreshold=1e-4)
 q,s,err=cv.calcOpticalFlowPyrLK(A,B,pp,None,**args)
 rev,t,_=cv.calcOpticalFlowPyrLK(B,A,q,None,**args)
 fb=np.linalg.norm(pp-rev,axis=2).ravel();ok=(s.ravel()==1)&(t.ravel()==1)&np.isfinite(fb)&(fb<=1.5)
 qp=q.reshape(-1,2)+off
 # reject gross deviations from dominant displacement, retain local deformations.
 # threshold based on robust neighbor residual and absolute floor (native px).
 d=qp-p; med=np.median(d[ok],axis=0) if ok.sum() else np.zeros(2);res=np.linalg.norm(d-med,axis=1)
 threshold=max(18.,float(np.median(res[ok])+6*1.4826*np.median(np.abs(res[ok]-np.median(res[ok]))))) if ok.sum() else 18.
 bad=(res>threshold)&ok;ok&=~bad
 why=np.where((s.ravel()!=1)|(t.ravel()!=1),'lk_status_failed',np.where(fb>1.5,'fb_rejected',np.where(bad,'motion_outlier','valid')))
 return qp,fb,ok,why
for direction in (-1,1):
 for f in range(r+direction,(-1 if direction<0 else COUNT),direction):
  pr=f-direction;ids=np.flatnonzero(np.isfinite(PTS[pr,:,0]))
  if len(ids)<6:STATUS[f]='no_active_points';continue
  q,fb,ok,why=step(frames[pr],frames[f],PTS[pr,ids])
  FB[f,ids]=fb;STATUS[f,ids]=why;PTS[f,ids[ok]]=q[ok]
  if f%10==0:print('track frame',START+f,'valid',int(ok.sum()),flush=True)
# cumulative reference-to-current fits, preserve nonplanarity as residual.
rows=[];holdout_rows=[];globalfits={}
for f in range(COUNT):
 ids=np.flatnonzero(np.isfinite(PTS[f,:,0]));p=seed[ids];q=PTS[f,ids]
 A=None;res=np.array([]);inliers=0
 if len(ids)>=6:
  A,m=cv.estimateAffinePartial2D(p,q,method=cv.RANSAC,ransacReprojThreshold=3,maxIters=3000,confidence=.999)
  if A is not None:
   res=np.linalg.norm(p@A[:,:2].T+A[:,2]-q,axis=1);inliers=int(m.sum())
   globalfits[f]=A
 # local leave-one-out fit using neighboring tracking points excluding target.
 loo=[]
 if len(ids)>=9:
  for j in range(len(ids)):
   dst=np.linalg.norm(p-p[j],axis=1);nn=np.argsort(dst)[1:9];xx=np.c_[p[nn]-p[j],np.ones(len(nn))];ww=1/np.maximum(dst[nn],12)
   z=np.linalg.lstsq(xx*ww[:,None],q[nn]*ww[:,None],rcond=None)[0]
   loo.append(float(np.linalg.norm(z[-1]-q[j])))
 def stat(x):
  xx=np.asarray(x,float);xx=xx[np.isfinite(xx)]
  if not len(xx):return None
  return dict(count=int(len(xx)),mean=float(xx.mean()),median=float(np.median(xx)),p95=float(np.percentile(xx,95)),max=float(xx.max()))
 rows.append(dict(frame=START+f,time_s=(START+f)/fps,valid_count=len(ids),reference_count=n,coverage=float(len(ids)/n),step_fb_all=stat(FB[f]),step_fb_valid=stat(FB[f,ids]),global_fit_residual=stat(res),global_affine_consensus=inliers,global_affine=None if A is None else A.tolist(),local_leave_one_out=stat(loo),points=[dict(id=i,reference=seed[i].tolist(),position=None if not np.isfinite(PTS[f,i,0]) else PTS[f,i].tolist(),valid=bool(np.isfinite(PTS[f,i,0])),fb_error=None if not np.isfinite(FB[f,i]) else float(FB[f,i]),status=str(STATUS[f,i])) for i in range(n)]))
# Independent held-out template correlation: three visible reference motif samples excluded from point seeds.
# Adjacent-frame template matching with coarse global prediction as search only; measure agreement with local mesh prediction.
HP=np.full((COUNT,len(HOLDS),2),np.nan);HP[r]=HOLDS;HC=np.full((COUNT,len(HOLDS)),np.nan);HFB=np.full_like(HC,np.nan)
def patch(img,pt,size=41):return cv.getRectSubPix(img,(size,size),tuple(map(float,pt)))
def ncc_loc(img,templ,center,radius=60):
 cx,cy=map(float,center);R=radius+templ.shape[0]//2+2
 x0=max(0,int(cx-R));y0=max(0,int(cy-R));x1=min(W,int(cx+R+1));y1=min(H,int(cy+R+1));sub=img[y0:y1,x0:x1]
 if min(sub.shape)<templ.shape[0]:return None,0
 z=cv.matchTemplate(sub,templ,cv.TM_CCOEFF_NORMED);_,score,_,loc=cv.minMaxLoc(z)
 px,py=loc
 # quadratic neighborhood for subpixel localization
 def off(a,b,c):
  d=a-2*b+c;return float(.5*(a-c)/d) if abs(d)>1e-7 else 0.
 ox=off(z[py,px-1],z[py,px],z[py,px+1]) if 0<px<z.shape[1]-1 else 0.;oy=off(z[py-1,px],z[py,px],z[py+1,px]) if 0<py<z.shape[0]-1 else 0.
 return np.array([x0+px+templ.shape[1]//2+np.clip(ox,-.6,.6),y0+py+templ.shape[0]//2+np.clip(oy,-.6,.6)]),float(score)
for direction in (-1,1):
 for f in range(r+direction,(-1 if direction<0 else COUNT),direction):
  pr=f-direction
  for j,o in enumerate(HOLDS):
   h=HP[pr,j]
   if not np.isfinite(h[0]):continue
   if f in globalfits and pr in globalfits:
    A,B=globalfits[pr],globalfits[f];g=B[:,:2]@np.linalg.solve(A[:,:2],h-A[:,2])+B[:,2]
   else:g=h
   z,s=ncc_loc(frames[f],patch(frames[pr],h),g)
   if z is None:continue
   rev,t=ncc_loc(frames[pr],patch(frames[f],z),h,30)
   error=np.linalg.norm(rev-h) if rev is not None else 999
   HC[f,j]=s;HFB[f,j]=error
   if s>=.72 and t>=.72 and error<=2.5:HP[f,j]=z
# Piecewise local mesh predictions at independent holdout positions, no extrapolation if outside hull.
for f in range(COUNT):
 ids=np.flatnonzero(np.isfinite(PTS[f,:,0]));p=seed[ids];q=PTS[f,ids];pred=np.full((len(HOLDS),2),np.nan)
 if len(ids)>=6:
  try:
   tri=Delaunay(p);sm=tri.find_simplex(HOLDS)
   for j,o in enumerate(HOLDS):
    if sm[j]>=0:
     a=tri.transform[sm[j],:2]@(o-tri.transform[sm[j],2]);b=np.r_[a,1-a.sum()];pred[j]=b@q[tri.simplices[sm[j]]]
  except Exception:pass
 holds=[]
 for j in range(len(HOLDS)):
  pt=HP[f,j];pd=pred[j]
  e=float(np.linalg.norm(pt-pd)) if np.isfinite(pt).all() and np.isfinite(pd).all() else None
  holds.append(dict(id=j,reference=HOLDS[j].tolist(),ncc_observation=None if not np.isfinite(pt).all() else pt.tolist(),mesh_prediction=None if not np.isfinite(pd).all() else pd.tolist(),agreement_px=e,agreement_output1080_px=None if e is None else e/2,ncc=None if not np.isfinite(HC[f,j]) else float(HC[f,j]),ncc_roundtrip_error_px=None if not np.isfinite(HFB[f,j]) else float(HFB[f,j])))
 rows[f]['held_out_templates']=holds
 rows[f]['qc_pass_diagnostic']=bool(rows[f]['coverage']>=.65 and rows[f]['step_fb_valid'] is not None and rows[f]['step_fb_valid']['p95']<=1.5) if f!=r else True
# native debug includes every 75 decoded source frame with individual tracks and triangular mesh.
cap=cv.VideoCapture('C1610.MP4');cap.set(cv.CAP_PROP_POS_FRAMES,START)
out=sp.Popen(['ffmpeg','-hide_banner','-loglevel','warning','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r','25','-i','-','-c:v','libx264','-preset','fast','-crf','20','-pix_fmt','yuv420p','-threads','2','-movflags','+faststart','Tracking-Debug.mp4'],stdin=sp.PIPE)
thumb=pathlib.Path('all-frame-qc');thumb.mkdir(exist_ok=True)
for f,row in enumerate(rows):
 ok,b=cap.read();assert ok
 ids=np.flatnonzero(np.isfinite(PTS[f,:,0]));q=PTS[f,ids]
 if len(ids)>=6:
  try:
   tri=Delaunay(seed[ids]);edges=set(tuple(sorted((a,b))) for s in tri.simplices for a,b in ((s[0],s[1]),(s[1],s[2]),(s[2],s[0])))
   for i,j in edges:cv.line(b,tuple(np.round(q[i]).astype(int)),tuple(np.round(q[j]).astype(int)),(242,190,55),2,cv.LINE_AA)
  except Exception:pass
 for pt in q:cv.circle(b,tuple(np.round(pt).astype(int)),6,(34,255,95),-1,cv.LINE_AA)
 for h in row['held_out_templates']:
  if h['ncc_observation']:cv.drawMarker(b,tuple(np.round(h['ncc_observation']).astype(int)),(255,0,255),cv.MARKER_CROSS,24,3)
  if h['mesh_prediction']:cv.drawMarker(b,tuple(np.round(h['mesh_prediction']).astype(int)),(0,150,255),cv.MARKER_TILTED_CROSS,24,3)
  if h['ncc_observation'] and h['mesh_prediction']:cv.line(b,tuple(np.round(h['ncc_observation']).astype(int)),tuple(np.round(h['mesh_prediction']).astype(int)),(0,0,255),3)
 metric=row['step_fb_valid'];fb='REF' if metric is None else f"{metric['median']:.3f}px"
 cv.rectangle(b,(40,35),(2120,210),(0,0,0),-1);cv.putText(b,f"SOURCE {row['frame']} | {row['time_s']:.2f}s | valid {row['valid_count']}/{n} | FB median {fb}",(65,110),cv.FONT_HERSHEY_SIMPLEX,1.7,(255,255,255),3,cv.LINE_AA)
 cv.putText(b,'GREEN: LK point | CYAN: local mesh | MAGENTA: independent NCC | ORANGE: mesh estimate',(65,175),cv.FONT_HERSHEY_SIMPLEX,1.08,(255,255,255),2,cv.LINE_AA)
 out.stdin.write(b.tobytes())
 # all-frame proof crop around fabric with native frame numbers and full vertical frame as small reference.
 cv.imwrite(str(thumb/f'{row["frame"]:04d}.jpg'),cv.resize(b,(324,576)))
out.stdin.close();assert out.wait()==0
outjson=dict(source=dict(name='C1610.MP4',width=W,height=H,fps=fps,rotation_metadata=90,source_start_frame=START,source_end_exclusive=START+COUNT,source_sha256=hashlib.file_digest(open('C1610.MP4','rb'),'sha256').hexdigest()),reference_frame=REF,reference_roi=ROI,tracking_method='native-pixel bidirectional LK from middle, 35x35, 3 pyramid levels; FB threshold 1.5 native px, robust gross motion filter; no fabricated replacement points; Delaunay local mesh',units='oriented native source pixels; scale conversion to uncropped 1080x1920 is divide by 2',independent_holdouts='3 excluded motif points, independently propagated by NCC matching, agreement is diagnostic, not ground truth',frames=rows)
P('Tracking.json').write_text(json.dumps(outjson,ensure_ascii=False,indent=2))
# Summary data, all frame analysis; empty/unstable frames kept.
all_valid=FB[np.isfinite(FB)&np.isfinite(PTS[:,:,0])]
agree=[h['agreement_px'] for row in rows if row['frame']!=REF for h in row['held_out_templates'] if h['agreement_px'] is not None]
print('DONE seed',n,'min coverage',min(x['coverage'] for x in rows),'FB valid',stat(all_valid),'heldout',stat(agree),flush=True)
summary=dict(frames=len(rows),fps=fps,source_dimensions=[W,H],reference_frame=REF,seed_count=n,valid_frame_min=min(x['valid_count'] for x in rows),valid_frame_max=max(x['valid_count'] for x in rows),diagnostic_fail_frames=[x['frame'] for x in rows if not x['qc_pass_diagnostic']],step_fb_valid_native_px=stat(all_valid),heldout_agreement_native_px=stat(agree),heldout_valid_nonreference=len(agree),heldout_possible_nonreference=(COUNT-1)*len(HOLDS),per_frame_metrics=[{k:row[k] for k in ('frame','time_s','valid_count','coverage','step_fb_valid','global_fit_residual','local_leave_one_out','qc_pass_diagnostic','held_out_templates')} for row in rows])
P('Tracking-QC.json').write_text(json.dumps(summary,indent=2))
