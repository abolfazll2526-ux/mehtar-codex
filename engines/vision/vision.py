import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import numpy as np,cv2 as cv,json,sys
from pathlib import Path
from scipy.spatial import Delaunay
cv.setNumThreads(2)
def stats(x):
 return dict(n=len(x),mean=float(np.mean(x)),p95=float(np.percentile(x,95)),peak=float(max(x))) if x else None
def fit(X,Y,z):
 # Robust local affine in reference space. No NCC targets used in fit.
 d=np.linalg.norm(X-z,axis=1);i=d.argsort()[:16]
 A=np.c_[X[i]-z,np.ones(len(i))];b=Y[i]
 w=1/(1+(d[i]/55)**4);u=w.copy()
 for _ in range(4):
  s=np.sqrt(u[:,None]);M,_,rank,_=np.linalg.lstsq(A*s,b*s,rcond=None)
  if rank<3:raise ValueError('degenerate')
  e=np.linalg.norm(A@M-b,axis=1)
  u=w*np.minimum(1,1.5/np.maximum(e,.001))
 return M[2]
root,out=map(Path,sys.argv[1:3]);out.mkdir(parents=True,exist_ok=False)
def save(name,v):(out/name).write_text(json.dumps(v,indent=2,allow_nan=False))
t=json.loads((root/'tracking/Tracking.json').read_text())
r=t['reference_frame'];frames=t['frames'];src=t['source']
if [f['frame'] for f in frames]!=list(range(src['source_start_frame'],src['source_end_exclusive'])):raise ValueError('broken timeline')
anchors=json.loads(Path(sys.argv[3]).read_text()) if len(sys.argv)>3 else [[1029,1967],[1273,1988]]
scale=1080/src['width'];rows=[];errors=[];flags=[]
for f in frames:
 j=f['frame'];p=[a for a in f['points'] if a['valid']]
 X=np.array([a['reference'] for a in p]);Y=np.array([a['position'] for a in p])
 mesh=Delaunay(X);marks=[];risk=[]
 for z in anchors:
  k=mesh.find_simplex(z).item()
  if k<0:marks.append(None);risk.append('outside');continue
  ids=mesh.simplices[k];a=mesh.transform[k];w=a[:2]@(z-a[2])
  q=np.r_[w,1-w.sum()]@Y[ids];alt=fit(X,Y,z)
  if np.linalg.det(np.diff(Y[ids],axis=0))*np.linalg.det(np.diff(X[ids],axis=0))<=0:risk.append('fold')
  if np.linalg.norm(q-alt)*scale>1:risk.append('disagreement')
  marks.append(dict(mesh=q.tolist(),robust=alt.tolist(),output1080=(q*scale).tolist()))
 if j!=r:
  for h in f['held_out_templates']:
   if h['agreement_px'] is None or h['ncc_observation'] is None:risk.append('missing');continue
   err=np.linalg.norm(fit(X,Y,h['reference'])-h['ncc_observation'])*scale
   errors.append([j,h['id'],h['agreement_px']*scale,err])
   if h['agreement_px']*scale>1.5 or h['ncc']<.9:risk.append('check NCC')
 if risk:flags.append(j)
 rows.append(dict(frame=j,seconds=j/src['fps'],anchors=marks,review=sorted(set(risk))))
save('anchors.json',dict(reference=anchors,frames=rows));save('paired.json',errors)
report=dict(frames=len(rows),review=flags,paired_columns=['source_frame','id','mesh_px1080','robust_px1080'],mesh=stats([e[2] for e in errors]),robust=stats([e[3] for e in errors]),release='REVIEW_ONLY')
if (root/'rotoscopy').exists():
 path=root/'rotoscopy';metrics=json.loads((path/'frame_metrics.json').read_text())
 audit=[]
 for i,m in enumerate(metrics):
  a=cv.imread(str(path/'alpha_native'/('alpha_%04d.png'%i)),cv.IMREAD_UNCHANGED)
  if a is None or a.dtype!=np.uint16 or a.shape!=(3840,2160) or m['source_frame']!=81+i:raise ValueError(i)
  mask=(a>=32768).astype('uint8')
  count,labels,boxes,_=cv.connectedComponentsWithStats(mask)
  sizes=sorted(boxes[1:,4].tolist(),reverse=True)
  if not sizes or mask.mean()>.99:raise ValueError('invalid matte')
  audit.append(dict(frame=i+81,extra_pixels=sum(sizes[1:]),largest_extra=max(sizes[1:],default=0),warp_mae_logged=m.get('warped_alpha_mae',0)))
  del labels
 if len(audit)!=75:raise ValueError('incomplete')
 save('alpha-audit.json',audit)
 report.update(alpha=len(audit),inspect={k:[a['frame'] for a in sorted(audit,key=lambda v:-v[k])[:5]] for k in ['extra_pixels','warp_mae_logged']})
save('summary.json',report);print(report)
