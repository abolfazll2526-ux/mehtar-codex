# Pre-occlude a full-frame straight-alpha BGRA graphic for overlay above the original.
import sys,cv2 as cv,numpy as np
from pathlib import Path
def occlude(x,a):
 if x is None or a is None or a.dtype!=np.uint16 or x.dtype!=np.uint8 or x.ndim!=3 or x.shape[2]!=4 or a.ndim!=2:raise ValueError('expected BGRA8 and grayscale16')
 h,w=x.shape[:2]
 if a.shape[0]*w!=a.shape[1]*h:raise ValueError('aspect mismatch')
 m=cv.resize(a,(w,h),interpolation=cv.INTER_AREA).astype(np.uint32)
 y=x.copy();y[:,:,3]=(x[:,:,3].astype(np.uint32)*(65535-m)+32767)//65535
 return y
if __name__=='__main__':
 if sys.argv[1]=='test':
  x=np.full((1,3,4),255,np.uint8)
  assert occlude(x,np.array([[0,32768,65535]],np.uint16))[0,:,3].tolist()==[255,127,0]
  print('PASS');quit()
 masks,cards,out=map(Path,sys.argv[1:4]);out.mkdir(exist_ok=False)
 for i in range(75):
  load=lambda p:cv.imread(str(p),-1)
  y=occlude(load(cards/('card_%04d.png'%i)),load(masks/('alpha_%04d.png'%i)))
  if not cv.imwrite(str(out/('overlay_%04d.png'%i)),y):raise IOError(i)
