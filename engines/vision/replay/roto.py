import os, sys, time, json, hashlib, subprocess as sp
import numpy as np, cv2 as cv, onnxruntime as ort
from pathlib import Path
from PIL import Image, ImageDraw
cv.setNumThreads(2)
W,H,FPS=2160,3840,25
START=81    # 3.24s. Last 75 frames, through 6.24s.
END=156
# Start from 2.76s=69th frame for 12 warmup frames, not reported as tested CTA.
WARM=69
ROOT=Path.cwd(); ALPHA=ROOT/'alpha_native'; ALPHA.mkdir(exist_ok=True)
opts=ort.SessionOptions();opts.intra_op_num_threads=3;opts.inter_op_num_threads=1
opts.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
sess=ort.InferenceSession('rvm_mobilenetv3_fp32.onnx',sess_options=opts,providers=['CPUExecutionProvider'])
ratio=np.array([.125],dtype=np.float32)
states=[np.zeros((1,1,1,1),dtype=np.float32) for _ in range(4)]
decoder=sp.Popen(['ffmpeg','-v','error','-threads','2','-ss',str(WARM/FPS),'-i','C1627.MP4','-an','-f','rawvideo','-pix_fmt','rgb24','-'],stdout=sp.PIPE)
# Native inference: actual input/output resolution, neural branch receives downsampled image then full native output refiner.
# Preview video is scaled half-size for manageable file size.
pw,ph=1080,1920
def video(name,w,h,pix='rgb24',crf='17'):
 return sp.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt',pix,'-s',f'{w}x{h}','-r',str(FPS),'-i','-','-an','-c:v','libx264','-preset','veryfast','-crf',crf,'-threads','2','-pix_fmt','yuv420p',name],stdin=sp.PIPE)
comp=video('Rotoscopy-Debug.mp4',pw,ph)
matte=video('Rotoscopy-Alpha-Preview.mp4',pw,ph,pix='gray')
records=[]; pixels=W*H; t0=time.time(); prev_gray=None; prev_small=None
# Temporal warp metric at quarter scale (540×960) to reduce CPU; is proxy, not true accuracy.
sw,sh=540,960
checker=np.indices((ph,pw)).sum(0) # actual checker below
yy,xx=np.indices((ph,pw)); base=np.where(((xx//80+yy//80)%2)[...,None]>0,np.array([58,47,88]),np.array([22,85,86])).astype('uint8')
for i in range(WARM,END):
    raw=decoder.stdout.read(pixels*3)
    if len(raw)!=pixels*3:raise RuntimeError(f'decoder ended before {i}, bytes={len(raw)}')
    rgb=np.frombuffer(raw,np.uint8).reshape(H,W,3)
    src=(rgb.astype(np.float32)/255.0).transpose(2,0,1)[None]
    ts=time.time()
    fgr,pha,*states=sess.run(None,dict(src=src,r1i=states[0],r2i=states[1],r3i=states[2],r4i=states[3],downsample_ratio=ratio))
    a=np.clip(pha[0,0],0,1)
    if a.shape!=(H,W):raise RuntimeError(f'native alpha shape {a.shape}')
    if i>=START:
        idx=i-START
        p=(a*65535+.5).astype(np.uint16)
        cv.imwrite(str(ALPHA/f'alpha_{idx:04d}.png'),p,[cv.IMWRITE_PNG_COMPRESSION,1])
        a8=(a*255+.5).astype(np.uint8)
        small=cv.resize(a8,(sw,sh),interpolation=cv.INTER_AREA)
        g=cv.cvtColor(cv.resize(rgb,(sw,sh),interpolation=cv.INTER_AREA),cv.COLOR_RGB2GRAY)
        M=(small>=128).astype(np.uint8)
        n,_,stats,_=cv.connectedComponentsWithStats(M)
        sizes=sorted((int(v) for v in stats[1:,cv.CC_STAT_AREA]),reverse=True)
        x,y,w,h=cv.boundingRect(M)
        contour=cv.subtract(cv.dilate(M,np.ones((3,3),np.uint8)),cv.erode(M,np.ones((3,3),np.uint8)))
        # native pixel alpha counts; model confidence proxy
        n_fg=int((a>=.99).sum());n_bg=int((a<=.01).sum());n_mix=pixels-n_fg-n_bg
        row=dict(frame=idx,source_frame=i,source_time_s=i/FPS,alpha_shape=[W,H],foreground_frac=float(n_fg/pixels),background_frac=float(n_bg/pixels),soft_alpha_frac=float(n_mix/pixels),area_mask50=float(M.mean()),bbox_at_540x960=[x,y,w,h],components_at_540x960=max(0,n-1),largest_component_share=float(sizes[0]/sum(sizes)) if sizes else 0,edge_pixels_at_540x960=int(contour.sum()),inference_seconds=time.time()-ts)
        if prev_gray is not None:
            # backwards flow: current coords point toward previous frame
            flow=cv.calcOpticalFlowFarneback(g,prev_gray,None,.5,3,15,3,5,1.2,0)
            gy,gx=np.mgrid[:sh,:sw].astype(np.float32)
            prev_w=cv.remap(prev_small,gx+flow[:,:,0],gy+flow[:,:,1],cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
            A=small>=128;B=prev_w>=128
            un=(A|B).sum();iou=(A&B).sum()/max(1,un)
            # compare alpha only in union-dilated foreground/edge
            region=cv.dilate((A|B).astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)
            mae=float(np.abs(small.astype(np.float32)-prev_w.astype(np.float32))[region].mean()/255) if region.any() else 0
            row.update(warped_iou=float(iou),warped_alpha_mae=mae,area_delta_abs=abs(row['area_mask50']-records[-1]['area_mask50']))
        records.append(row);prev_gray=g;prev_small=small
        ap=cv.resize(a,(pw,ph),interpolation=cv.INTER_AREA)
        fg=cv.resize(np.clip(fgr[0].transpose(1,2,0)*255,0,255).astype(np.uint8),(pw,ph),interpolation=cv.INTER_AREA)
        comp_rgb=(fg*ap[:,:,None]+base*(1-ap[:,:,None])).astype(np.uint8)
        # Debug overlay shows actual contour / body edges on checkerboard; add tiny source-frame label.
        cv.putText(comp_rgb,f'SOURCE C1627 f{i} / alpha native 2160x3840',(35,65),cv.FONT_HERSHEY_SIMPLEX,1.0,(255,255,255),2,cv.LINE_AA)
        comp.stdin.write(comp_rgb.tobytes())
        matte.stdin.write((ap*255+.5).astype(np.uint8).tobytes())
        # contact sheet tile retains detail at 270x480 and 4× crop sheets are separate.
        if idx%1==0:
            Path('tiles').mkdir(exist_ok=True)
            tile=cv.resize(comp_rgb,(270,480),interpolation=cv.INTER_AREA)
            cv.imwrite(f'tiles/{idx:03d}.jpg',cv.cvtColor(tile,cv.COLOR_RGB2BGR),[cv.IMWRITE_JPEG_QUALITY,94])
        # native crop visual QC every frame; head+hands accessible against checker background.
        # Preserve native mask data so independent detailed ROI inspection is possible.
    print(f'{i}/{END-1} {time.time()-ts:.2f}s elapsed={time.time()-t0:.1f}',flush=True)
    if i>=START and ((i-START)%5==0): Path('frame_metrics.partial.json').write_text(json.dumps(records))
decoder.stdout.close();decoder.wait()
for p in (comp,matte):
 p.stdin.close();assert p.wait()==0
Path('frame_metrics.json').write_text(json.dumps(records,indent=2))
