import sys,os,hashlib,subprocess,shutil
from pathlib import Path
src,out=map(lambda s:Path(s).resolve(),sys.argv[1:3])
kit=Path(__file__).resolve().parent
if not shutil.which('ffmpeg'):raise RuntimeError('FFmpeg required')
files={'C1610.MP4':'0282630be80873b0a3ad2db92ad1060cf3d6c981741b32dc4d18ef0d9e6c5b90'}
for line in (kit/'replay/source_model_SHA256.txt').read_text().splitlines():
 h,f=line.split();files[f]=h
for f,h in files.items():
 with (src/f).open('rb') as stream:
  if hashlib.file_digest(stream,'sha256').hexdigest()!=h:raise ValueError(f)
out.mkdir(parents=True,exist_ok=False)
env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',PYTHONOPTIMIZE='')
for name,script,assets in [('tracking','precision_tracking.py',['C1610.MP4']),('rotoscopy','roto.py',['C1627.MP4','rvm_mobilenetv3_fp32.onnx'])]:
 d=out/name;d.mkdir()
 for f in assets:(d/f).symlink_to(src/f)
 subprocess.run([sys.executable,kit/'replay'/script],env=env,cwd=d,check=True)
subprocess.run([sys.executable,kit/'vision.py',out,out/'audit'],check=True)
