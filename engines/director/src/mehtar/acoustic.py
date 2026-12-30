from .speech import pcm,keys,Path,np,time,resource,atomic,load,sha,require,sys
O=Path('phase21')
def infer(model):
    import onnxruntime as ort
    h=sha(model)
    require(h=='3d841795da90cb84a17f4cb8060d57eb690a61e3d4697292a04996772e8dab3b','weights')
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=5
    t=time.perf_counter()
    s=ort.InferenceSession(str(model),opt,providers=['CPUExecutionProvider'])
    report=dict(model='XDcobra/wav2vec2-large-xlsr-53-persian-ONNX',revision=load(O/'api')['sha'],sha256=h,license='Apache-2.0',engine=ort.__version__,mode='INT8 CPU',load_seconds=time.perf_counter()-t)
    print([(a.name,a.type,a.shape) for a in s.get_inputs()],flush=True)
    for k in keys:
        t=time.perf_counter()
        p=Path('phase2/audio')/(k+'-raw.wav')
        x=pcm(p)[None,:]
        x=(x-x.mean())/np.sqrt(x.var()+1e-7)
        feed={a.name:x.astype('float32') if 'input_values' in a.name else np.ones(x.shape,dtype=np.int64 if 'int64' in a.type else np.int32) for a in s.get_inputs()}
        y=s.run(None,feed)[0][0]
        require(y.shape==((x.size-400)//320+1,67) and np.isfinite(y).all(),str(y.shape))
        f=O/'logits'/(k+'.npy')
        np.save(f,y)
        elapsed=time.perf_counter()-t
        report[k]=dict(seconds=elapsed,RTF=elapsed*16000/x.size,peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,wav_sha256=sha(p),logits_sha256=sha(f))
        print(k,report[k],flush=True)
        atomic(O/'benchmark.json',report)
if __name__=='__main__':infer(Path(sys.argv[1]))
