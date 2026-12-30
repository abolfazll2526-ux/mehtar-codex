from mehtar.speech import *
from importlib.metadata import version
import faster_whisper
sil=Path(faster_whisper.__file__).parent/'assets/silero_vad_v6.onnx'
rows={}
for name,pkg,lic,url,files,mode in [
('tiny','tinyasr','Apache-2.0','https://huggingface.co/TelegramMessenger/TinyASR/resolve/0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239/models/fa.tzf.gz',[W/'fa.tzf.gz'],'fa INT4 TZF7 threads=2'),
('tiny_vad','tinyasr','MIT','https://raw.githubusercontent.com/dkaraush/tinyasr/b96f6cd1c8d98f86b74098f58cad70a89b64b7c6/models/silero_vad.onnx.gz',[W/'vad.gz'],'internal 6.3'),
('whisper','faster-whisper','MIT','https://huggingface.co/Systran/faster-whisper-small/tree/536b0662742c02347bc0e980a01041f333bce120',list((W/'wh').glob('*')),'OpenAI Whisper small CT2 int8 fa beam5'),
('silero','faster-whisper','MIT','https://github.com/snakers4/silero-vad',[sil],'v6 ONNX'),
('vosk','vosk','Apache-2.0','https://alphacephei.com/vosk/models/vosk-model-small-fa-0.42.zip',list((W/'vosk-model-small-fa-0.42').rglob('*')),'fa-0.42')]:
    rows[name]=dict(package=pkg,version=version(pkg),license_weights=lic,source=url,mode=mode,hardware='Xeon Platinum 8573C CPU offline',hashes={str(f.relative_to(W)) if f!=sil else f.name:sha(f) for f in files if f.is_file()})
atomic(D/'model_registry.json',rows)
