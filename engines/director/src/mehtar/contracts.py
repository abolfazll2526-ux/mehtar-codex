import hashlib, json, math, os, tempfile
from pathlib import Path
from jsonschema import Draft202012Validator

def encode(obj):
    return json.dumps(obj,ensure_ascii=False,sort_keys=True,allow_nan=False,separators=(',',':')).encode()

def digest(obj):
    return hashlib.sha256(encode(obj)).hexdigest()

def unique(items):
    d=dict(items)
    if len(d)!=len(items): raise ValueError('duplicate key')
    return d

def load(p):
    obj=json.loads(Path(p).read_text(encoding='utf8'),object_pairs_hook=unique)
    encode(obj)
    return obj

def validate(name,obj):
    encode(obj)
    schema=load(Path(__file__).with_name(name+'.schema.json'))
    Draft202012Validator(schema).validate(obj)

def safe(p):
    p=Path(p)
    if '..' in p.parts or any(q.is_symlink() for q in (p,*p.parents)):
        raise ValueError('unsafe path')
    return p.resolve()

def atomic(path,obj):
    data=encode(obj)+b'\n'
    path=safe(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            f.close()
            os.replace(f.name,path)
        finally:
            Path(f.name).unlink(missing_ok=True)
