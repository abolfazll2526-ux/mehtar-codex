from importlib.metadata import metadata
from pathlib import Path
from mehtar.contracts import load
import json,platform
env=load('workspace/phase0/environment.json')
tools={}
def add(name,version,url,license):
    tools[name]=dict(version=version,official_url=url,license=license,requires_gpu=False,requires_token=False,access='LOCAL_AVAILABLE')
add('Python',platform.python_version(),'https://www.python.org/','PSF-2.0')
for name,v in env['tools'].items():
    if name=='git':add(name,v,'https://git-scm.com/','GPL-2.0-only')
    else:add(name,v,'https://ffmpeg.org/'+name+'.html','GPL-2.0-or-later')
for line in Path('requirements-phase0.lock').read_text().splitlines():
    name,pin=line.split('==')
    d=metadata(name)
    if d['Version']!=pin:raise ValueError(name)
    add(name,pin,'https://pypi.org/project/'+name+'/',d.get('License-Expression') or d.get('License'))
Path('config/tool_registry.yaml').write_text(json.dumps(dict(scope='phase0',verification='local versions & metadata only; remote availability NOT_ASSESSED',tools=tools),indent=2)+'\n')
