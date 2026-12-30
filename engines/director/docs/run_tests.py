import time,resource,subprocess,json,re,sys
from pathlib import Path
start=time.perf_counter()
p=Path('logs/pytest.log')
with p.open('w') as log:
    r=subprocess.run([sys.executable,'-m','pytest','-vv','--color=no','--durations=0'],stdout=log,stderr=subprocess.STDOUT)
wall=time.perf_counter()-start
peak=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
ids=re.findall(r'^(tests/\S+) (PASSED|FAILED|SKIPPED|ERROR)',p.read_text(),re.M)
if r.returncode or len(dict(ids))!=len(ids) or not ids or any(v!='PASSED' for k,v in ids):sys.exit('incomplete test run')
Path('logs/tests.json').write_text(json.dumps(dict(wall_seconds=wall,peak_child_rss_KiB=peak,exit_code=r.returncode,unique=len(ids),tests=[dict(nodeid=k,status='EXECUTED_PASS',kind='REAL_USER_MEDIA' if 'real_shin' in k else 'ACTUAL_ORIGINAL_STANDARD' if 'source_standard' in k else 'SYNTHETIC_FIXTURE_ONLY') for k,v in ids]),indent=2))
print(len(ids),wall,peak)
