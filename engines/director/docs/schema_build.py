import json,pathlib
def obj(**kw):return dict(type='object',additionalProperties=False,properties=kw,required=list(kw))
def const(x):return dict(const=x)
def enum(*v):return dict(enum=v)
def save(name,s):
    s['$schema']='https://json-schema.org/draft/2020-12/schema'
    for d in ['schemas','src/mehtar']:
        pathlib.Path(d,name+'.schema.json').write_text(json.dumps(s,indent=2)+'\n')
sha=dict(type='string',pattern='^[0-9a-f]{64}$')
version=const('rebuild-0.2.1-rc0')
scope=enum('SYNTHETIC_FIXTURE_ONLY','PROJECT_INPUTS')
status=enum('EXECUTED_PASS','BLOCKED')
row=obj(source_id=enum('STANDARD','C1517','C1531','C1532','C1534','FIXTURE'),canonical_name=dict(type='string',pattern=r'^[^/\\]+$'),exists=dict(type='boolean'),permission=enum('READ_ONLY','FIXTURE_ONLY'),mime=enum(None,'application/octet-stream','application/zip','video/mp4','text/plain'),sha256=dict(anyOf=[sha,const(None)]),bytes=dict(type=['integer','null'],minimum=0),status=status,reason=enum(None,'EMPTY','MISSING','CORRUPT'))
save('input_manifest',obj(core=obj(version=version,scope=scope,sources=dict(type='array',items=row,minItems=1,maxItems=5,uniqueItems=True)),core_sha256=sha,input_root=dict(type='string',pattern='^/')))
save('phase_status',obj(version=version,phase=const(0),scope=scope,status=status,core_sha256=sha,manifest_sha256=sha,run_id=dict(type='string',pattern='^[0-9a-f]{32}$'),applied=const(False),render_executed=const(False),phase1=const('NOT_ASSESSED'),owner_approved=const(False),art=const('NOT_ASSESSED'),employer_reference_is_criterion=const(False)))
