from mehtar.review import *
templates=[]
for k in keys:
    templates.append(dict(project='SHIN',speaker='UNKNOWN',source=k+'.MP4',original_sha256=load(D/'channels.json')[k]['source_sha256'],audio='audio/'+k+'-raw.wav',audio_sha256=sha(D/'audio'/(k+'-raw.wav')),sample_rate=16000,human_transcript=None,human_words=[],approved=False,split=None,reviewer=None))
atomic(D/'training_template.json',dict(template_word=dict(text=None,start_sample=None,end_sample_exclusive=None),records=templates,eligible=0,fine_tune='NOT_ASSESSED'))
atomic(D/'state.json',dict(version='rebuild-0.2.0-rc0',dataset='SHIN_INDEPENDENT',model_execution='EXECUTED_PASS',human_reference=NA,accuracy=NA,phase2_1=NA,phase3=NA,editing=False,owner_approved=False,historical=load('workspace/phase1/state.json')['historical']))
