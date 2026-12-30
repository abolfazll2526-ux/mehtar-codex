from mehtar.align import *
import base64,json
get=lambda n:load(O/(n+'.json'))
words=get('after')
data=dict(audio={k:base64.b64encode(Path('phase2/audio',k+'-raw.wav').read_bytes()).decode() for k in keys},context={k:' '.join(w['raw'] for w in words if w['source']==k) for k in keys},words=[],alerts=[],network=[])
for w in words:
    a,b=w['before']
    data['words'].append(dict(uid=w['id'],source=w['source'],text=w['raw'],range=w['candidate'],before=w['before'],label='نامطمئن' if w['flags'] else 'پیشنهاد آوایی',detail=f'قبلی {a/16000:.3f} تا {b/16000:.3f} ثانیه',reason='پیشنهاد شین، فقط با تأیید شنیداری' if w['raw']=='شیم' else 'عدد، نام یا فعل حساس را بررسی کن' if 'critical_text' in w['flags'] else 'مرز نامطمئن است' if w['flags'] else ''))
for dest,name in [('alerts','legacy_alerts'),('network','network')]:
    for r in get(name):
        data[dest].append(dict(uid='alert-'+str(r['alert_id']),source=r['source'],text=' / '.join(r['texts']),range=r['samples'],label=r.get('against','بررسی صوت'),detail=' · '.join(r['ids']),reason='پایان جمله' if r.get('ending') else 'داوری لازم است'))
Path('MEHTAR-Workbench.html').write_text(Path('docs/workbench.html').read_text().replace('__DATA__',json.dumps(data,ensure_ascii=False).replace('</','<\\/')))
