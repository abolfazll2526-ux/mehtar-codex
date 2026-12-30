from playwright.sync_api import sync_playwright
from pathlib import Path
with sync_playwright() as pw:
 b=pw.chromium.launch(executable_path=__import__('os').getenv('CHROME','/tmp/chromium'),args=['--no-sandbox','--autoplay-policy=no-user-gesture-required'])
 p=b.new_page(viewport={'width':390,'height':840});errors=[]
 p.on('pageerror',lambda e:errors.append(str(e)))
 p.goto(Path('MEHTAR-Workbench.html').resolve().as_uri())
 print(errors,p.locator('#title').inner_text())
 for t,n in enumerate([49,54,46]):
    for i in range(n):
        p.evaluate(f"show({t},{i});document.getElementById('play').click()")
        p.wait_for_function('document.querySelector("audio").readyState>=2 && document.querySelector("audio").duration>0')
    print(t,n,'audio loaded')
 p.evaluate("show(0,0)")
 for id in ['full','prior','solo']:
    p.click('#'+id);p.wait_for_function('document.querySelector("audio").currentTime>0')
 p.click('#add');p.fill('#edit','آزمون');p.fill('#a','0.11');p.click('#save')
 with p.expect_download() as d:p.click('#download')
 p.reload();p.set_input_files('#file',dict(name='test.json',mimeType='application/json',buffer=d.value.path().read_bytes()))
 p.wait_for_function('store.extra.length===1')
 assert p.evaluate('Object.values(store.notes)[0].range[0]')==1760
 print('width',p.evaluate('document.body.scrollWidth'),errors)
 assert not errors
 b.close()
