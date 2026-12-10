import subprocess, sys, time, re, json
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'ddgs'], check=False)
import requests
UA = {'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36', 'Accept-Language': 'es-419,es;q=0.9'}
q = 'software gestión de cementerios municipios Argentina'
from ddgs import DDGS
for motor in ('auto', 'duckduckgo', 'bing', 'brave', 'mojeek', 'yahoo', 'google', 'yandex', 'wikipedia'):
    try:
        res = list(DDGS().text(q, max_results=5, backend=motor) or []); print('ddgs', motor, len(res), [r.get('href') for r in res[:3]])
    except Exception as ex: print('ddgs', motor, 'ERR', type(ex).__name__, str(ex)[:150])
    time.sleep(1)
for name, url, kw in [('ddg-lite', 'https://lite.duckduckgo.com/lite/', {'data': {'q': q}}), ('ddg-html', 'https://html.duckduckgo.com/html/', {'data': {'q': q}}),
                      ('mojeek', 'https://www.mojeek.com/search', {'params': {'q': q}}), ('bing', 'https://www.bing.com/search', {'params': {'q': q, 'setlang': 'es'}}),
                      ('brave', 'https://search.brave.com/search', {'params': {'q': q}}), ('startpage', 'https://www.startpage.com/do/search', {'params': {'q': q}}),
                      ('marginalia', 'https://search.marginalia.nu/search', {'params': {'query': q}}), ('searx', 'https://searx.be/search', {'params': {'q': q, 'format': 'json'}})]:
    try:
        r = (requests.post if 'data' in kw else requests.get)(url, headers=UA, timeout=15, **kw)
        links = [u for u in re.findall(r'href="(https?://[^"]+)"', r.text) if not any(x in u for x in ('duckduckgo', 'mojeek', 'bing.com', 'microsoft', 'brave.com', 'startpage', 'marginalia', 'searx'))]
        print(name, r.status_code, len(r.text), len(links), links[:4])
    except Exception as ex: print(name, 'ERR', type(ex).__name__)
