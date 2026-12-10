
import os, glob, json, subprocess, sys
import pandas as pd
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 80); pd.set_option('display.max_colwidth', 120)
base = None
for root, dirs, files in os.walk('/kaggle/input'):
    print('DIR', root, len(files), files[:30])
    if 'data_dictionary.csv' in files: base = root
print('BASE', base)
print(open(os.path.join(base,'README.md')).read())
dd = pd.read_csv(os.path.join(base,'data_dictionary.csv'))
print('DICT cols', list(dd.columns), dd.shape)
dd.to_csv('/kaggle/working/data_dictionary.csv', index=False)
for f in sorted(glob.glob(os.path.join(base,'vw_*.csv'))):
    df = pd.read_csv(f)
    name = os.path.basename(f)
    print('\n=====', name, df.shape)
    for c in df.columns:
        s = df[c]
        nn = s.notna().sum()
        ex = s.dropna().astype(str).head(3).tolist()
        nu = s.nunique()
        print(f'  - {c!r}: nonnull={nn} uniq={nu} ex={[e[:140] for e in ex]}')
# PDF text
pdfs = glob.glob('/kaggle/input/**/*.pdf', recursive=True)
print('PDFS', pdfs)
try:
    subprocess.run([sys.executable,'-m','pip','install','-q','pypdf'],check=False)
    from pypdf import PdfReader
    for p in pdfs:
        r = PdfReader(p)
        txt = '\n'.join(pg.extract_text() or '' for pg in r.pages)
        open('/kaggle/working/examples.txt','w').write(txt)
        print('PDF chars', len(txt)); print(txt[:6000])
except Exception as e: print('pdf err', e)
# web search spike
import requests, time
H={'User-Agent':'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36'}
for url in ['https://html.duckduckgo.com/html/?q=govtech+startup+gestion+residuos+municipio','https://lite.duckduckgo.com/lite/?q=govtech+residuos','https://www.bing.com/search?q=govtech+residuos+municipio','https://govtechconnect.org/en/novedades','https://govtechplace.com.br/','https://search.marginalia.nu/search?query=govtech','https://www.mojeek.com/search?q=govtech+residuos']:
    try:
        r = requests.get(url, headers=H, timeout=20)
        print('WEB', url, r.status_code, len(r.text), r.text[:300].replace('\n',' '))
    except Exception as e: print('WEB', url, 'ERR', e)
try:
    subprocess.run([sys.executable,'-m','pip','install','-q','ddgs'],check=False)
    from ddgs import DDGS
    res = DDGS().text('startup govtech reclamos vecinales municipio', max_results=5)
    print('DDGS', json.dumps(res, ensure_ascii=False)[:2000])
except Exception as e: print('ddgs err', e)
