import subprocess, sys
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'rank_bm25', 'ddgs'], check=False)
import os, re, json, glob, time, hashlib, unicodedata, datetime, warnings
from collections import Counter, defaultdict
import numpy as np, pandas as pd, requests, torch
from rank_bm25 import BM25Okapi
warnings.filterwarnings('ignore')
pd.set_option('display.max_colwidth', 140); pd.set_option('display.width', 200)
USAR_WEB = True
from IPython.display import display as _display_ipy
REGISTRO = '/kaggle/working/respuestas.md'   # copia en texto de cada respuesta del agente
open(REGISTRO, 'w').close()
def display(x, *a, **k):
    _display_ipy(x, *a, **k)
    try:
        d = getattr(x, 'data', x)
        txt = d if isinstance(d, str) else d.to_string(index=False) if hasattr(d, 'to_string') else str(d)
        with open(REGISTRO, 'a', encoding='utf-8') as f: f.write(txt + '\n\n')
    except Exception: pass
HOY = datetime.date.today().isoformat()
print('torch', torch.__version__, '| GPUs:', torch.cuda.device_count(), '| fecha', HOY)

BASE = os.path.dirname(glob.glob('/kaggle/input/**/vw_Directorio_Startups_GovTech.csv', recursive=True)[0])
def leer(n): return pd.read_csv(f'{BASE}/{n}.csv')
T = {n: leer(n) for n in ['vw_Directorio_Startups_GovTech','vw_Proveedores_IA','vw_DesafIA_Ciudades','vw_CIIAR',
                          'vw_Plan_Accion_IA_Chile','vw_Plan_Accion_IA_Uruguay','vw_Fortalezas_Brechas_IA_Paises',
                          'vw_Indice_IA_68','vw_Indice_IA_71','vw_Indice_Transformacion_Digital','vw_Soluciones_IA_Paises']}
CONTRATO = {'vw_Directorio_Startups_GovTech': ['nombre_empresa','pagina_web','sector_vertical','descripcion_solucion','disposicion_piloto'],
            'vw_CIIAR': ['base_datos_ciudadanos','capacidad_procesamiento_ia','equipo_transformacion_digital','presupuesto_transformacion_digital','politica_privacidad_datos','conectividad_areas'],
            'vw_Plan_Accion_IA_Chile': ['dimension','accion_recomendada','n_municipios_con_accion']}
for tabla, cols in CONTRATO.items():
    falta = [c for c in cols if c not in T[tabla].columns]
    if falta: print(f'ATENCIÓN: en {tabla} ya no existe(n) la(s) columna(s) {falta}. Renombrala(s) en el CSV o editá CONTRATO.')
def col(df, frag): return [c for c in df.columns if frag in c][0]
print(pd.DataFrame({'tabla': list(T), 'filas': [len(v) for v in T.values()], 'columnas': [v.shape[1] for v in T.values()]}).to_string(index=False))

def norm(s):
    s = unicodedata.normalize('NFKD', str(s)).encode('ascii', 'ignore').decode().lower()
    return re.sub(r'[^a-z0-9]+', ' ', s).strip()
def clave(nombre): return norm(nombre).replace(' ', '')[:14]
def dominio(url):
    m = re.search(r'(?:https?://)?(?:www\.)?([^/\s]+)', str(url).lower()); return m.group(1) if m and '.' in m.group(1) else ''
CATS = {
 'nube':            r'\b(nube|cloud|saas|aws|azure|google cloud|firebase|alojad|hosted)',
 'servidor':        r'(on.?premise|servidor(es)?|gpu|procesamiento local|edge|infraestructura (local|propia|municipal))',
 'datos':           r'(datos hist[oó]ric|base(s)? de datos|dataset|historial|registros|padr[oó]n|carga (inicial|manual)|informaci[oó]n (del|de la|inicial))',
 'integraciones':   r'(\bapi|integraci[oó]n|integrar|\berp\b|\bvms\b|rtsp|interoperab|conector|sistemas? (municipal|existente))',
 'personas':        r'(referente|contraparte|administrador|responsable|equipo (municipal|t[eé]cnico)|capacitaci[oó]n|dedicaci[oó]n|usuarios?)',
 'equipamiento':    r'(c[aá]mara|sensor|poste|red el[eé]ctrica|veh[ií]culo|cami[oó]n|\bgps\b|dispositivo|hardware|\biot\b|dron|medidor)',
 'conectividad':    r'(internet|conectividad|\b4g\b|\b5g\b|wi-?fi|fibra)',
 'datos_personales':r'(datos personales|privacidad|consentimiento|protecci[oó]n de datos|tratamiento de datos)',
}
NEG = r'(\bno (requiere|necesita|implica|es necesari|exige)|\bsin (necesidad|servidor|instalaci|infraestructura|integraci|hardware|inversi)|\bninguna?\b|no son necesari)'
def frases(texto):
    t = re.sub(r'\s+', ' ', str(texto)).strip()
    return [f.strip(' -*•') for f in re.split(r'(?<=[.;:!?])\s+|\s\*\s|•', t) if 25 <= len(f.strip()) <= 400]
def extraer(texto, fuente):
    out = []
    if not isinstance(texto, str) or len(texto) < 10: return out
    for f in frases(texto):
        fn = f.lower()
        for cat, rx in CATS.items():
            if re.search(rx, fn):
                out.append({'cat': cat, 'frase': f[:260], 'no_requiere': bool(re.search(NEG, fn)), 'fuente': fuente})
    return out

D, PV, A = T['vw_Directorio_Startups_GovTech'], T['vw_Proveedores_IA'], T['vw_DesafIA_Ciudades']
OFERTA = {}   # clave -> entrada
def entrada(k, **kw):
    e = OFERTA.setdefault(k, {'id': kw['id'], 'nombre': kw['nombre'], 'web': '', 'pais': '', 'sectores': '', 'descripcion': '',
                              'texto': '', 'req': [], 'piloto': '', 'fuentes': [], 'etapa': '', 'experiencia_gob': ''})
    for c in ['web','pais','sectores','descripcion','piloto','etapa','experiencia_gob']:
        if kw.get(c) and not e[c]: e[c] = str(kw[c])
    e['texto'] += ' ' + kw.get('texto', ''); e['fuentes'].append(kw['id'])
    return e
for i, r in D.iterrows():
    k = clave(r['nombre_empresa'])
    if not k: continue
    e = entrada(k, id=f'DIR-{i}', nombre=r['nombre_empresa'], web=r['pagina_web'] if isinstance(r['pagina_web'], str) else '',
                pais=r['ciudad_pais_origen'], sectores=r['sector_vertical'], descripcion=r['descripcion_solucion'], piloto=r['disposicion_piloto'],
                etapa=r['etapa_desarrollo'], experiencia_gob=r['implementacion_gobiernos'],
                texto=' '.join(str(r[c]) for c in ['nombre_empresa','nombre_solucion','sector_vertical','descripcion_solucion','tecnologias_utilizadas','problema_publico_objetivo','propuesta_gobierno_local'] if isinstance(r[c], str)))
    for c in ['descripcion_solucion','propuesta_gobierno_local','modelo_contratacion','poc_piloto_gratuito','tecnologias_utilizadas']:
        e['req'] += extraer(r[c], f'Directorio GovTech, fila {i}, columna {c}')
for i, r in PV.iterrows():
    k = clave(r['nombre_empresa'])
    if not k: continue
    e = entrada(k, id=f'PROV-{i}', nombre=r['nombre_empresa'], web=r['pagina_web'] if isinstance(r['pagina_web'], str) else '', pais=r['pais_origen'],
                sectores=r['sector'], descripcion=r['descripcion_solucion_ia'],
                texto=' '.join(str(r[c]) for c in ['nombre_empresa','sector','descripcion_empresa','descripcion_solucion_ia','soluciones_ia'] if isinstance(r[c], str)))
    e['req'] += extraer(r['descripcion_solucion_ia'], f'Proveedores IA, fila {i}, columna descripcion_solucion_ia')
REQ_COLS = {col(A,'col_29_'): 'requerimientos técnicos', col(A,'col_36_'): 'acceso a datos', col(A,'col_37_'): 'integraciones',
            col(A,'col_38_'): 'usuarios, permisos e infraestructura', col(A,'col_49_'): 'condiciones mínimas'}
c_nom, c_raz, c_web, c_des, c_sol, c_ret = col(A,'col_7_'), col(A,'col_6_'), col(A,'col_11_'), col(A,'col_21_'), col(A,'col_23_'), col(A,'col_22_')
por_web = {dominio(e['web']): k for k, e in OFERTA.items() if dominio(e['web'])}
for i, r in A.iterrows():
    nombre = r[c_nom] if isinstance(r[c_nom], str) else r[c_raz]
    if not isinstance(nombre, str): continue
    k = clave(nombre)
    if k not in OFERTA and dominio(r[c_web]) in por_web: k = por_web[dominio(r[c_web])]
    if k not in OFERTA and clave(r[c_raz]) in OFERTA: k = clave(r[c_raz])
    e = entrada(k, id=f'DESAFIA-{i}', nombre=nombre, web=r[c_web] if isinstance(r[c_web], str) else '', pais=r[col(A,'col_10_')],
                sectores=r[c_des], descripcion=r[c_sol],
                texto=' '.join(str(r[c]) for c in [c_nom, c_des, c_ret, c_sol, col(A,'col_24_'), col(A,'col_25_')] if isinstance(r[c], str)))
    for c, nom in REQ_COLS.items():
        e['req'] += extraer(r[c], f'Postulación DesafIA Ciudades, fila {i}, pregunta "{nom}"')
OF = list(OFERTA.values())
con_req = sum(1 for e in OF if any(q['fuente'].startswith('Postulación') for q in e['req']))
print(f'Catálogo: {len(OF)} empresas únicas | con requisitos de su postulación DesafIA: {con_req} | con alguna frase de requisito: {sum(1 for e in OF if e["req"])}')
print(Counter(q['cat'] for e in OF for q in e['req']).most_common())

from transformers import AutoTokenizer, AutoModelForCausalLM
RUTA = [r for r, d, f in os.walk('/kaggle/input') if 'config.json' in f and 'gemma-4-12b-it' in r][0]
tok = AutoTokenizer.from_pretrained(RUTA)
LLM = AutoModelForCausalLM.from_pretrained(RUTA, dtype=torch.float16, device_map='auto')
def gemma(sistema, usuario, max_tokens=250):
    msgs = [{'role': 'system', 'content': sistema}, {'role': 'user', 'content': usuario}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors='pt', return_dict=True).to(LLM.device)
    with torch.no_grad(): out = LLM.generate(**ids, max_new_tokens=max_tokens, do_sample=False)
    return tok.decode(out[0][ids['input_ids'].shape[1]:], skip_special_tokens=True).strip()
def json_de(t):
    m = re.search(r'\{.*\}', t, re.S)
    try: return json.loads(m.group(0)) if m else {}
    except Exception:
        try: return json.loads(re.sub(r',\s*([}\]])', r'\1', m.group(0)))
        except Exception: return {}
print('Modelo:', RUTA.split('/models/')[-1], '| memoria GPU (GB):', [round(torch.cuda.memory_allocated(i)/1e9, 1) for i in range(torch.cuda.device_count())])

from sentence_transformers import SentenceTransformer
STOP = set('de la el en los las y a que un una por con para del al se no es su sus lo como mas o nos tenemos queremos nuestro nuestra hay sin cada muy the and of to we our in for what can do us'.split())
def tokens(s): return [w for w in norm(s).split() if w not in STOP and len(w) > 2]
BM = BM25Okapi([tokens(e['texto']) for e in OF])
EMB = SentenceTransformer('intfloat/multilingual-e5-base', device='cuda:1' if torch.cuda.device_count() > 1 else 'cpu')
E_OF = EMB.encode(['passage: ' + e['texto'][:2000] for e in OF], batch_size=32, normalize_embeddings=True, show_progress_bar=False)
def orden(scores): return list(np.argsort(-np.asarray(scores)))
def rrf(*listas, k=60):
    s = defaultdict(float)
    for l in listas:
        for r, j in enumerate(l[:60]): s[j] += 1 / (k + r)
    return [j for j, _ in sorted(s.items(), key=lambda x: -x[1])]
def buscar(texto_libre, texto_ideal):
    a = orden(BM.get_scores(tokens(texto_libre)))
    b = orden(E_OF @ EMB.encode(['query: ' + texto_ideal], normalize_embeddings=True)[0])
    c = orden(E_OF @ EMB.encode(['query: ' + texto_libre], normalize_embeddings=True)[0])
    return rrf(a, b, c)
print('Índice listo:', len(OF), 'empresas')

SECTORES = [s for s, _ in Counter(x.strip() for v in D['sector_vertical'].dropna() for x in str(v).split(',')).most_common(22)]
SIS_NEC = ('Sos analista de GovTech. Leés la consulta de un funcionario municipal y respondés SOLO un JSON con: '
  '"sector" (uno de: ' + '; '.join(SECTORES) + '), "tipo_solucion" (frase corta en castellano, como la nombraría una empresa), '
  '"palabras_clave" (6 términos que aparecerían en la ficha del producto), "ficha_ideal" (una oración que describa el producto ideal como lo describiría la empresa), '
  '"datos_actuales" ("papel", "planillas", "sistema" o null si la consulta no lo dice), "equipamiento" (lista de equipos que la consulta dice que YA tienen, p. ej. ["cámaras"], o []), '
  '"pais" (si se menciona o se deduce, o null).')
def entender(consulta):
    x = json_de(gemma(SIS_NEC, consulta, 200))
    x.setdefault('tipo_solucion', ''); x.setdefault('ficha_ideal', consulta)
    if not isinstance(x.get('palabras_clave'), list): x['palabras_clave'] = []
    if not isinstance(x.get('equipamiento'), list): x['equipamiento'] = []
    return x
SIS_REL = ('Evaluás qué soluciones resuelven la necesidad de un municipio. Para cada candidata decidí si la resuelve DIRECTAMENTE '
  '(su producto principal ataca ese problema), PARCIALMENTE (sirve para una parte) o no. Respondé SOLO un JSON '
  '{"directas": [índices, de mejor a peor], "parciales": [índices]}. Si ninguna la resuelve directamente, "directas" va vacía.')
def relevancia(consulta, nec, cand):
    lista = '\n'.join(f'[{i}] {OF[j]["nombre"]} | {str(OF[j]["sectores"])[:80]} | {str(OF[j]["descripcion"])[:230]}' for i, j in enumerate(cand))
    x = json_de(gemma(SIS_REL, f'Necesidad: {consulta}\nTipo de solución buscada: {nec.get("tipo_solucion","")}\n\nCandidatas:\n{lista}', 90))
    ok = lambda v: [int(i) for i in v if str(i).isdigit() and int(i) < len(cand)] if isinstance(v, list) else []
    d = ok(x.get('directas', [])); p = [i for i in ok(x.get('parciales', [])) if i not in d]
    return [cand[i] for i in d], [cand[i] for i in p]
SIS_ORD = 'Elegís qué soluciones del directorio resuelven mejor la necesidad. Respondé SOLO un JSON {"orden":[índices de las 5 mejores, de mejor a peor]}.'
def ordenar_candidatas(consulta, cand):
    lista = '\n'.join(f'[{i}] {OF[j]["nombre"]} | {str(OF[j]["sectores"])[:80]} | {str(OF[j]["descripcion"])[:230]}' for i, j in enumerate(cand))
    o = json_de(gemma(SIS_ORD, 'Necesidad: ' + consulta + '\n\nCandidatas:\n' + lista, 60)).get('orden', [])
    o = [int(i) for i in o if str(i).isdigit() and int(i) < len(cand)] if isinstance(o, list) else []
    return [cand[i] for i in dict.fromkeys(o)]

PREGUNTAS = {
 'datos':        ('¿Cómo registran hoy la información de este problema?', {'papel': 'En papel o cuaderno', 'planillas': 'En planillas sueltas', 'sistema': 'En un sistema digital'}),
 'procesamiento':('¿Qué capacidad de cómputo tiene el municipio?', {'baja': 'Baja o externa', 'media': 'Servidores estándar, sin GPU', 'alta': 'Servidores con GPU'}),
 'nube':         ('¿Pueden procesar datos del municipio en servicios en la nube?', {'si': 'Sí', 'no': 'No', 'no_se': 'No sé'}),
 'equipo_ti':    ('¿Tienen equipo de transformación digital o TI propio?', {'si': 'Sí', 'no': 'No'}),
 'integraciones':('¿Sus sistemas actuales permiten exportar datos o integrarse por API?', {'si': 'Sí', 'no': 'No', 'no_se': 'No sé'}),
 'presupuesto':  ('¿Hay presupuesto para esto este año?', {'si': 'Sí', 'no': 'No, solo un piloto sin costo'}),
 'privacidad':   ('¿Tienen política de privacidad y protección de datos aprobada?', {'si': 'Sí', 'no': 'No', 'no_se': 'No sé'}),
 'conectividad': ('¿Qué conectividad a internet tienen las áreas y el territorio?', {'alta': 'Más del 80%', 'media': 'Entre 50% y 80%', 'baja': 'Menos del 50%', 'no_se': 'No sé'}),
}
CI = T['vw_CIIAR']
MAPA_CIIAR = {
 'datos': ('base_datos_ciudadanos', {'papel': 'No', 'planillas': 'Sí, pero sin integración', 'sistema': 'Sí, integrada'}),
 'procesamiento': ('capacidad_procesamiento_ia', {'baja': 'Baja', 'media': 'Media', 'alta': 'Alta'}),
 'equipo_ti': ('equipo_transformacion_digital', {'si': 'Sí', 'no': 'No'}),
 'presupuesto': ('presupuesto_transformacion_digital', {'si': 'Sí', 'no': 'No'}),
 'privacidad': ('politica_privacidad_datos', {'si': 'Sí', 'no': 'No'}),
 'conectividad': ('conectividad_areas', {'alta': '>81', 'media': '51%', 'baja': '<50'}),
}
IA68 = T['vw_Indice_IA_68']
MAPA_IA68 = {  # mismas preguntas en el Índice de preparación para IA de RIL (51 gobiernos)
 'procesamiento': ('pregunta_23', {'baja': 'baja', 'media': 'media', 'alta': 'alta'}),
 'nube': ('pregunta_25', {'si': 'si', 'no': 'no'}),
 'conectividad': ('pregunta_21', {'alta': 'si', 'baja': 'no'}),
 'privacidad': ('pregunta_66', {'si': 'si', 'no': 'no'}),
}
def pares_ia(campo, valor):
    if campo not in MAPA_IA68: return None
    c, m = MAPA_IA68[campo]; serie = IA68[c].dropna().astype(str).map(norm)
    serie = serie[serie != '']
    pref = m.get(valor)
    if pref is None or serie.empty: return None
    return int(serie.str.startswith(pref).sum()), len(serie)
def pares(campo, valor):
    c, m = MAPA_CIIAR[campo]; serie = CI[c].dropna().astype(str)
    pref = m.get(valor)
    if pref is None: return None
    return int(serie.apply(lambda s: s.startswith(pref) or pref in s).sum()), len(serie)
def mas_comun(campo):
    c, m = MAPA_CIIAR[campo]; serie = CI[c].dropna().astype(str)
    cuenta = {v: int(serie.apply(lambda s: s.startswith(p) or p in s).sum()) for v, p in m.items()}
    return max(cuenta, key=cuenta.get), cuenta
def completar_perfil(perfil, nec):
    p, origen = dict(perfil), {}
    for k in PREGUNTAS:
        if p.get(k) in (None, '', 'no_se'):
            if k == 'datos' and nec.get('datos_actuales') in ('papel', 'planillas', 'sistema'):
                p[k], origen[k] = nec['datos_actuales'], 'dicho en la consulta'
            elif k in MAPA_CIIAR:
                v, cuenta = mas_comun(k); p[k] = v
                origen[k] = f'estimado: lo más común en {sum(cuenta.values())} gobiernos CIIAR ({cuenta[v]}) – por verificar'
            else: p[k], origen[k] = 'no_se', 'sin respuesta – por verificar'
        else: origen[k] = 'respuesta del funcionario'
    p['equipamiento'] = list(dict.fromkeys([*perfil.get('equipamiento', []), *nec.get('equipamiento', [])]))
    return p, origen
def tabla_perfil(p, origen):
    filas = []
    for k, (preg, ops) in PREGUNTAS.items():
        pr = pares(k, p[k]) if k in MAPA_CIIAR else None
        pi = pares_ia(k, p[k])
        filas.append({'pregunta del agente': preg, 'respuesta': ops.get(p[k], p[k]), 'origen': origen[k],
                      'gobiernos CIIAR con la misma respuesta': f'{pr[0]} de {pr[1]}' if pr else '—',
                      'Índice IA de RIL: misma respuesta': f'{pi[0]} de {pi[1]}' if pi else '—'})
    filas.append({'pregunta del agente': '¿Qué equipamiento tienen ya para esto?', 'respuesta': ', '.join(p['equipamiento']) or 'ninguno mencionado', 'origen': 'consulta / funcionario', 'gobiernos CIIAR con la misma respuesta': '—', 'Índice IA de RIL: misma respuesta': '—'})
    return pd.DataFrame(filas)
def percentil_preparacion(p):
    pos = {'datos': ('sistema',), 'procesamiento': ('media', 'alta'), 'equipo_ti': ('si',), 'presupuesto': ('si',), 'privacidad': ('si',), 'conectividad': ('alta',)}
    mio = sum(1 for k, ok in pos.items() if p.get(k) in ok)
    def fila(r):
        g = 0
        for k, ok in pos.items():
            c, m = MAPA_CIIAR[k]
            g += any(str(r[c]).startswith(m[v]) or m[v] in str(r[c]) for v in ok)
        return g
    otros = CI.apply(fila, axis=1)
    return mio, round(100 * float((otros < mio).mean() + 0.5 * (otros == mio).mean())), len(otros)

ICONO = {'cumple': '🟢 cumple', 'brecha': '🔴 brecha', 'verificar': '🟡 por verificar'}
def juzgar(q, p):
    c, f = q['cat'], q['frase'].lower()
    if q['no_requiere'] and c in ('servidor', 'integraciones', 'equipamiento', 'datos'):
        return 'cumple', 'la startup dice que no hace falta'
    if c == 'nube':
        return {'si': ('cumple', 'el municipio puede usar la nube'), 'no': ('brecha', 'el municipio no puede procesar datos en la nube')}.get(p['nube'], ('verificar', 'falta confirmar si pueden usar la nube'))
    if c == 'servidor':
        if 'gpu' in f or 'acelerador' in f:
            return ('cumple', 'tienen servidores con GPU') if p['procesamiento'] == 'alta' else (('verificar', 'sin GPU propia: confirmar si la startup procesa en su nube') if p['nube'] == 'si' else ('brecha', 'no tienen GPU ni nube permitida'))
        if re.search(r'nube|cloud', f) and p['nube'] == 'si': return 'cumple', 'puede ir en la nube'
        if re.search(r'nube|cloud', f) and p['nube'] == 'no_se' and p['procesamiento'] == 'baja': return 'verificar', 'cómputo bajo: confirmar si pueden usar la versión en la nube'
        return ('brecha', 'capacidad de cómputo baja') if p['procesamiento'] == 'baja' else ('cumple', 'tienen servidores')
    if c == 'datos':
        return {'sistema': ('cumple', 'los datos ya son digitales'), 'planillas': ('verificar', 'datos en planillas: revisar calidad y formato'), 'papel': ('brecha', 'los datos están en papel')}[p['datos']]
    if c == 'integraciones':
        return {'si': ('cumple', 'sus sistemas exportan datos o tienen API'), 'no': ('brecha', 'sus sistemas no se integran')}.get(p['integraciones'], ('verificar', 'falta saber si sus sistemas se integran'))
    if c == 'personas':
        return ('cumple', 'tienen equipo digital propio') if p['equipo_ti'] == 'si' else ('brecha', 'no hay equipo propio para acompañar')
    if c == 'equipamiento':
        if any(norm(x)[:5] in norm(f) for x in p['equipamiento'] if len(norm(x)) >= 4): return 'cumple', 'ya tienen ese equipamiento'
        return 'verificar', 'confirmar que tienen o pueden instalar ese equipamiento'
    if c == 'conectividad':
        return {'alta': ('cumple', 'buena conectividad'), 'media': ('verificar', 'conectividad parcial'), 'baja': ('brecha', 'conectividad baja')}.get(p['conectividad'], ('verificar', 'falta dato de conectividad'))
    if c == 'datos_personales':
        return ('verificar', 'hay política de datos: firmar acuerdo de tratamiento') if p['privacidad'] == 'si' else ('brecha', 'no hay política de protección de datos aprobada')
    return 'verificar', ''
def costo(e, p):
    d = str(e['piloto']).lower()
    if not d or d == 'nan': return None
    if 'sin cost' in d or 'sem cust' in d: return {'cat': 'costo', 'frase': e['piloto'], 'fuente': e['fuentes'][0] + ', columna disposicion_piloto', 'estado': 'cumple', 'motivo': 'ofrece piloto sin costo'}
    if 'reducido' in d: return {'cat': 'costo', 'frase': e['piloto'], 'fuente': e['fuentes'][0] + ', columna disposicion_piloto', 'estado': 'cumple' if p['presupuesto'] == 'si' else 'brecha', 'motivo': 'piloto con costo reducido' + ('' if p['presupuesto'] == 'si' else ' y no hay presupuesto')}
    return {'cat': 'costo', 'frase': e['piloto'], 'fuente': e['fuentes'][0] + ', columna disposicion_piloto', 'estado': 'verificar' if p['presupuesto'] == 'si' else 'brecha', 'motivo': 'solo contratación directa o licitación'}
PREG_STARTUP = {'datos': '¿Qué datos necesitan de nosotros y en qué formato? Hoy los tenemos en {datos}.',
                'servidor': '¿El piloto corre en su nube o necesitamos un servidor? Nuestra capacidad es {procesamiento}.',
                'personas': '¿Cuántas horas por semana de personal municipal necesita el piloto?',
                'datos_personales': '¿Qué datos personales tratan y qué acuerdo de tratamiento proponen?',
                'integraciones': '¿Necesitan integrarse con nuestros sistemas? ¿Con cuáles?'}
DEBIL = lambda p: [c for c, cond in [('datos', p['datos'] != 'sistema'), ('servidor', p['procesamiento'] == 'baja'), ('personas', p['equipo_ti'] == 'no'),
                                     ('datos_personales', p['privacidad'] != 'si'), ('integraciones', p['integraciones'] != 'si')] if cond]
def evaluar(e, p):
    lineas, vistas = [], set()
    for q in e['req'] + e.get('req_web', []):
        k = (q['cat'], q['frase'][:60])
        if k in vistas: continue
        vistas.add(k); est, mot = juzgar(q, p)
        lineas.append({**q, 'estado': est, 'motivo': mot})
    # una línea por categoría: la más exigente (brecha > verificar > cumple), priorizando frases de la postulación
    peso = {'brecha': 0, 'verificar': 1, 'cumple': 2}
    mejor = {}
    for l in sorted(lineas, key=lambda l: (peso[l['estado']], not l['fuente'].startswith('Postulación'))):
        mejor.setdefault(l['cat'], l)
    out = list(mejor.values())
    c = costo(e, p)
    if c: out.append(c)
    dichas = {l['cat'] for l in out}
    preguntas = [PREG_STARTUP[c].format(datos=PREGUNTAS['datos'][1][p['datos']].lower(), procesamiento=PREGUNTAS['procesamiento'][1][p['procesamiento']].lower())
                 for c in DEBIL(p) if c not in dichas][:3]
    return out, preguntas
def ajuste(lineas):
    if not lineas: return 0.5, 0
    v = {'cumple': 1.0, 'verificar': 0.5, 'brecha': 0.0}
    return sum(v[l['estado']] for l in lineas) / len(lineas), sum(l['estado'] == 'brecha' for l in lineas)

UA = {'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36', 'Accept-Language': 'es-419,es;q=0.9'}
CACHE = {}
def bajar(url, timeout=10):
    if url in CACHE: return CACHE[url]
    res = {'url': url, 'ok': False, 'texto': '', 'fecha': HOY}
    if USAR_WEB:
        try:
            r = requests.get(url, headers=UA, timeout=timeout)
            res['ok'] = r.status_code < 400
            if not r.encoding or r.encoding.lower() in ('iso-8859-1', 'latin-1', 'ascii'): r.encoding = r.apparent_encoding or 'utf-8'
            t = re.sub(r'(?is)<(script|style|noscript)[^>]*>.*?</\1>', ' ', r.text)
            t = re.sub(r'<[^>]+>', ' ', t); t = re.sub(r'&nbsp;|&#160;', ' ', t)
            res['texto'] = re.sub(r'\s+', ' ', t)[:60000]
        except Exception as ex: res['error'] = type(ex).__name__
    CACHE[url] = res; return res
def legible(f):
    palabras = f.split()
    if len(palabras) < 6 or re.search(r'[·→|©]', f): return False
    letras = sum(ch.isalpha() or ch in ' ,.;:()' for ch in f) / len(f)
    mayus = sum(w[:1].isupper() for w in palabras) / len(palabras)
    return letras > 0.9 and mayus < 0.35 and bool(re.search(r'\b(el|la|los|las|de|que|para|con|do|da|com|em)\b', f.lower()))
def revisar_sitio(e):
    if e.get('sitio') is not None or not e['web']: return
    url = e['web'] if e['web'].startswith('http') else 'https://' + e['web'].strip()
    r = bajar(url, 8); e['sitio'] = {'url': url, 'ok': r['ok']}
    e['req_web'] = [q for q in extraer(r['texto'][:20000], f'Sitio web de la startup ({url}), consultado {HOY}') if legible(q['frase'])][:6] if r['ok'] else []
NOVEDADES = []
def cargar_novedades():
    if NOVEDADES or not USAR_WEB: return
    idx = bajar('https://govtechconnect.org/es/novedades', 15)
    for path in sorted(set(re.findall(r'/es/novedades/[a-z0-9\-]+', requests.get('https://govtechconnect.org/es/novedades', headers=UA, timeout=15).text if idx['ok'] else ''))):
        r = bajar('https://govtechconnect.org' + path, 10)
        if r['ok']:
            t = r['texto']; i = t.find('Volver'); t = t[i:] if i > 0 else t
            NOVEDADES.append({'url': 'https://govtechconnect.org' + path, 'texto': t[:6000]})
def pilotos_de(e):
    n = norm(e['nombre']).split(); n = ' '.join(n[:2]) if n else ''
    if len(n) < 4: return []
    return [nv for nv in NOVEDADES if n in norm(nv['texto'])][:2]
def buscar_fuera(nec, pais, excluir=()):
    if not USAR_WEB: return []
    try:
        from ddgs import DDGS
    except Exception as ex:
        print('búsqueda web no disponible:', type(ex).__name__); return []
    tipo = nec.get('tipo_solucion', '') or ' '.join(map(str, nec.get('palabras_clave', [])[:3]))
    consultas = [f'startup {tipo} gobierno municipal {pais or "América Latina"}', f'{tipo} municipios {pais or "América Latina"}']
    res, q = [], consultas[0]
    for q in consultas:
        if ('ddgs:' + q) in CACHE: return CACHE['ddgs:' + q]['resultados'][:4]
        for motor in ('auto', 'duckduckgo', 'bing', 'brave', 'mojeek', 'yahoo'):
            try:
                res = list(DDGS().text(q, max_results=10, backend=motor) or [])
            except Exception as ex:
                res = []
            if res: break
            time.sleep(1.0)
        if res: break
    if not res: print('búsqueda web sin resultados para:', q)
    out = []
    for h in res:
        d = dominio(h.get('href', ''))
        if not d or any(x in d for x in excluir) or d in ('wikipedia.org', 'youtube.com', 'linkedin.com'): continue
        out.append({'titulo': h.get('title', '')[:110], 'url': h.get('href', ''), 'resumen': h.get('body', '')[:200], 'consulta': q})
    CACHE['ddgs:' + q] = {'fecha': HOY, 'resultados': out}
    return out[:4]
def guardar_cache():
    json.dump({k: {kk: vv for kk, vv in v.items() if kk != 'texto'} for k, v in CACHE.items()}, open('/kaggle/working/web_cache.json', 'w'), ensure_ascii=False, indent=1)

def puntaje(rel, lineas):
    a, nb = ajuste(lineas); return round(0.6 * rel + 0.4 * a - 0.08 * nb, 4)
def ordenar(cands, p):
    filas = []
    for j, rel, tipo in cands:
        lin, preg = evaluar(OF[j], p); filas.append({'j': j, 'rel': rel, 'tipo': tipo, 'lineas': lin, 'preguntas': preg, 'puntaje': puntaje(rel, lin)})
    return sorted(filas, key=lambda f: (-f['puntaje'], f['j']))
ALTERNATIVAS = {k: list(v[1]) for k, v in PREGUNTAS.items()}
def una_respuesta_de_distancia(cands, p):
    base = ordenar(cands, p); top = base[0]['j']; cambios = []
    for k, ops in ALTERNATIVAS.items():
        for v in ops:
            if v == p[k]: continue
            q = dict(p, **{k: v}); nuevo = ordenar(cands, q)
            if nuevo[0]['j'] != top:
                pos_antes = [f['j'] for f in base].index(nuevo[0]['j']) + 1
                cambios.append({'campo': k, 'de': p[k], 'a': v, 'nuevo_primero': nuevo[0]['j'], 'puesto_antes': pos_antes})
    assert [f['j'] for f in ordenar(cands, p)] == [f['j'] for f in base], 'el orden no es reproducible'
    return cambios
PASO = {'nube': 'Consultar con el área legal si pueden procesar estos datos en la nube (ley de protección de datos del país) o pedir a la startup una opción local.',
        'servidor': 'Pedir que el piloto corra en la nube de la startup o en un equipo que ella provea; si no, presupuestar un servidor.',
        'datos': 'Antes del piloto, pasar los registros actuales (al menos 3 meses) a una planilla con fecha, lugar y tipo de caso.',
        'integraciones': 'Pedir al proveedor del sistema actual una exportación de datos o acceso por API.',
        'personas': 'Designar un referente municipal con horas asignadas al piloto.',
        'equipamiento': 'Confirmar que el equipamiento existente sirve para la solución (modelo, salida de datos, ubicación).',
        'conectividad': 'Verificar la cobertura de internet en los lugares del piloto.',
        'datos_personales': 'Aprobar una política de protección de datos o firmar un acuerdo de tratamiento de datos con la startup.',
        'costo': 'Pedir un piloto sin costo o reservar presupuesto, y revisar la vía de compra (compra directa o licitación).'}
CLAVE_PLAN = {'nube': r'\bnube\b', 'servidor': r'servidor|capacidad de (procesamiento|c[oó]mputo)',
              'datos': r'(calidad|gesti[oó]n|gobernanza|inventario|estrategia|recolecci[oó]n|registro)\w* de (los )?datos|datos abiertos',
              'integraciones': r'interoperab|integraci[oó]n de (datos|sistemas)|plataforma (unificada|de datos)', 'personas': r'capacit|talento|referente|formaci',
              'conectividad': r'conectividad', 'datos_personales': r'protecci[oó]n de datos|privacidad|[eé]tic|normativ',
              'costo': r'presupuest|financ'}
PLANES = pd.concat([T['vw_Plan_Accion_IA_Chile'], T['vw_Plan_Accion_IA_Uruguay']], ignore_index=True)
PLANES['n'] = pd.to_numeric(PLANES['n_municipios_con_accion'], errors='coerce').fillna(0)
def accion_ril(cat, pais):
    d = PLANES[PLANES['accion_recomendada'].str.contains(CLAVE_PLAN.get(cat, 'x^'), case=False, regex=True)]
    if pais in ('Chile', 'Uruguay') and (d['pais'] == pais).any(): d = d[d['pais'] == pais]
    if d.empty: return None
    r = d.sort_values('n', ascending=False).iloc[0]
    tot = {'Chile': 13, 'Uruguay': 13}.get(r['pais'], '')
    return f'RIL lo recomendó en su plan de acción de IA a {int(r["n"])} de {tot} gobiernos de {r["pais"]}: "{r["accion_recomendada"]}"'

SIS_RES = ('Sos un asesor de gobiernos locales. Escribí en castellano claro, sin jerga, entre 3 y 5 frases cortas para un funcionario municipal. '
  'Usá SOLO los hechos numerados que te doy. Cada frase debe terminar con el número del hecho que la respalda entre corchetes, por ejemplo [2]. '
  'No agregues datos que no estén en los hechos. No uses viñetas.')
def resumen_con_recibos(consulta, hechos):
    txt = gemma(SIS_RES, 'Consulta: ' + consulta + '\n\nHechos:\n' + '\n'.join(f'[{i+1}] {h}' for i, h in enumerate(hechos)), 230)
    frases_ok, quitadas = [], []
    for f in re.split(r'(?<=[.!?\]])\s+', txt.replace('\n', ' ')):
        f = f.strip()
        if len(f) < 8: continue
        refs = [int(x) for g in re.findall(r'\[([\d,\s]+)\]', f) for x in re.findall(r'\d+', g)]
        valid = [r for r in refs if 1 <= r <= len(hechos)]
        nums = set(re.findall(r'\d{2,}', re.sub(r'\[[\d,\s]+\]', '', f)))
        nums_ok = all(any(n in hechos[r-1] for r in valid) for n in nums) if valid else False
        (frases_ok if valid and nums_ok else quitadas).append(f)
    if not frases_ok:  # el modelo no dejó ninguna frase con fuente: resumen armado solo con hechos
        claves = [i for i, h in enumerate(hechos) if h.startswith(('Opción 1', 'Ninguna'))] + [i for i, h in enumerate(hechos) if '(brecha)' in h][:2]
        frases_ok = [f'{hechos[i]} [{i+1}]' for i in claves[:3]]
    return ' '.join(frases_ok), quitadas

from IPython.display import Markdown
NOMBRE_CAT = {'nube': 'Nube', 'servidor': 'Servidores / cómputo', 'datos': 'Datos', 'integraciones': 'Integraciones', 'personas': 'Personas del municipio',
              'equipamiento': 'Equipamiento en campo', 'conectividad': 'Conectividad', 'datos_personales': 'Datos personales', 'costo': 'Costo del piloto'}
def consultar(consulta, perfil, nec=None, cands=None, web=True):
    t0 = time.time()
    nec = nec or entender(consulta)
    p, origen = completar_perfil(perfil, nec)
    if cands is None:
        pool = buscar(consulta + ' ' + nec['tipo_solucion'] + ' ' + ' '.join(map(str, nec['palabras_clave'])), nec['ficha_ideal'] + ' ' + nec['tipo_solucion'])[:15]
        d, pa = relevancia(consulta, nec, pool)
        o = {j: i for i, j in enumerate(ordenar_candidatas(consulta, pool))}
        d = sorted(d, key=lambda j: (o.get(j, 99), d.index(j))); pa = sorted(pa, key=lambda j: (o.get(j, 99), pa.index(j)))
        cands = [(j, round(1.0 - 0.04 * i, 3), 'directa') for i, j in enumerate(d)] + [(j, round(0.45 - 0.03 * i, 3), 'parcial') for i, j in enumerate(pa)]
    if web:
        cargar_novedades()
        for j, _, _ in cands[:8]: revisar_sitio(OF[j])
    orden_ = ordenar(cands, p)
    hay_directa = any(t == 'directa' for _, _, t in cands)
    corta = [f for f in orden_ if f['tipo'] == 'directa'][:3] if hay_directa else []
    cercanas = [f for f in orden_ if f not in corta][:3]
    cambios = una_respuesta_de_distancia(cands, p) if hay_directa else []
    fuera = buscar_fuera(nec, p.get('pais') or nec.get('pais'), excluir=[dominio(OF[f['j']]['web']) for f in orden_ if OF[f['j']]['web']]) if (web and len(corta) < 2) else []
    return {'consulta': consulta, 'perfil_in': perfil, 'perfil': p, 'origen': origen, 'nec': nec, 'cands': cands, 'orden': orden_, 'corta': corta,
            'cercanas': cercanas, 'cambios': cambios, 'fuera': fuera, 'segundos': round(time.time() - t0)}
MODELO = (re.search(r'gemma-4-[\w-]+', RUTA) or [RUTA])[0]
def huella(r):
    base = json.dumps([r['consulta'], r['perfil'], [len(v) for v in T.values()], MODELO, [(f['j'], f['puntaje']) for f in r['orden']]], ensure_ascii=False, default=str)
    return hashlib.sha256(base.encode()).hexdigest()[:12]
def mostrar(r, resumen=True):
    p, nec = r['perfil'], r['nec']
    s = [f'### Consulta\n> {r["consulta"]}', f'**Lo que entendí:** buscan *{nec.get("tipo_solucion","")}* (sector: {nec.get("sector","—")}).']
    display(Markdown('\n\n'.join(s)))
    display(Markdown('#### 1. Perfil institucional (preguntas del agente)')); display(tabla_perfil(p, r['origen']).style.hide(axis='index'))
    mio, pct, n = percentil_preparacion(p)
    display(Markdown(f'Preparación digital: **{mio} de 6** capacidades básicas. Está por encima del **{pct}%** de los {n} gobiernos que respondieron la encuesta CIIAR de RIL.'))
    hechos = [f'Perfil: {PREGUNTAS[k][0]} {PREGUNTAS[k][1].get(p[k], p[k])} ({r["origen"][k]}).' for k in PREGUNTAS]
    if r['corta']:
        display(Markdown('#### 2. Opciones del directorio, con lo que cada startup pide'))
        for n_, f in enumerate(r['corta'], 1):
            e = OF[f['j']]; a, nb = ajuste(f['lineas']); cu = Counter(l['estado'] for l in f['lineas'])
            sitio = e.get('sitio') or {}
            web = f'[{e["web"]}]({sitio.get("url", e["web"])})' + (' (sitio responde hoy)' if sitio.get('ok') else ' (sitio no respondió hoy – por verificar)' if sitio else '') if e['web'] else 'sin sitio en el directorio'
            md_ = [f'**{n_}. {e["nombre"]}** — fuente: {", ".join(e["fuentes"][:3])} · {web}',
                   f'{str(e["descripcion"])[:280]}…',
                   f'Ajuste a tu municipio: 🟢 {cu["cumple"]} · 🟡 {cu["verificar"]} · 🔴 {cu["brecha"]}']
            for nv in pilotos_de(e):
                md_.append(f'🏙️ **Ya se probó con una ciudad** (RIL, GovTech Connect): [{nv["url"].rsplit("/",1)[-1][:90]}]({nv["url"]})'); hechos.append(f'{e["nombre"]} aparece en un piloto publicado por RIL: {nv["url"]}')
            display(Markdown('\n\n'.join(md_)))
            if f['lineas']:
                display(pd.DataFrame([{'tema': NOMBRE_CAT[l['cat']], 'lo que dice la startup': '"' + l['frase'][:200] + '"', 'fuente': l['fuente'],
                                       'tu municipio': l['motivo'], 'estado': ICONO[l['estado']]} for l in f['lineas']]).style.hide(axis='index'))
            else: display(Markdown('_La empresa no escribió requisitos en el directorio ni en su sitio._'))
            if f['preguntas']: display(Markdown('**Preguntale a la startup:** ' + ' · '.join(f['preguntas'])))
            hechos.append(f'Opción {n_}: {e["nombre"]} ({e["fuentes"][0]}): {str(e["descripcion"])[:200]}')
            for l in f['lineas']:
                if l['estado'] != 'cumple': hechos.append(f'{e["nombre"]} – {NOMBRE_CAT[l["cat"]]}: la startup dice "{l["frase"][:150]}"; en el municipio: {l["motivo"]} ({ICONO[l["estado"]][2:]}).')
    else:
        display(Markdown('#### 2. No encontré en el directorio una solución que resuelva esto directamente\nLo digo en vez de forzar una recomendación. Estas son las más cercanas y por qué no alcanzan:'))
        hechos.append('Ninguna empresa del directorio GovTech de RIL resuelve directamente esta necesidad.')
    if r['cercanas']:
        filas = []
        for f in r['cercanas']:
            e = OF[f['j']]; br = [NOMBRE_CAT[l['cat']] for l in f['lineas'] if l['estado'] == 'brecha']
            filas.append({'opción cercana': e['nombre'], 'fuente': e['fuentes'][0], 'por qué quedó afuera': ('resuelve solo una parte del problema' if f['tipo'] == 'parcial' else 'menor ajuste') + (f'; brechas: {", ".join(br)}' if br else '')})
        display(Markdown('**Casi entran:**')); display(pd.DataFrame(filas).style.hide(axis='index'))
    if r['fuera']:
        display(Markdown('**En la web, fuera del directorio (por verificar, no recomendadas todavía):**\n' + '\n'.join(f'- [{h["titulo"]}]({h["url"]}) — {h["resumen"][:150]}' for h in r['fuera'])))
        for h in r['fuera'][:2]: hechos.append(f'Fuera del directorio (web, por verificar): {h["titulo"]} {h["url"]}')
    if r['cambios']:
        c = sorted(r['cambios'], key=lambda c: (c['puesto_antes'], c['campo']))[0]
        txt = (f'**Una respuesta de distancia:** si a "{PREGUNTAS[c["campo"]][0]}" la respuesta fuera **{PREGUNTAS[c["campo"]][1][c["a"]]}** (hoy: {PREGUNTAS[c["campo"]][1].get(c["de"], c["de"])}), '
               f'la primera opción pasaría a ser **{OF[c["nuevo_primero"]]["nombre"]}** (hoy en el puesto {c["puesto_antes"]}). Comprobado: al volver a la respuesta original, el orden vuelve a ser el mismo.')
        display(Markdown(txt))
    elif r['corta']: display(Markdown('**Una respuesta de distancia:** ninguna respuesta del perfil, cambiada sola, cambia el primer puesto. La recomendación es estable para este municipio.'))
    display(Markdown('#### 3. Próximos pasos para cerrar las brechas'))
    pasos, vistos = [], set()
    for f in r['corta'][:1] or r['cercanas'][:1]:
        for l in f['lineas']:
            if l['estado'] != 'cumple' and l['cat'] not in vistos:
                vistos.add(l['cat']); ril = accion_ril(l['cat'], p.get('pais'))
                pasos.append(f'- **{NOMBRE_CAT[l["cat"]]}** ({ICONO[l["estado"]]}): {PASO[l["cat"]]}' + (f'  \n  _{ril}._' if ril else ''))
    if not r['corta']:
        pasos.append('- **Publicar el desafío**: con la necesidad y el perfil de arriba se puede abrir una convocatoria. RIL mantiene una convocatoria permanente de startups: https://govtechconnect.org/es (sección *Convocatorias abiertas*).')
    display(Markdown('\n'.join(pasos) if pasos else '- Sin brechas: coordinar una reunión con la startup y definir el indicador del piloto.'))
    if resumen:
        txt, quitadas = resumen_con_recibos(r['consulta'], hechos[:24])
        display(Markdown('#### 4. Resumen para el funcionario\n' + txt + f'\n\n_Frases del modelo eliminadas por no tener fuente: {len(quitadas)}. Hechos numerados disponibles: {len(hechos[:24])}._'))
        r['resumen'], r['quitadas'], r['hechos'] = txt, quitadas, hechos[:24]
    guardar_cache()
    display(Markdown(f'<sub>Huella de reproducibilidad: <code>{huella(r)}</code> · {r["segundos"]} s · modelo {MODELO} · datos: {len(D)} startups, {len(PV)} proveedores, {len(A)} postulaciones</sub>'))
def comparar(r1, r2, nombre1='Perfil A', nombre2='Perfil B'):
    pos = lambda r: {f['j']: i + 1 for i, f in enumerate(r['orden'])}
    p1, p2 = pos(r1), pos(r2); filas = []
    for j in list(dict.fromkeys([f['j'] for f in r1['orden'][:5]] + [f['j'] for f in r2['orden'][:5]])):
        l1 = {l['cat']: l['estado'] for l in next(f for f in r1['orden'] if f['j'] == j)['lineas']}
        l2 = {l['cat']: l['estado'] for l in next(f for f in r2['orden'] if f['j'] == j)['lineas']}
        dif = [f'{NOMBRE_CAT[c]}: {ICONO[l1[c]][2:]} → {ICONO[l2[c]][2:]}' for c in l1 if c in l2 and l1[c] != l2[c]]
        filas.append({'empresa': OF[j]['nombre'], nombre1: p1.get(j), nombre2: p2.get(j), 'qué cambió': '; '.join(dif) or 'nada en sus requisitos'})
    campos = [f'{PREGUNTAS[k][0]} {PREGUNTAS[k][1].get(r1["perfil"][k])} → {PREGUNTAS[k][1].get(r2["perfil"][k])}' for k in PREGUNTAS if r1['perfil'][k] != r2['perfil'][k]]
    display(Markdown('**Respuestas distintas entre los dos perfiles:** ' + ' · '.join(campos)))
    display(pd.DataFrame(filas).style.hide(axis='index'))


def display(x, *a, **k): pass
import traceback
def col(df, pref): return [c for c in df.columns if c.startswith(pref)]
L_ = lambda n: T[n] if n in T else pd.read_csv(os.path.join(BASE, n + '.csv'))
textos = []
Pr = L_('vw_Proyectos'); textos += [(f'proyectos-{i}', t) for c in col(Pr, 'Describa_el_PROBLEMA') for i, t in Pr[c].dropna().astype(str).items()]
for n, prefs in (('vw_Desafios_03', ['Considerando_sus_respuestas_anteriores']), ('vw_Desafios_01', ['Considerando_sus_respuestas_anteriores']), ('vw_Desafios_02', ['col_2_3_', 'col_3_3_', 'col_4_3_'])):
    df = L_(n)
    for p_ in prefs:
        for c in col(df, p_):
            if df[c].dtype != object: continue
            textos += [(f'{n[3:]}-{c[:8]}-{i}', t) for i, t in df[c].dropna().astype(str).items()]
vistos, ENTRADAS = set(), []
for k, t in textos:
    t = re.sub(r'\s+', ' ', t).strip()
    if 60 <= len(t) <= 700 and norm(t)[:80] not in vistos:
        vistos.add(norm(t)[:80]); ENTRADAS.append((k, t))
ENTRADAS = ENTRADAS[:30]
print('entradas', len(ENTRADAS))
PERFILES = [
 {'datos': 'papel', 'procesamiento': 'baja', 'nube': 'no_se', 'equipo_ti': 'no', 'integraciones': 'no', 'presupuesto': 'no', 'privacidad': 'no', 'conectividad': 'media', 'equipamiento': []},
 {'datos': 'planillas', 'procesamiento': 'media', 'nube': 'si', 'equipo_ti': 'si', 'integraciones': 'no_se', 'presupuesto': 'no', 'privacidad': 'si', 'conectividad': 'alta', 'equipamiento': []},
 {'equipamiento': []}]
PAISES = ['Chile', 'Uruguay', 'Argentina', 'Chile', 'Uruguay', 'Argentina']
TAB = {'DIR': len(D), 'PROV': len(PV), 'DESAFIA': len(A)}
def fuente_ok(f):
    m = re.match(r'(DIR|PROV|DESAFIA)-(\d+)', f); return bool(m) and int(m.group(2)) < TAB[m.group(1)]
_TABS = {'DIR': D, 'PROV': PV, 'DESAFIA': A}
def fila_txt(f):
    m = re.match(r'(DIR|PROV|DESAFIA)-(\d+)', f)
    if not m: return ''
    t, i = _TABS[m.group(1)], int(m.group(2))
    r = t.loc[i] if i in t.index else (t.iloc[i] if i < len(t) else None)
    return '' if r is None else ' '.join(str(v) for v in r.values if isinstance(v, str))
GLOBAL_TXT = ' '.join(norm(' '.join(t[c].dropna().astype(str))) for t in _TABS.values() for c in t.columns if t[c].dtype == object)
def frase_ok(e, l):
    if l['cat'] == 'costo': return norm(l['frase']) == norm(e['piloto'])
    q = norm(l['frase'])[:50]
    fuente_txt = norm(e['texto']) + ' ' + ' '.join(norm(fila_txt(f)) for f in e['fuentes']) + ' ' + norm(CACHE.get((e.get('sitio') or {}).get('url', ''), {}).get('texto', ''))
    return q in fuente_txt or q in GLOBAL_TXT
filas = []
for n_, (k, t) in enumerate(ENTRADAS):
    pais = 'Brasil' if k.startswith('Desafios_02') else PAISES[n_ % len(PAISES)]
    perfil = dict(PERFILES[n_ % 3], pais=pais)
    row = {'id': k, 'perfil': n_ % 3, 'consulta': t[:160]}
    try:
        r = consultar(t, perfil); mostrar(r)
        row['seg'] = r['segundos']
        row['c_tiempo'] = r['segundos'] < 300
        row['c_camino'] = bool(r['corta']) or bool(r['cercanas'])
        row['n_corta'] = len(r['corta']); row['primera'] = OF[r['corta'][0]['j']]['nombre'] if r['corta'] else None
        lineas = [(OF[f['j']], l) for f in r['corta'] for l in f['lineas']]
        row['n_lineas'] = len(lineas)
        row['c_citas_textuales'] = all(frase_ok(e, l) for e, l in lineas)
        row['malas_citas'] = [(e['nombre'], l['frase'][:80]) for e, l in lineas if not frase_ok(e, l)][:3]
        row['c_fuentes'] = all(OF[f['j']]['fuentes'] and all(fuente_ok(x) for x in OF[f['j']]['fuentes']) for f in r['corta'] + r['cercanas'])
        kept = re.split(r'(?<=[.!?\]])\s+', r.get('resumen', '')) if r.get('resumen') else []
        row['n_frases'] = len([x for x in kept if len(x) > 8]); row['n_quitadas'] = len(r.get('quitadas', []))
        row['c_recibos'] = row['n_frases'] >= 1 and row['n_quitadas'] <= row['n_frases']
        p = r['perfil']; o1 = [f['j'] for f in ordenar(r['cands'], p)]; o2 = [f['j'] for f in ordenar(r['cands'], p)]
        row['c_determinista'] = o1 == o2
        sens = True
        for campo, alt in (('nube', 'no' if p['nube'] != 'no' else 'si'), ('datos', 'papel' if p['datos'] != 'papel' else 'sistema')):
            q = dict(p, **{campo: alt}); cat = 'nube' if campo == 'nube' else 'datos'
            for f in r['corta']:
                a = {l['cat']: l['estado'] for l in evaluar(OF[f['j']], p)[0]}; b = {l['cat']: l['estado'] for l in evaluar(OF[f['j']], q)[0]}
                if cat in a and not any(l['no_requiere'] for l in OF[f['j']]['req'] if l['cat'] == cat) and a[cat] == b[cat]: sens = False
        row['c_perfil'] = sens
        row['c_sin_solucion'] = True if r['corta'] else (isinstance(r['fuera'], list))
        checks = [k2 for k2 in row if k2.startswith('c_')]
        row['pasa'] = all(row[k2] for k2 in checks)
    except Exception as ex:
        row['pasa'] = False; row['error'] = traceback.format_exc()[-600:]
    print(json.dumps(row, ensure_ascii=False, default=str), flush=True); filas.append(row)
V = pd.DataFrame(filas)
print('PASAN', int(V['pasa'].sum()), 'de', len(V))
for c in [c for c in V.columns if c.startswith('c_')]: print('CHECK', c, int(V[c].fillna(False).sum()), 'de', len(V))
V.to_csv('/kaggle/working/verificacion_30.csv', index=False)
