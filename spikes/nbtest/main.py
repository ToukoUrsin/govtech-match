
import builtins
try:
    from IPython.display import display, Markdown
except Exception: pass
import subprocess, sys
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'rank_bm25', 'ddgs'], check=False)
import os, re, json, glob, time, hashlib, unicodedata, datetime, warnings
from collections import Counter, defaultdict
import numpy as np, pandas as pd, requests, torch
from rank_bm25 import BM25Okapi
warnings.filterwarnings('ignore')
pd.set_option('display.max_colwidth', 140); pd.set_option('display.width', 200)
USAR_WEB = True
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


RUTA = '/stub/gemma-4-12b-it'
def gemma(sistema, usuario, max_tokens=250):
    if sistema.startswith('Sos analista'):
        w = [x for x in re.findall(r'[a-záéíóúñ]{5,}', usuario.lower())][:6]
        return json.dumps({'sector': 'Seguridad urbana', 'tipo_solucion': ' '.join(w[:3]), 'palabras_clave': w, 'ficha_ideal': usuario[:200], 'datos_actuales': None, 'equipamiento': [], 'pais': None})
    if sistema.startswith('Evaluás'):
        return '{"directas": [0, 1, 2, 3], "parciales": [4, 5]}' if 'cementerio' not in usuario else '{"directas": [], "parciales": [0, 1]}'
    return 'La primera opción es una empresa del directorio [10]. El perfil dice que no tienen GPU 208 [1]. Frase sin fuente.'
def json_de(t):
    m = re.search(r'\{.*\}', t, re.S)
    try: return json.loads(m.group(0)) if m else {}
    except Exception: return {}
print('STUB model')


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
  '"sector" (uno de: ' + '; '.join(SECTORES) + '), "tipo_solucion" (frase corta, como la nombraría una empresa), '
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
        filas.append({'pregunta del agente': preg, 'respuesta': ops.get(p[k], p[k]), 'origen': origen[k],
                      'gobiernos CIIAR con la misma respuesta': f'{pr[0]} de {pr[1]}' if pr else '—'})
    filas.append({'pregunta del agente': '¿Qué equipamiento tienen ya para esto?', 'respuesta': ', '.join(p['equipamiento']) or 'ninguno mencionado', 'origen': 'consulta / funcionario', 'gobiernos CIIAR con la misma respuesta': '—'})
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
            t = re.sub(r'(?is)<(script|style|noscript)[^>]*>.*?</\1>', ' ', r.text)
            t = re.sub(r'<[^>]+>', ' ', t); t = re.sub(r'&nbsp;|&#160;', ' ', t)
            res['texto'] = re.sub(r'\s+', ' ', t)[:60000]
        except Exception as ex: res['error'] = type(ex).__name__
    CACHE[url] = res; return res
def revisar_sitio(e):
    if e.get('sitio') is not None or not e['web']: return
    url = e['web'] if e['web'].startswith('http') else 'https://' + e['web'].strip()
    r = bajar(url, 8); e['sitio'] = {'url': url, 'ok': r['ok']}
    e['req_web'] = extraer(r['texto'][:20000], f'Sitio web de la startup ({url}), consultado {HOY}')[:6] if r['ok'] else []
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
        q = f'startup {nec.get("tipo_solucion","")} gobierno municipal {pais or "América Latina"}'
        res = DDGS().text(q, max_results=10)
    except Exception as ex:
        print('búsqueda web no disponible:', type(ex).__name__); return []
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
CLAVE_PLAN = {'nube': r'infraestructura|nube|c[oó]mputo|tecnol', 'servidor': r'infraestructura|servidor|c[oó]mputo|tecnol', 'datos': r'dato',
              'integraciones': r'interoperab|integra|sistema', 'personas': r'capacit|equipo|talento|referente|formaci',
              'conectividad': r'conectividad|infraestructura', 'datos_personales': r'protecci[oó]n de datos|privacidad|[eé]tic|normativ',
              'costo': r'presupuest', 'equipamiento': r'infraestructura|tecnol'}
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
        refs = [int(x) for x in re.findall(r'\[(\d+)\]', f)]
        valid = [r for r in refs if 1 <= r <= len(hechos)]
        nums = set(re.findall(r'\d{2,}', re.sub(r'\[\d+\]', '', f)))
        nums_ok = all(any(n in hechos[r-1] for r in valid) for n in nums) if valid else False
        (frases_ok if valid and nums_ok else quitadas).append(f)
    return ' '.join(frases_ok), quitadas

from IPython.display import display, Markdown
import IPython.display as _d
def display(x):
    try: print(x.data if hasattr(x,'data') else (x.data if hasattr(x,'data') else x.to_string() if hasattr(x,'to_string') else x))
    except Exception: print(x)

NOMBRE_CAT = {'nube': 'Nube', 'servidor': 'Servidores / cómputo', 'datos': 'Datos', 'integraciones': 'Integraciones', 'personas': 'Personas del municipio',
              'equipamiento': 'Equipamiento en campo', 'conectividad': 'Conectividad', 'datos_personales': 'Datos personales', 'costo': 'Costo del piloto'}
def consultar(consulta, perfil, nec=None, cands=None, web=True):
    t0 = time.time()
    nec = nec or entender(consulta)
    p, origen = completar_perfil(perfil, nec)
    if cands is None:
        pool = buscar(consulta + ' ' + nec['tipo_solucion'] + ' ' + ' '.join(map(str, nec['palabras_clave'])), nec['ficha_ideal'] + ' ' + nec['tipo_solucion'])[:15]
        d, pa = relevancia(consulta, nec, pool)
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
def huella(r):
    base = json.dumps([r['consulta'], r['perfil'], [len(v) for v in T.values()], os.path.basename(RUTA), [(f['j'], f['puntaje']) for f in r['orden']]], ensure_ascii=False, default=str)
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
    display(Markdown(f'<sub>Huella de reproducibilidad: <code>{huella(r)}</code> · {r["segundos"]} s · modelo {os.path.basename(RUTA)} · datos: {len(D)} startups, {len(PV)} proveedores, {len(A)} postulaciones</sub>'))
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

subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'pypdf'], check=False)
from pypdf import PdfReader
PDF = glob.glob('/kaggle/input/**/*Examples*Cases*.pdf', recursive=True)[0]
texto_pdf = re.sub(r'\s+', ' ', ' '.join(pg.extract_text() or '' for pg in PdfReader(PDF).pages))
CASOS_RIL = re.findall(r'Query from the municipal official “([^”]+)”', texto_pdf)
print(len(CASOS_RIL), 'consultas leídas del PDF de RIL'); [print('-', c) for c in CASOS_RIL]

perfil_A = {'pais': 'Chile', 'datos': 'sistema', 'procesamiento': 'baja', 'nube': 'no_se', 'equipo_ti': 'si', 'integraciones': 'no_se',
            'presupuesto': 'no', 'privacidad': 'si', 'conectividad': 'alta', 'equipamiento': ['cámaras de videovigilancia (208)']}
r1 = consultar(CASOS_RIL[0], perfil_A)
mostrar(r1)

perfil_B = dict(perfil_A, procesamiento='alta', nube='si', integraciones='si', presupuesto='si')
r2 = consultar(CASOS_RIL[0], perfil_B, nec=r1['nec'], cands=r1['cands'])
mostrar(r2)
comparar(r1, r2, 'puesto con perfil A', 'puesto con perfil B')

r3 = consultar('El cementerio municipal se maneja con libros de hace 50 años: no sabemos qué parcelas están libres, cuándo vencen las concesiones ni quién pagó. Los vecinos hacen fila para cada trámite.',
               {'pais': 'Uruguay', 'datos': 'papel', 'procesamiento': 'baja', 'nube': 'si', 'equipo_ti': 'no', 'integraciones': 'no', 'presupuesto': 'no', 'privacidad': 'no_se', 'conectividad': 'media', 'equipamiento': []})
mostrar(r3)

r4 = consultar(CASOS_RIL[1], {'pais': 'Uruguay', 'datos': 'papel', 'procesamiento': 'baja', 'nube': 'si', 'equipo_ti': 'no', 'integraciones': 'no', 'presupuesto': 'no', 'privacidad': 'si', 'conectividad': 'media', 'equipamiento': ['camiones recolectores']})
mostrar(r4)

r5 = consultar(CASOS_RIL[2], {'pais': 'Argentina', 'datos': 'planillas', 'procesamiento': 'media', 'nube': 'si', 'equipo_ti': 'si', 'integraciones': 'si', 'presupuesto': 'si', 'privacidad': 'si', 'conectividad': 'alta', 'equipamiento': ['vehículos municipales']})
mostrar(r5)

EVALUAR = True
CASOS_ALL=None
CASOS = [{"id":"temuco","ciudad":"Temuco","pais":"Chile","startup":"Sumato-id","consulta":"En el centro de la ciudad la central de cámaras trabaja de forma reactiva: los operadores anotan los incidentes a mano en un libro, sin hora exacta ni cámara identificada. Queremos pasar de reaccionar a prevenir incivilidades en el espacio público.","fuente":"https://govtechconnect.org/en/novedades/cameras-that-alert-sooner-temuco-tests-ai-incident-detection-with-sumato-id-as-part-of-ciiar-chile-within-govtech-connect"},
 {"id":"maipu","ciudad":"Maipú","pais":"Chile","startup":"ResIT","consulta":"El pago a proveedores depende de expedientes en papel y de cuatro sistemas distintos; cada factura pasa por varias unidades y no sabemos en qué etapa está. Nos cuesta cumplir la ley de pago a 30 días.","fuente":"https://govtechconnect.org/en/novedades/goodbye-to-paper-in-supplier-payments-maipu-tests-a-digital-ai-system-with-resit-as-part-of-ciiar-chile-within-govtech-connect"},
 {"id":"valparaiso","ciudad":"Valparaíso","pais":"Chile","startup":"RESIT","consulta":"Gestionamos unas 100 compras grandes al año y a veces se vence un contrato de servicios esenciales (aseo, seguridad, mantención) sin tener lista la nueva licitación. Necesitamos planificar las licitaciones a tiempo.","fuente":"https://govtechconnect.org/en/novedades/valparaiso-launches-its-contract-management-ai-pilot-with-resit-as-part-of-ciiar-chile-within-govtech-connect"},
 {"id":"rafaela","ciudad":"Rafaela","pais":"Argentina","startup":"Ethix","consulta":"Nuestro digesto de ordenanzas está escaneado y solo se puede buscar por título o año. Los equipos legales pierden horas buscando normas y redactando dictámenes.","fuente":"https://govtechconnect.org/en/novedades/more-than-363-hours-of-work-saved-rafaela-shows-the-progress-of-its-smart-digest-with-ethix-as-part-of-ciiar-argentina-within-govtech-connect"},
 {"id":"joaopessoa","ciudad":"João Pessoa","pais":"Brasil","startup":"Sipremo","consulta":"Tenemos inundaciones cada vez más frecuentes y el sistema de alertas por SMS no permite anticipar dónde van a ocurrir. Queremos avisar a los equipos y a los vecinos antes de que llegue el evento.","fuente":"https://govtechconnect.org/en/novedades/joao-pessoa-launches-its-flood-prevention-ai-pilot-with-sipremo-as-part-of-ciiar-2026"},
 {"id":"salto","ciudad":"Salto","pais":"Uruguay","startup":"TDT Mediatech","consulta":"No tenemos un inventario actualizado y georreferenciado del estado de calles, veredas y activos urbanos; priorizamos obras viales sin datos.","fuente":"https://govtechconnect.org/en/novedades/one-pilot-four-territories-salto-flores-san-jose-and-the-maldonado-and-punta-del-este-pair-successfully-complete-their-ai-urban-infrastructure-pilot-with-tdt-mediatech-as-part-of-ciiar-2026"},
 {"id":"rivera-empleo","ciudad":"Rivera","pais":"Uruguay","startup":"CIVI Labs","consulta":"El Centro Público de Empleo atiende más de 125 personas por mes y maneja los currículums a mano, en papel y planillas. Queremos conectar mejor a quienes buscan trabajo con las empresas locales.","fuente":"https://govtechconnect.org/en/novedades/rivera-successfully-completes-its-ai-pilots-on-employment-and-waste-management-with-civi-labs-and-margay-studio-as-part-of-ciiar-2026"},
 {"id":"rivera-residuos","ciudad":"Rivera","pais":"Uruguay","startup":"Margay Studio","consulta":"Los datos de la recolección de residuos están dispersos en muchas planillas y sistemas administrativos; no vemos en tiempo real cómo funciona el servicio ni dónde hay ineficiencias.","fuente":"https://govtechconnect.org/en/novedades/rivera-successfully-completes-its-ai-pilots-on-employment-and-waste-management-with-civi-labs-and-margay-studio-as-part-of-ciiar-2026"},
 {"id":"puertovaras","ciudad":"Puerto Varas","pais":"Chile","startup":"ANZIZA","consulta":"Las denuncias ambientales (microbasurales, voluminosos, daño a humedales) llegan por correo, teléfono, redes y oficina; tardamos unos 10 días hábiles en responder y no podemos geolocalizar los casos.","fuente":"https://govtechconnect.org/en/novedades/puerto-varas-launches-its-ai-environmental-reporting-pilot-with-anziza-as-part-of-ciiar-2026"},
 {"id":"florida-seguridad","ciudad":"Florida","pais":"Uruguay","startup":"Creekvision","consulta":"Nuestro monitoreo urbano con cámaras es pasivo. Queremos un centro de operaciones que detecte antes los eventos en el espacio público sin cambiar las cámaras.","fuente":"https://govtechconnect.org/en/novedades/florida-successfully-completes-its-ai-public-safety-pilot-with-creekvision-as-part-of-ciiar-2026"},
 {"id":"colonia","ciudad":"Colonia","pais":"Uruguay","startup":"Margay Studio","consulta":"El turismo es nuestro motor económico pero los datos de visitantes están repartidos entre organismos, transporte y privados. No sabemos cuántos turistas vienen, cuánto se quedan ni cuánto gastan.","fuente":"https://govtechconnect.org/en/novedades/colonia-launches-its-data-driven-tourism-management-pilot-with-margay-studio-as-part-of-ciiar-2026"},
 {"id":"concordia","ciudad":"Concordia","pais":"Argentina","startup":"Ualabee","consulta":"Los vecinos no saben cuándo pasa el colectivo: tenemos 4 empresas de transporte y 9 líneas sin información unificada. Queremos dar previsibilidad al transporte público.","fuente":"https://govtechconnect.org/en/novedades/concordia-launches-its-urban-mobility-ai-pilot-with-ualabee-as-part-of-ciiar-2026"},
 {"id":"puertomontt","ciudad":"Puerto Montt","pais":"Chile","startup":"MIDDA","consulta":"Un edificio municipal nos cuesta unos 40 millones de pesos al mes en energía y solo revisamos la cuenta a fin de mes. No podemos detectar consumos excesivos ni fallas a tiempo.","fuente":"https://govtechconnect.org/en/novedades/puerto-montt-and-artificial-intelligence-a-pilot-with-midda-starts-to-improve-energy-efficiency-in-public-buildings"},
 {"id":"canelones","ciudad":"Canelones","pais":"Uruguay","startup":"Kan Global","consulta":"Cada área produce información territorial por su cuenta y no hay un lugar único para cargarla, compartirla y publicarla. Queremos una plataforma geoespacial propia, con software libre, en nuestros servidores.","fuente":"https://govtechconnect.org/en/novedades/canelones-and-kan-global-work-as-one-team-to-build-the-intendencias-new-territorial-information-platform"},
 {"id":"florida-turismo","ciudad":"Florida","pais":"Uruguay","startup":"Súbito Red","consulta":"Miles de viajeros pasan por la Ruta 5 y no paran. La oficina de turismo recibe casi todas las consultas por teléfono y registra visitantes en un cuaderno; fuera de horario no hay dónde informarse sobre patrimonio y alojamiento.","fuente":"https://govtechconnect.org/en/novedades/florida-and-subito-red-build-an-open-platform-so-travelers-on-uruguays-route-5-stop-to-discover-the-department"},
 {"id":"coquimbo","ciudad":"Coquimbo","pais":"Chile","startup":"Sumato-Id","consulta":"We have 208 CCTV cameras running 24 hours a day, but only 3 operators per shift to monitor them all. We're struggling to detect incidents in time and need to strengthen the response capacity of the control center. What can we do?","fuente":"competition PDF Examples Cases GovTech Connect"},
 {"id":"carmelo","ciudad":"Carmelo / Nueva Palmira","pais":"Uruguay","startup":"Alliansys WAIOT","consulta":"We have no way of knowing whether the trucks are completing the collection routes, and we still write down residents' complaints in a notebook. We need to be able to properly track waste collection.","fuente":"competition PDF Examples Cases GovTech Connect"},
 {"id":"vicentelopez","ciudad":"Vicente López","pais":"Argentina","startup":"TDT Mediatech","consulta":"We only find out about potholes, illegal dump sites, or damaged street furniture when a resident files a complaint. We need an up-to-date survey of the condition of public roads so we can get ahead of it.","fuente":"competition PDF Examples Cases GovTech Connect"},
 {"id":"escala-batwise","ciudad":"","pais":"Chile","startup":"Batwise","consulta":"Los vecinos preguntan a ChatGPT y otros asistentes sobre beneficios y trámites municipales y reciben respuestas que no citan nuestras fuentes oficiales.","fuente":"https://govtechconnect.org/en/novedades/escala-govtech-chile-at-etmday-2026-leydedatos-wins-the-demo-day-on-the-main-stage"},
 {"id":"escala-career-hub","ciudad":"","pais":"Chile","startup":"Career HUB","consulta":"Nuestra oficina de empleo no tiene una herramienta digital para acompañar a personas desempleadas o que buscan cambiar de trabajo.","fuente":"https://govtechconnect.org/en/novedades/escala-govtech-chile-at-etmday-2026-leydedatos-wins-the-demo-day-on-the-main-stage"},
 {"id":"escala-empuj-n-educativo","ciudad":"","pais":"Chile","startup":"Empujón Educativo","consulta":"En las escuelas municipales no sabemos el nivel de lectura de cada alumno, así que no podemos priorizar apoyos ni medir resultados.","fuente":"https://govtechconnect.org/en/novedades/escala-govtech-chile-at-etmday-2026-leydedatos-wins-the-demo-day-on-the-main-stage"},
 {"id":"escala-glya","ciudad":"","pais":"Chile","startup":"Glya","consulta":"Los pacientes con enfermedades crónicas pierden el seguimiento entre su casa y el centro de salud municipal.","fuente":"https://govtechconnect.org/en/novedades/escala-govtech-chile-at-etmday-2026-leydedatos-wins-the-demo-day-on-the-main-stage"},
 {"id":"escala-kenbi-akademie","ciudad":"","pais":"Chile","startup":"Kenbi Akademie","consulta":"Gestionamos la capacitación continua del personal de salud y del municipio con planillas; no sabemos quién completó qué curso.","fuente":"https://govtechconnect.org/en/novedades/escala-govtech-chile-at-etmday-2026-leydedatos-wins-the-demo-day-on-the-main-stage"},
 {"id":"escala-leydedatos","ciudad":"","pais":"Chile","startup":"LeyDeDatos","consulta":"Tenemos que cumplir la nueva ley de protección de datos personales y no llevamos registro de tratamientos, consentimientos ni solicitudes de los titulares.","fuente":"https://govtechconnect.org/en/novedades/escala-govtech-chile-at-etmday-2026-leydedatos-wins-the-demo-day-on-the-main-stage"},
 {"id":"escala-rya-platform","ciudad":"","pais":"Chile","startup":"RYA Platform","consulta":"Coordinamos una red de organizaciones y actores locales y no tenemos un sistema para gestionarla.","fuente":"https://govtechconnect.org/en/novedades/escala-govtech-chile-at-etmday-2026-leydedatos-wins-the-demo-day-on-the-main-stage"},
 {"id":"escala-yotta","ciudad":"","pais":"Chile","startup":"Yotta","consulta":"Funcionarios abren enlaces de phishing y nos roban credenciales; necesitamos alertas en tiempo real para prevenir fraudes.","fuente":"https://govtechconnect.org/en/novedades/escala-govtech-chile-at-etmday-2026-leydedatos-wins-the-demo-day-on-the-main-stage"},
 {"id":"escala-quien-x-mi","ciudad":"","pais":"Argentina","startup":"Quien x Mi","consulta":"Queremos ayudar a los trabajadores independientes de oficios a formalizarse y conseguir clientes, y tener datos sobre oficios para diseñar políticas.","fuente":"https://govtechconnect.org/en/novedades/seven-escala-govtech-argentina-startups-presented-their-solutions-to-municipalities"},
 {"id":"escala-ethix","ciudad":"","pais":"Argentina","startup":"Ethix","consulta":"El equipo de compras tarda mucho en redactar pliegos y revisar ofertas de licitaciones.","fuente":"https://govtechconnect.org/en/novedades/seven-escala-govtech-argentina-startups-presented-their-solutions-to-municipalities"},
 {"id":"escala-smart-city-agent","ciudad":"","pais":"Argentina","startup":"Smart City Agent","consulta":"Los semáforos son de tiempo fijo y en las horas pico se forman embotellamientos en las intersecciones principales.","fuente":"https://govtechconnect.org/en/novedades/seven-escala-govtech-argentina-startups-presented-their-solutions-to-municipalities"},
 {"id":"escala-sumato","ciudad":"","pais":"Argentina","startup":"Sumato","consulta":"Tenemos cámaras municipales pero los operadores no alcanzan a mirar todo y detectamos tarde las situaciones de riesgo.","fuente":"https://govtechconnect.org/en/novedades/seven-escala-govtech-argentina-startups-presented-their-solutions-to-municipalities"},
 {"id":"escala-puzzle-ai","ciudad":"","pais":"Argentina","startup":"Puzzle AI","consulta":"Las áreas de desarrollo humano manejan documentos sensibles desordenados y no podemos subirlos a la nube por privacidad.","fuente":"https://govtechconnect.org/en/novedades/seven-escala-govtech-argentina-startups-presented-their-solutions-to-municipalities"},
 {"id":"escala-brainmart","ciudad":"","pais":"Argentina","startup":"Brainmart","consulta":"El hospital público quiere participar en más ensayos clínicos pero no tiene cómo gestionarlos.","fuente":"https://govtechconnect.org/en/novedades/seven-escala-govtech-argentina-startups-presented-their-solutions-to-municipalities"},
 {"id":"escala-moment-of-people","ciudad":"","pais":"Argentina","startup":"Moment of People","consulta":"Los vecinos solo pueden hacer consultas, turnos y reclamos en horario de oficina; queremos atenderlos por WhatsApp las 24 horas.","fuente":"https://govtechconnect.org/en/novedades/seven-escala-govtech-argentina-startups-presented-their-solutions-to-municipalities"},
 {"id":"escala-huna","ciudad":"","pais":"Brasil","startup":"Huna","consulta":"En la atención primaria el cáncer se detecta tarde; queremos aprovechar los análisis de rutina para detectarlo antes.","fuente":"https://govtechconnect.org/en/novedades/conoce-a-las-8-startups-seleccionadas-para-escala-govtech-brasil"},
 {"id":"escala-fazgame","ciudad":"","pais":"Brasil","startup":"FazGame","consulta":"Muchos alumnos de las escuelas públicas no logran alfabetizarse a tiempo.","fuente":"https://govtechconnect.org/en/novedades/conoce-a-las-8-startups-seleccionadas-para-escala-govtech-brasil"},
 {"id":"escala-acta-tecnologia","ciudad":"","pais":"Brasil","startup":"Acta Tecnologia","consulta":"Los trámites y licencias municipales se demoran porque cada documento se valida a mano.","fuente":"https://govtechconnect.org/en/novedades/conoce-a-las-8-startups-seleccionadas-para-escala-govtech-brasil"},
 {"id":"escala-eduvora","ciudad":"","pais":"Brasil","startup":"Eduvora","consulta":"Nuestras escuelas no tienen laboratorios de computación o los equipos son viejos.","fuente":"https://govtechconnect.org/en/novedades/conoce-a-las-8-startups-seleccionadas-para-escala-govtech-brasil"},
 {"id":"escala-weconecta","ciudad":"","pais":"Brasil","startup":"WeConecta","consulta":"En salud pública tenemos listas de espera largas y muchos pacientes faltan a sus turnos.","fuente":"https://govtechconnect.org/en/novedades/conoce-a-las-8-startups-seleccionadas-para-escala-govtech-brasil"},
 {"id":"escala-avia-hub","ciudad":"","pais":"Brasil","startup":"Avia Hub","consulta":"Dependemos de sistemas heredados muy antiguos que nadie sabe mantener.","fuente":"https://govtechconnect.org/en/novedades/conoce-a-las-8-startups-seleccionadas-para-escala-govtech-brasil"},
 {"id":"escala-inup-ai","ciudad":"","pais":"Brasil","startup":"Inup.ai","consulta":"La revisión de informes financieros y rendiciones se hace a mano y es lenta.","fuente":"https://govtechconnect.org/en/novedades/conoce-a-las-8-startups-seleccionadas-para-escala-govtech-brasil"},
 {"id":"escala-wisecx","ciudad":"","pais":"Brasil","startup":"WiseCX","consulta":"La atención ciudadana está repartida en muchos canales y el equipo no da abasto.","fuente":"https://govtechconnect.org/en/novedades/conoce-a-las-8-startups-seleccionadas-para-escala-govtech-brasil"}]
def es(nombre, objetivo):
    a, b = norm(nombre).replace(' ', ''), norm(objetivo).replace(' ', '')
    if b.startswith('sumato'): b = 'sumato'
    if b == 'momentofpeople': b = 'momentofpeople'
    return (len(b) > 3 and b in a) or (len(a) > 3 and a in b)
def puesto(lista, objetivo):
    for i, j in enumerate(lista):
        if es(OF[j]['nombre'], objetivo): return i + 1
    return None
if EVALUAR:
    filas = []; t0 = time.time()
    for c in CASOS[:4] + CASOS[14:16]:
        esta = any(es(e['nombre'], c['startup']) for e in OF)
        base = orden(BM.get_scores(tokens(c['consulta'])))
        nec = entender(c['consulta'])
        pool = buscar(c['consulta'] + ' ' + nec['tipo_solucion'] + ' ' + ' '.join(map(str, nec['palabras_clave'])), nec['ficha_ideal'] + ' ' + nec['tipo_solucion'])
        d, pa = relevancia(c['consulta'], nec, pool[:15])
        agente = d + pa + [j for j in pool if j not in d + pa]
        web = None
        if not esta and USAR_WEB:
            res = buscar_fuera(nec, c['pais'], excluir=['govtechconnect'])
            web = any(norm(c['startup']).replace(' ', '') in norm(h['titulo'] + h['url'] + h['resumen']).replace(' ', '') for h in res)
        filas.append({'caso': c['id'], 'empresa elegida': c['startup'], 'en el directorio': esta, 'puesto BM25': puesto(base, c['startup']),
                      'puesto agente': puesto(agente, c['startup']), 'top 3 del agente': ', '.join(OF[j]['nombre'][:22] for j in agente[:3]), 'web la encuentra': web})
    EV = pd.DataFrame(filas)
    def top3(col, sub): return (sub[col].fillna(99) <= 3).astype(int).values
    def ic(v, n=4000, seed=0):
        rng = np.random.default_rng(seed); b = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)]
        return f'{v.mean():.0%} [{np.percentile(b, 2.5):.0%}–{np.percentile(b, 97.5):.0%}]'
    S = EV[EV['en el directorio']]
    a, b = top3('puesto agente', S), top3('puesto BM25', S)
    rng = np.random.default_rng(1); dif = [(a - b)[ix].mean() for ix in (rng.integers(0, len(a), len(a)) for _ in range(4000))]
    display(EV.style.hide(axis='index'))
    display(Markdown(f'**{len(S)} casos con la empresa en el directorio** — encontrada entre las 3 primeras: agente **{ic(a)}**, búsqueda por palabras {ic(b)} (IC 95% bootstrap). '
                     f'Diferencia agente − base: {np.mean(a-b):+.0%} [{np.percentile(dif,2.5):+.0%}, {np.percentile(dif,97.5):+.0%}].  \n'
                     f'**{(~EV["en el directorio"]).sum()} casos con la empresa fuera del directorio** — la búsqueda web la encuentra en {int(EV["web la encuentra"].fillna(False).sum())}. '
                     f'Tiempo: {round(time.time()-t0)} s.'))
    EV.to_csv('/kaggle/working/evaluacion_41_casos.csv', index=False)

consulta = 'Los reclamos de los vecinos por luminarias apagadas llegan por teléfono y WhatsApp y los anotamos en una planilla. No sabemos cuánto tardamos en resolverlos.'
perfil = {'pais': 'Argentina', 'datos': 'planillas', 'procesamiento': 'media', 'nube': 'no_se', 'equipo_ti': 'si', 'integraciones': 'no_se',
          'presupuesto': 'no', 'privacidad': 'si', 'conectividad': 'alta', 'equipamiento': []}
mi = consultar(consulta, perfil)
mostrar(mi)
# Cambiá una respuesta y compará (usa la misma interpretación de la consulta, solo cambia el perfil):
perfil_cambiado = dict(perfil, nube='no')
mi2 = consultar(consulta, perfil_cambiado, nec=mi['nec'], cands=mi['cands'])
comparar(mi, mi2, 'antes', 'después')