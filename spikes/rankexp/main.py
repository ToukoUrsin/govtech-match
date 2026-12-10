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
print('Modelo:', os.path.basename(RUTA), '| memoria GPU (GB):', [round(torch.cuda.memory_allocated(i)/1e9, 1) for i in range(torch.cuda.device_count())])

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

UA = {'User-Agent': 'Mozilla/5.0'}
CACHE = {}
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
    pass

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

SYS1 = ('Elegís qué soluciones del directorio resuelven mejor la necesidad. Respondé SOLO un JSON {"orden":[índices de las 5 mejores, de mejor a peor]}.')
def rerank5(consulta, cand):
    lista = '\n'.join(f'[{i}] {OF[j]["nombre"]} | {str(OF[j]["sectores"])[:80]} | {str(OF[j]["descripcion"])[:230]}' for i, j in enumerate(cand))
    o = json_de(gemma(SYS1, 'Necesidad: ' + consulta + '\n\nCandidatas:\n' + lista, 60)).get('orden', [])
    o = [int(i) for i in o if str(i).isdigit() and int(i) < len(cand)]
    return [cand[i] for i in dict.fromkeys(o)]
def poolA(c, nec): return buscar(c + ' ' + nec['tipo_solucion'] + ' ' + ' '.join(map(str, nec['palabras_clave'])), nec['ficha_ideal'] + ' ' + nec['tipo_solucion'])
def poolB(c, nec):
    exp = ' '.join([c, nec['tipo_solucion'], ' '.join(map(str, nec['palabras_clave'])), nec.get('ficha_ideal', '')])
    rb = orden(BM.get_scores(tokens(c)))[:50]; re_ = orden(E_OF @ EMB.encode(['query: ' + c], normalize_embeddings=True)[0])[:50]
    rh = rrf(rb, re_)
    rbx = orden(BM.get_scores(tokens(exp)))[:50]; rex = orden(E_OF @ EMB.encode(['query: ' + nec.get('ficha_ideal', c) + ' ' + nec['tipo_solucion']], normalize_embeddings=True)[0])[:50]
    return rrf(rbx, rex, rh[:50])
filas = []; t0 = time.time()
for c in CASOS:
    esta = any(es(e['nombre'], c['startup']) for e in OF)
    nec = entender(c['consulta'])
    row = {'caso': c['id'], 'esta': esta}
    for pn, pf in (('A', poolA), ('B', poolB)):
        pool = pf(c['consulta'], nec)
        row['pool' + pn] = puesto(pool, c['startup'])
        if not esta: continue
        d, pa = relevancia(c['consulta'], nec, pool[:15]); ag = d + pa + [j for j in pool if j not in d + pa]
        row[pn + 'R1'] = puesto(ag, c['startup']); row[pn + 'R1_nd'] = len(d)
        o = rerank5(c['consulta'], pool[:15]); ag2 = o + [j for j in pool if j not in o]
        row[pn + 'R2'] = puesto(ag2, c['startup'])
    if not esta:
        res = buscar_fuera(nec, c['pais'], excluir=['govtechconnect'])
        row['web'] = any(norm(c['startup']).replace(' ', '') in norm(h['titulo'] + h['url'] + h['resumen']).replace(' ', '') for h in res); row['nweb'] = len(res)
    print(json.dumps(row, ensure_ascii=False), flush=True); filas.append(row)
EV = pd.DataFrame(filas); S = EV[EV['esta']]
for col in ['poolA', 'poolB', 'AR1', 'AR2', 'BR1', 'BR2']:
    print('HIT3', col, round(float((S[col].fillna(99) <= 3).mean()), 3), 'n', len(S))
print('WEB', int(EV['web'].fillna(False).sum()), 'de', int((~EV['esta']).sum()), 'tiempo', round(time.time() - t0))
