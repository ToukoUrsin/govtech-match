import glob, os, pandas as pd
BASE = os.path.dirname(glob.glob('/kaggle/input/**/vw_Directorio_Startups_GovTech*', recursive=True)[0])
print(os.listdir(BASE))
def L(n):
    f = [x for x in glob.glob(BASE+'/'+n+'*')][0]
    return pd.read_csv(f) if f.endswith('.csv') else pd.read_parquet(f)
a = L('vw_Indice_IA_68')
for c in ['puntaje','puntaje_total_cuestionario','pregunta_06','pregunta_14','pregunta_21','pregunta_23','pregunta_25','pregunta_26','pregunta_28','pregunta_32','pregunta_66','porcentaje_estrategia_completa']:
    print('##', c); print(a[c].value_counts(dropna=False).head(8).to_string())
print([c for c in a.columns if not c.startswith('pregunta')])
b = L('vw_Indice_IA_71'); print('71 cols', [c for c in b.columns if not c.startswith('pregunta')])
t = L('vw_Indice_Transformacion_Digital'); print('ITD cols', list(t.columns))
print(t.head(3).T.to_string()[:4000])
f = L('vw_Fortalezas_Brechas_IA_Paises'); print(f.head(10).to_string()[:3000])
s = L('vw_Soluciones_IA_Paises'); print(s.head(10).to_string()[:3000])
