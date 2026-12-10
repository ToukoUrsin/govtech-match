
import pandas as pd, glob, re
from collections import Counter
B=glob.glob('/kaggle/input/**/vw_Directorio_Startups_GovTech.csv', recursive=True)[0].rsplit('/',1)[0]
rd=lambda n: pd.read_csv(f'{B}/{n}.csv')
D=rd('vw_Directorio_Startups_GovTech'); C=rd('vw_DesafIA_Ciudades'); CI=rd('vw_CIIAR'); F=rd('vw_Formulario_Startups'); I68=rd('vw_Indice_IA_68'); ITD=rd('vw_Indice_Transformacion_Digital')
pick=lambda df,s:[c for c in df.columns if s in c][0]
for s in ['col_29_','col_36_','col_37_','col_38_','col_49_','col_21_','col_40_']:
    c=pick(C,s); print('\n##',c); 
    if s in ('col_21_','col_40_'): print(C[c].value_counts().head(15).to_dict()); continue
    for v in C[c].dropna().head(6): print(' -',str(v)[:350].replace('\n',' '))
for c in ['capacidad_procesamiento_ia','base_datos_ciudadanos','conectividad_areas','equipo_transformacion_digital','presupuesto_transformacion_digital','politica_privacidad_datos','normativa_ia','experiencia_ia_startups','escalabilidad_infraestructura','presupuesto_anual_acciones_digitales','portal_digital_unico','tematicas_prioritarias','tecnologias_ia_utilizadas','usos_herramientas_ia','porcentaje_soluciones_con_ia']:
    print('\n## CIIAR',c, CI[c].value_counts().head(8).to_dict())
for c in ['modelo_contratacion','poc_piloto_gratuito','disposicion_piloto','etapa_desarrollo','idioma_formulario']:
    print('\n## DIR',c, D[c].value_counts().head(10).to_dict())
tt=Counter(t.strip().lower() for v in D['tecnologias_utilizadas'].dropna() for t in re.split(r'[,;/]',str(v)) if t.strip()); print('\n## DIR tech', tt.most_common(45))
sv=Counter(t.strip() for v in D['sector_vertical'].dropna() for t in str(v).split(',')); print('\n## DIR sectors', sv.most_common(30))
print('\n## DIR implementacion samples'); [print(' -',str(v)[:250]) for v in D['implementacion_gobiernos'].dropna().head(5)]
print('\n## DIR propuesta samples'); [print(' -',str(v)[:250]) for v in D['propuesta_gobierno_local'].dropna().head(4)]
for s in ['Que_nivel_de_dependencia','col_7_Que_informacion','col_10_Si_pudieras']:
    c=pick(F,s); print('\n## FORM',c); [print(' -',str(v)[:300]) for v in F[c].dropna().head(8)]
print('\n## I68 cols', list(I68.columns)[:12], '...', list(I68.columns)[-12:])
print('\n## ITD cols', [c for c in ITD.columns if 'puntaje' in c or 'porcentaje' in c or 'nivel' in c][:30])
print(ITD[[c for c in ITD.columns if 'porcentaje' in c]].describe().T.head(12))
print('\n## ITD first cols', list(ITD.columns)[:15])
