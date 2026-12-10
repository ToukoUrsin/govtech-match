
import os, time, glob, json, subprocess, sys, traceback
import torch
print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.device_count())
import transformers; print('transformers', transformers.__version__)
for root, dirs, files in os.walk('/kaggle/input'):
    if 'config.json' in files: print('MODELDIR', root, sorted(files)[:12])
def find(slug):
    for root, dirs, files in os.walk('/kaggle/input'):
        if 'config.json' in files and slug in root: return root
PROMPT = [{"role":"system","content":"Eres un asesor de gobiernos locales. Responde en español claro, sin jerga, en 5 viñetas."},
          {"role":"user","content":"Somos un municipio de 30.000 habitantes en Uruguay. Los reclamos de los vecinos se anotan en un cuaderno. Tenemos 2 camiones de residuos sin GPS. ¿Qué tipo de solución tecnológica deberíamos buscar y qué tenemos que preparar antes?"}]
from transformers import AutoTokenizer, AutoProcessor
def run(slug, dtype, maxnew=400):
    path = find(slug); print('\n=== ', slug, dtype, path)
    t0=time.time()
    try:
        tok = AutoTokenizer.from_pretrained(path)
        model=None
        for cls in ['AutoModelForCausalLM','AutoModelForImageTextToText']:
            try:
                model = getattr(transformers, cls).from_pretrained(path, torch_dtype=dtype, device_map='auto'); print('loaded with', cls); break
            except Exception as e: print('load fail', cls, repr(e)[:300])
        print('load s', round(time.time()-t0,1), 'mem', [round(torch.cuda.memory_allocated(i)/1e9,1) for i in range(torch.cuda.device_count())])
        ids = tok.apply_chat_template(PROMPT, add_generation_prompt=True, return_tensors='pt', return_dict=True).to(model.device)
        t1=time.time()
        out = model.generate(**ids, max_new_tokens=maxnew, do_sample=False)
        n = out.shape[1]-ids['input_ids'].shape[1]
        dt=time.time()-t1
        txt = tok.decode(out[0][ids['input_ids'].shape[1]:], skip_special_tokens=False)
        print('gen tokens', n, 's', round(dt,1), 'tok/s', round(n/dt,2)); print(txt[:2500])
        del model; torch.cuda.empty_cache()
    except Exception as e:
        traceback.print_exc()
run('gemma-4-e4b-it', torch.float16)
run('gemma-4-12b-it', torch.float16)
run('gemma-4-12b-it', torch.bfloat16)
