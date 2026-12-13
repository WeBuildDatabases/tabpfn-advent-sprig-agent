import json, time, os, pandas as pd
from concurrent.futures import ThreadPoolExecutor
from router import probe, keyword, jev, claude, AS_OF
Q=json.load(open('questions.json'))
def bare(f): 
    df=pd.read_csv(f); return f"File {f}: {len(df)} rows. Columns: "+", ".join(df.columns)
def safe(f,*a):
    try: return f(*a)
    except Exception as e: return ('error',str(e)[:80],{})
def run(x):
    st=probe(x['file'],x['q']); b=bare(x['file']); r=dict(x)
    r['keyword']=keyword(x['q'])
    t=time.time(); c,conf,p=safe(jev,st,x['q']); r.update(jev=c,jev_conf=conf,jev_p=p,jev_ms=int(1000*(time.time()-t)))
    r['jev_bare']=safe(jev,b,x['q'])[0]
    t=time.time(); c,reason,u=safe(claude,st,x['q']); r.update(claude=c,claude_reason=reason,claude_ms=int(1000*(time.time()-t)),claude_tok=u.get('input_tokens',0)+u.get('output_tokens',0))
    r['claude_bare']=safe(claude,b,x['q'])[0]
    return r
with ThreadPoolExecutor(6) as ex: R=list(ex.map(run,Q))
json.dump(R,open('results.json','w'),indent=1)
