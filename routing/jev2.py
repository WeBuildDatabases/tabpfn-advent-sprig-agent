"""Jev used the way its guides recommend: one closed judgment per question, a legal 'unclear', confidence gate to Claude."""
import json, os, time, numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
from router import probe, _post, AS_OF
QS={
 "future":"Does the user's question ask about something that has not happened yet as of the data's last date: a date after that day, or an animal or item that has no outcome recorded yet?",
 "which":"Does the question refer to a single animal or item by a name that the entity matches show belongs to more than one row, without saying which one? (Asking for all of them, such as 'every dog named Max', does not count.)",
 "column":"Does the table have the columns needed to measure what the question asks about, either directly or from its history? (Weight, health, food, volunteers or stock levels count only if such a column exists.)",
 "clear":"Does the question have one clear, measurable target, such as a count, a date, an outcome or a ranking by a stated measure? (Vague words like 'doing well', 'need help' or 'how did it go' with no stated measure do not count.)",
}
def jev2(state,q):
    body={"model":"jev-latest","state":state+"\n\nUser's question: "+q,"questions":{k:{"type":"noul","instructions":v} for k,v in QS.items()}}
    t=time.time(); r=_post("https://api.typesafe.ai/v1/systemone",body,{"authorization":"Bearer "+os.environ["TYPESAFE_API_KEY"]})
    a={k:r["answers"][k]["noul"] for k in QS}; return a,int(1000*(time.time()-t))
def decide(a,lo=0.3,hi=0.7):
    unsure=any(lo<a[k]<hi for k in ("column","which","clear")) or (a["column"]>=hi and a["which"]<=lo and a["clear"]>=hi and lo<a["future"]<hi)
    if a["column"]<=0.5: r="missing"
    elif a["which"]>=0.5 or a["clear"]<0.5: r="clarify"
    elif a["future"]>=0.5: r="predict"
    else: r="lookup"
    return r,unsure
R=json.load(open('results2.json'))
def run(x):
    a,ms=jev2(probe(x['file'],x['q']),x['q']); return dict(a=a,ms=ms)
with ThreadPoolExecutor(6) as ex: J=list(ex.map(run,R))
for r,j in zip(R,J): r['j2']=j['a']; r['j2_ms']=j['ms']
json.dump(R,open('results3.json','w'),indent=1)
df=pd.DataFrame(R)
d=[decide(a) for a in df.j2]; df['j2r']=[x[0] for x in d]; df['j2u']=[x[1] for x in d]
tg=df.tag.str.replace('-relabelled','').str.replace('-id','')
ok=df.j2r==df.label; print('jev decomposed', f"{ok.mean():.0%}", ok.groupby(tg).mean().round(2).to_dict(), 'median ms',df.j2_ms.median())
h=np.where(df.j2u,df.claude,df.j2r); okh=h==df.label; print('decomposed + claude when unsure',f"{okh.mean():.0%}",'claude calls',int(df.j2u.sum()), okh.groupby(tg).mean().round(2).to_dict())
for _,r in df[~ok].iterrows(): print(r.label,'->',r.j2r,{k:round(v,2) for k,v in r.j2.items()},'|',r.q)
