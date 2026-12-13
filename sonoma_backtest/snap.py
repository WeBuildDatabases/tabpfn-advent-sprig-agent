import pandas as pd, numpy as np, lightgbm as lgb
from sklearn.metrics import roc_auc_score, brier_score_loss
d=pd.read_csv('sonoma.csv')
for c in ['intake_date','outcome_date','date_of_birth']: d[c]=pd.to_datetime(d[c],errors='coerce')
d=d[d.intake_date>='2014-01-01']
END=pd.Timestamp('2026-12-11'); H=14
snaps=pd.date_range('2014-01-03',END,freq='7D')  # Fridays, ends on Dec 11 2026
rows=[]
for s in snaps:
    m=(d.intake_date<=s)&((d.outcome_date.isna())|(d.outcome_date>s))&(d.intake_date>s-pd.Timedelta(days=365))
    x=d[m].copy(); x['snap']=s
    rows.append(x)
S=pd.concat(rows); S['days']=(S.snap-S.intake_date).dt.days
S['age_d']=(S.snap-S.date_of_birth).dt.days
S['y']=((S.outcome_type=='ADOPTION')&(S.outcome_date<=S.snap+pd.Timedelta(days=H))).astype(int)
S['labelled']=S.snap+pd.Timedelta(days=H)<=END
S['mon']=S.snap.dt.month; S['has_name']=S.name.notna().astype(int)
S['mix']=S.breed.str.contains('MIX|/',na=False).astype(int); S['fixed']=S.sex.str.contains('Neutered|Spayed',case=False,na=False).astype(int)
S['breed1']=S.breed.str.split('/').str[0]; S['color1']=S.color.str.split('/').str[0]
cats=['type','sex','size','breed1','color1','intake_type','intake_subtype','intake_condition','intake_jurisdiction']
for c in cats:
    top=S[c].value_counts().index[:40]; S[c]=pd.Categorical(S[c].where(S[c].isin(top),'other'))
feats=cats+['days','age_d','mon','has_name','mix','fixed']
S.to_parquet('sonoma_snaps.parquet')
L=S[S.labelled]; print('snapshots',len(S),'labelled',len(L),'y mean',round(L.y.mean(),3))
now=S[S.snap==END]; print('in care on 11 Dec 2026:',len(now), now.type.value_counts().to_dict())
tr=L[L.snap<'2024-12-01']; te=L[(L.snap>='2024-12-01')]
print('train',len(tr),'test (Dec 2024 to Nov 2026)',len(te),'test y',round(te.y.mean(),3))
m=lgb.LGBMClassifier(n_estimators=300,learning_rate=.05,num_leaves=31,min_child_samples=40,verbose=-1).fit(tr[feats],tr.y)
p=m.predict_proba(te[feats])[:,1]; b0=brier_score_loss(te.y,np.full(len(te),tr.y.mean()))
print('LightGBM AUC',round(roc_auc_score(te.y,p),3),'Brier skill',f"{1-brier_score_loss(te.y,p)/b0:+.1%}")
dec=te[te.snap.dt.month==12]; pd_=m.predict_proba(dec[feats])[:,1]; print('Decembers only AUC',round(roc_auc_score(dec.y,pd_),3),len(dec),int(dec.y.sum()))
dc25=L[(L.snap>='2025-12-01')&(L.snap<'2026-01-01')]; print('Dec 2025 snaps',dc25.groupby('snap').agg(n=('y','size'),y=('y','sum')).to_dict('index'))
imp=pd.Series(m.booster_.feature_importance('gain'),feats); print((imp/imp.sum()).sort_values(ascending=False).round(2).head(6).to_dict())
m2=lgb.LGBMClassifier(n_estimators=300,learning_rate=.05,num_leaves=31,min_child_samples=40,verbose=-1).fit(L[feats],L.y)
now=now.assign(p=m2.predict_proba(now[feats])[:,1]); print('expected adoptions by Christmas',round(now.p.sum(),1))
print(now.nlargest(5,'p')[['id','name','type','breed','days','p']]); print(now.nsmallest(5,'p')[['id','name','type','breed','days','p']])
print('named animals in care',now.has_name.sum())
