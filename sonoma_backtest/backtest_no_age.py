import os,time,json,re,numpy as np,pandas as pd,lightgbm as lgb
from sklearn.metrics import roc_auc_score, brier_score_loss
from tabpfn_client import set_access_token, estimate_cost, get_api_usage, TabPFNClassifier
set_access_token(os.environ['TABPFN_ACCESS_TOKEN'])
S=pd.read_parquet('sonoma_snaps.parquet')
S['female']=S.sex.astype(str).str.contains('Female|Spayed').astype(int)
S['age_f']=S.age_d.fillna(S.groupby(['type','size'],observed=True).age_d.transform('median'))
cats=['type','size','breed1','color1','intake_type','intake_subtype','intake_jurisdiction']
feats=cats+['days','mon','mix','female']
X=lambda f:f[feats].assign(**{c:f[c].cat.codes for c in cats})
L=S[S.labelled];now=S[S.snap=='2026-12-11'].copy()
tr=L[L.snap<'2024-12-01'];te=L[L.snap>='2024-12-01'].copy()
used=int(re.search(r'used (\d+)',str(get_api_usage()))[1])
q1=estimate_cost(X(tr),X(te)).estimated_cost;q2=estimate_cost(X(L),X(now)).estimated_cost
print('used',used,'quotes',q1,q2); assert q1+q2<80000, 'quote over 80k credits'
kw=dict(categorical_features_indices=list(range(len(cats))),ignore_pretraining_limits=True)
t=time.time();m=TabPFNClassifier(**kw);m.fit(X(tr),tr.y.values);te['p_tabpfn']=m.predict_proba(X(te))[:,1];s1=time.time()-t
t=time.time();m2=TabPFNClassifier(**kw);m2.fit(X(L),L.y.values);now['p_tabpfn']=m2.predict_proba(X(now))[:,1];s2=time.time()-t
lg=lgb.LGBMClassifier(n_estimators=300,learning_rate=.05,num_leaves=31,min_child_samples=40,verbose=-1)
te['p_lgbm']=lg.fit(tr[feats],tr.y).predict_proba(te[feats])[:,1]
now['p_lgbm']=lgb.LGBMClassifier(n_estimators=300,learning_rate=.05,num_leaves=31,min_child_samples=40,verbose=-1).fit(L[feats],L.y).predict_proba(now[feats])[:,1]
b0=brier_score_loss(te.y,np.full(len(te),tr.y.mean()))
r={'secs_backtest':s1,'secs_live':s2,'n_train':len(tr),'n_test':len(te),'n_live_train':len(L),'n_now':len(now)}
for k in ['p_tabpfn','p_lgbm']:
    r[k]={'auc':roc_auc_score(te.y,te[k]),'skill':1-brier_score_loss(te.y,te[k])/b0,'exp':float(te[k].sum()),'act':int(te.y.sum())}
    dd=te[te.snap.dt.month==12]; r[k]['dec_auc']=roc_auc_score(dd.y,dd[k])
r['now_expected_tabpfn']=float(now.p_tabpfn.sum()); r['now_expected_lgbm']=float(now.p_lgbm.sum())
te.to_parquet('backtest_no_age_backtest_preds.parquet'); now.to_parquet('backtest_no_age_now_preds.parquet')
print(get_api_usage()); print(json.dumps(r,indent=1,default=str))
c=['id','name','type','breed','sex','size','days','age_d','intake_type','p_tabpfn','p_lgbm']
print(now.sort_values('p_tabpfn',ascending=False)[c].head(25).to_string());print(now[now.id.isin(['A445779','A410735'])][c].to_string());json.dump(r,open('result_no_age.json','w'),default=str,indent=1)
