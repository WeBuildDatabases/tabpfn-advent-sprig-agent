"""One TabPFN-4 run: same split as fit.py (train d<2023-11-01, test Dec 2024)."""
import os, re, time, json, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score, brier_score_loss
from tabpfn_client import set_access_token, get_api_usage, estimate_cost, TabPFNClassifier
exec(open('fit.py').read().split("tr = df[")[0])  # same feature prep
tr = df[df.d < '2023-11-01']; te = df[(df.d >= '2024-12-01') & (df.d < '2025-01-01')]
X = lambda f: f[feats].assign(**{c: f[c].cat.codes for c in cats})
Xtr, Xte = X(tr), X(te)
set_access_token(os.environ['TABPFN_ACCESS_TOKEN'])
u0 = get_api_usage(); print(u0)
q = estimate_cost(Xtr, Xte); print('quote', q)
cost = getattr(q, 'estimated_cost', None) or getattr(q, 'cost', None) or q
used = int(re.search(r'used (\d+)', str(u0))[1])
c = float(re.search(r'(\d+(?:\.\d+)?)', str(cost))[1]) if not isinstance(cost,(int,float)) else cost
assert c < 400_000, ('quote over 400k credits', c)
m = TabPFNClassifier(categorical_features_indices=list(range(len(cats))), ignore_pretraining_limits=True)
t0 = time.time(); m.fit(Xtr, tr.y.values); p = m.predict_proba(Xte)[:, 1]; secs = time.time() - t0
print('seconds', round(secs, 1)); print(get_api_usage())
lg = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=63, min_child_samples=50, verbose=-1).fit(tr[feats], tr.y)
pl = lg.predict_proba(te[feats])[:, 1]
b0 = brier_score_loss(te.y, np.full(len(te), tr.y.mean()))
res = {'seconds': secs, 'n_train': len(tr), 'n_test': len(te), 'n_feats': len(feats)}
for k, pp in [('tabpfn', p), ('lgbm', pl)]:
    res[k] = {'auc': roc_auc_score(te.y, pp), 'brier_skill': 1 - brier_score_loss(te.y, pp) / b0}
out = te[['d','id','atype','breed','age','days_in_care','y']].assign(p_tabpfn=p, p_lgbm=pl)
out.to_csv('tabpfn_dec2024_preds.csv', index=False)
d18 = out[out.d == '2024-12-18 12:00']
res['d18'] = {'n': len(d18), 'adopted': int(d18.y.sum()), 'expected': float(d18.p_tabpfn.sum())}
for a in ['A901594', 'A909180']: res[a] = d18[d18.id == a].to_dict('records')
res['top_dogs'] = d18[d18.atype == 'Dog'].nlargest(10, 'p_tabpfn').to_dict('records')
dogs = d18[d18.atype == 'Dog']; res['dogs_top10_hit'] = int(dogs.nlargest(10,'p_tabpfn').y.sum()); res['dogs_n']=len(dogs); res['dogs_rate']=float(dogs.y.mean())
json.dump(res, open('tabpfn_result.json', 'w'), default=str, indent=1); print(json.dumps(res, default=str, indent=1)[:3000])
