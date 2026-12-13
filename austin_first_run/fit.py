"""Free LightGBM fit test on weekly snapshots, time split."""
import re, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score, brier_score_loss
df = pd.read_parquet('snapshots.parquet')
def age_days(s):
    m = re.match(r'(-?\d+)\s+(\w+)', str(s));
    if not m: return np.nan
    n, u = int(m[1]), m[2]
    return n * {'day':1,'days':1,'week':7,'weeks':7,'month':30,'months':30,'year':365,'years':365}.get(u, np.nan)
df['age_d'] = df.age.map(age_days)
df['mix'] = df.breed.str.contains('Mix|/', na=False).astype(int)
df['breed1'] = df.breed.str.split('/').str[0].str.replace(' Mix','')
df['color1'] = df.color.str.split('/').str[0]
df['fixed'] = df.sex.str.contains('Neutered|Spayed', na=False).astype(int)
df['dow_days'] = df.days_in_care
cats = ['itype','icond','atype','sex','breed1','color1']
for c in cats:
    top = df[c].value_counts().index[:60]
    df[c] = pd.Categorical(df[c].where(df[c].isin(top), 'other'))
feats = cats + ['age_d','mix','fixed','has_name','days_in_care','mon','stay_n']
tr = df[df.d < '2023-11-01']; te_dec = df[(df.d >= '2024-12-01') & (df.d < '2025-01-01')]; te_win = df[df.d >= '2024-11-01']
print('rows train', len(tr), 'test Dec 2024', len(te_dec), 'test Nov24-Apr25', len(te_win))
print('snapshot sizes Dec 2024:', te_dec.groupby('d').size().to_dict())
def fit(train):
    m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=63, min_child_samples=50, verbose=-1)
    m.fit(train[feats], train.y); return m
def score(name, p, te):
    b0 = brier_score_loss(te.y, np.full(len(te), tr.y.mean()))
    b = brier_score_loss(te.y, p)
    print(f'{name:38s} AUC {roc_auc_score(te.y,p):.3f}  Brier {b:.4f}  skill vs base rate {1-b/b0:+.1%}')
for lab, train in [('all history (2016-Oct 2023)', tr), ('latest 50k rows', tr.tail(50000)), ('latest 10k rows', tr.tail(10000))]:
    m = fit(train)
    for tn, te in [('Dec 2024', te_dec), ('Nov 2024-Apr 2025', te_win)]:
        score(f'{lab} -> {tn}', m.predict_proba(te[feats])[:,1], te)
# simple baseline: adoption rate by animal type x days-in-care bucket
tr2 = tr.assign(b=pd.cut(tr.days_in_care,[-1,3,7,14,30,60,400]).astype(str)); te2 = te_dec.assign(b=pd.cut(te_dec.days_in_care,[-1,3,7,14,30,60,400]).astype(str))
rate = tr2.groupby(['atype','b'], observed=True).y.mean()
p = te2.set_index(['atype','b']).index.map(lambda k: rate.get(k, tr.y.mean()))
score('baseline: type x days-in-care -> Dec 2024', np.array(p, dtype=float), te_dec)
m = fit(tr)
imp = pd.Series(m.booster_.feature_importance('gain'), feats).sort_values(ascending=False)
print('gain importance share:', (imp/imp.sum()).round(3).head(8).to_dict())
d18 = df[df.d == '2024-12-18 12:00']
print('Dec 18 2024 snapshot:', len(d18), 'animals; adopted by Dec 25:', int(d18.y.sum()), 'base', round(d18.y.mean(),3))
print('test-window label mix (Dec 2024):', te_dec.out7.value_counts(dropna=False).to_dict())
