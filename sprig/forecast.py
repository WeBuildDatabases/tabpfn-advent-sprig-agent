"""Predict route: turn an intake/outcome table into weekly 'still waiting' snapshots and ask TabPFN-4 for the odds."""
import hashlib, json, os, time
import duckdb, numpy as np, pandas as pd
from .llm import claude_json
from .check import is_text

SPEC = {"type": "object", "additionalProperties": False, "properties": {
    "start_col": {"type": "string"}, "end_col": {"type": "string"}, "outcome_col": {"type": "string"},
    "outcome_value": {"type": "string"}, "horizon_days": {"type": "integer"},
    "score_where": {"type": "string", "description": "DuckDB WHERE clause picking which open records to score, or 'TRUE'"},
    "exclude_where": {"type": "string", "description": "WHERE clause for open records that are not really waiting (e.g. deceased, stale), or 'FALSE'"},
    "features": {"type": "array", "items": {"type": "string"}},
    "dropped": {"type": "array", "items": {"type": "object", "additionalProperties": False,
                "properties": {"col": {"type": "string"}, "why": {"type": "string"}}, "required": ["col", "why"]}},
    "target_text": {"type": "string"}},
    "required": ["start_col", "end_col", "outcome_col", "outcome_value", "horizon_days", "score_where", "exclude_where", "features", "dropped", "target_text"]}

SYS = ("You set up a forecast for a table where each row is a stay with a start date, an end date (blank while still open) and an "
       "outcome. Pick the columns, the outcome value that counts as success, and the horizon in days from today to the date in the "
       "question (use the date check). Choose features known when the stay began. Drop anything recorded at or after the outcome or "
       "updated during the stay: outcome columns, spay/neuter status, names given by staff, condition fields that are mostly 'unknown' "
       "for open records, kennel or location codes, free-text IDs. List each dropped column with a short reason. "
       "score_where selects the records the question is about (use ILIKE for names, which can carry a leading '*'). "
       "exclude_where removes open records that cannot have the outcome, for example kennel 'FREEZER' or 'COOLER', or stays open over a year. "
       "target_text is a short plain description, like 'adopted within 14 days (by Christmas)'.")

def profile(df, cols=None):
    lines = []
    for c in cols or df.columns:
        s = df[c]
        top = s.astype(str).value_counts().head(6)
        lines.append(f"{c}: {s.notna().mean():.0%} filled; top values " + ", ".join(f"{k} ({v})" for k, v in top.items()))
    return "\n".join(lines)

def plan(df, state, question, end_col=None):
    open_ = df[df[end_col].isna()] if end_col else df
    user = state + "\n\nColumn profile (all rows):\n" + profile(df) + "\n\nColumn profile (open records only):\n" + profile(open_) + "\n\nQuestion: " + question
    spec, ms = claude_json(SYS, user, SPEC, max_tokens=2000)
    return spec, ms

def _feat(frame, cols, snap_col, dcols):
    X = pd.DataFrame(index=frame.index)
    for c in cols:
        if c in dcols:
            age = (frame[snap_col] - pd.to_datetime(frame[c], errors='coerce')).dt.days
            X[c + "_age_days"] = age
        elif c == "sex":
            X["female"] = frame[c].astype(str).str.contains("Female|Spayed", case=False).astype(int)
        elif is_text(frame[c]):
            X[c] = frame[c].astype(str)
        else:
            X[c] = frame[c]
    X["days_waiting"] = (frame[snap_col] - frame["_start"]).dt.days
    X["month"] = frame[snap_col].dt.month
    return X

def snapshots(df, spec, today, max_days=365):
    d = df.copy()
    d["_start"] = pd.to_datetime(d[spec["start_col"]], errors="coerce")
    d["_end"] = pd.to_datetime(d[spec["end_col"]], errors="coerce")
    d = d[d._start.notna()]
    H = pd.Timedelta(days=int(spec["horizon_days"]))
    snaps = pd.date_range(end=today, periods=int((today - d._start.min()).days // 7), freq="7D")
    parts = []
    for s in snaps:
        m = (d._start <= s) & (d._end.isna() | (d._end > s)) & (d._start > s - pd.Timedelta(days=max_days))
        x = d[m].copy(); x["_snap"] = s; parts.append(x)
    S = pd.concat(parts, ignore_index=True)
    S["_y"] = ((S[spec["outcome_col"]].astype(str).str.upper() == spec["outcome_value"].upper()) & (S._end <= S._snap + H)).astype(int)
    S["_labelled"] = S._snap + H <= today
    return S

def _encode(Xtr, Xte):
    cats = [c for c in Xtr.columns if is_text(Xtr[c])]
    for c in cats:
        top = Xtr[c].value_counts().index[:40]
        mp = {v: i for i, v in enumerate(top)}
        Xtr[c] = Xtr[c].map(mp).fillna(len(top)).astype(int)
        Xte[c] = Xte[c].map(mp).fillna(len(top)).astype(int)
    for c in Xtr.columns:
        if c.endswith("_age_days"):  # fill blanks so a missing date can't stand in for the outcome
            med = Xtr[c].median(); Xtr[c] = Xtr[c].fillna(med); Xte[c] = Xte[c].fillna(med)
    return Xtr, Xte, [Xtr.columns.get_loc(c) for c in cats]

def forecast(df, spec, today, dcols, engine="tabpfn", max_train=None, cache_dir=".sprig_cache"):
    S = snapshots(df, spec, today)
    open_ = S[S._snap == today].copy(); open_["_rid"] = range(len(open_))
    con = duckdb.connect(); con.register("o", open_[[c for c in df.columns] + ["_rid"]])
    ids = con.execute(f"SELECT _rid FROM o WHERE ({spec['score_where']}) AND NOT ({spec['exclude_where']})").fetchdf()._rid
    score = open_[open_._rid.isin(ids)]
    allow = con.execute(f"SELECT count(*) FROM o WHERE NOT ({spec['exclude_where']})").fetchone()[0]
    L = S[S._labelled]
    if max_train: L = L.sort_values("_snap").tail(max_train)
    feats = [c for c in spec["features"] if c in df.columns]
    Xtr, Xte, cat_idx = _encode(_feat(L, feats, "_snap", dcols), _feat(score, feats, "_snap", dcols))
    key = hashlib.sha1(json.dumps([len(df), str(today), spec, engine, max_train], sort_keys=True, default=str).encode()).hexdigest()[:16]
    os.makedirs(cache_dir, exist_ok=True); cf = os.path.join(cache_dir, key + ".json")
    t = time.time(); cached = os.path.exists(cf)
    if len(score) == 0:
        p = np.array([])
    elif cached:
        p = np.array(json.load(open(cf))["p"])
    elif engine == "tabpfn":
        from tabpfn_client import set_access_token, TabPFNClassifier
        set_access_token(os.environ["TABPFN_ACCESS_TOKEN"])
        m = TabPFNClassifier(categorical_features_indices=cat_idx, ignore_pretraining_limits=True)
        m.fit(Xtr, L._y.values); p = m.predict_proba(Xte)[:, 1]
    else:
        import lightgbm as lgb
        m = lgb.LGBMClassifier(n_estimators=300, learning_rate=.05, num_leaves=31, min_child_samples=40, verbose=-1)
        m.fit(Xtr, L._y.values); p = m.predict_proba(Xte)[:, 1]
    secs = time.time() - t
    if len(score) and not cached: json.dump({"p": list(map(float, p))}, open(cf, "w"))
    score = score.assign(p=p).sort_values("p", ascending=False)
    return {"engine": engine, "cached": cached, "seconds": secs, "n_train": len(L), "n_features": Xtr.shape[1],
            "base_rate": float(L._y.mean()), "n_scored": len(score), "n_open_waiting": int(allow),
            "rows": score.drop(columns=[c for c in score.columns if c.startswith("_")]).head(15).to_dict("records")}

def estimate(df, spec, today, dcols, max_train=None):
    from tabpfn_client import set_access_token, estimate_cost
    set_access_token(os.environ["TABPFN_ACCESS_TOKEN"])
    S = snapshots(df, spec, today); L = S[S._labelled]
    if max_train: L = L.sort_values("_snap").tail(max_train)
    feats = [c for c in spec["features"] if c in df.columns]
    Xtr, Xte, _ = _encode(_feat(L, feats, "_snap", dcols), _feat(S[S._snap == today], feats, "_snap", dcols))
    return estimate_cost(Xtr, Xte).estimated_cost
