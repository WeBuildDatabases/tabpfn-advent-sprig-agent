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

# Sprig's guard for TabPFN-4 runs. Larger tables still run (ignore_pretraining_limits), but Sprig says so.
MAX_ROWS = int(os.environ.get("SPRIG_MAX_ROWS", 50_000))
MAX_FEATURES = int(os.environ.get("SPRIG_MAX_FEATURES", 500))

def fit_check(Xtr, y, Xte):
    """Does this job suit TabPFN-4? Returns the task type and plain-language notes; raises if there is nothing to learn."""
    k = int(pd.Series(y).nunique())
    if k < 2:
        raise ValueError("every past record has the same outcome, so there is nothing to learn")
    task = "binary classification" if k == 2 else ("multiclass classification" if k <= 10 else "regression")
    notes = []
    if len(Xtr) > MAX_ROWS:
        notes.append(f"{len(Xtr):,} training rows is above Sprig's {MAX_ROWS:,}-row guard; TabPFN-4 runs with "
                     "ignore_pretraining_limits. Pass --max-train to stay under it and spend fewer credits.")
    if Xtr.shape[1] > MAX_FEATURES:
        raise ValueError(f"{Xtr.shape[1]} columns is above the {MAX_FEATURES}-column guard")
    rate = float(np.mean(y))
    if rate < 0.01:
        notes.append(f"the outcome is rare ({rate:.1%} of past rows), so odds will be small and noisy")
    if len(Xte) == 0:
        notes.append("no open records match the question, so there is nothing to score")
    return {"task": task, "classes": k, "train_rows": len(Xtr), "features": int(Xtr.shape[1]),
            "rows_to_score": len(Xte), "base_rate": rate, "notes": notes}

def _surrogate(Xtr, y, Xte, cat_idx, raw_te):
    """A LightGBM check model on the same rows: a second opinion on each record's odds and which features moved them.
    TabPFN-4 does not return feature attributions, so Sprig labels these as coming from the check model."""
    import lightgbm as lgb
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=.05, num_leaves=31, min_child_samples=40, verbose=-1)
    m.fit(Xtr, y, categorical_feature=cat_idx or "auto")
    if len(Xte) == 0:
        return np.array([]), [], {}
    p = m.predict_proba(Xte)[:, 1]
    contrib = m.booster_.predict(Xte, pred_contrib=True)
    cols = list(Xtr.columns); why = []
    for i in range(len(Xte)):
        c = contrib[i][:-1]; top = np.argsort(-np.abs(c))[:3]
        why.append([{"feature": cols[j], "value": str(raw_te.iloc[i][cols[j]]), "push": "up" if c[j] > 0 else "down",
                     "log_odds": round(float(c[j]), 2)} for j in top])
    g = pd.Series(m.booster_.feature_importance("gain"), cols)
    return p, why, (g / g.sum()).sort_values(ascending=False).head(6).round(3).to_dict()

def _count_interval(p, z=1.645):
    """90% interval for how many of the scored records get the outcome, treating each as its own coin flip."""
    mu = float(np.sum(p)); sd = float(np.sqrt(np.sum(p * (1 - p))))
    return {"expected": round(mu, 1), "low": max(0, int(np.floor(mu - z * sd))), "high": min(len(p), int(np.ceil(mu + z * sd)))}

def forecast(df, spec, today, dcols, engine="tabpfn", max_train=None, budget=60_000, cache_dir=".sprig_cache"):
    S = snapshots(df, spec, today)
    open_ = S[S._snap == today].copy(); open_["_rid"] = range(len(open_))
    con = duckdb.connect(); con.register("o", open_[[c for c in df.columns] + ["_rid"]])
    ids = con.execute(f"SELECT _rid FROM o WHERE ({spec['score_where']}) AND NOT ({spec['exclude_where']})").fetchdf()._rid
    score = open_[open_._rid.isin(ids)]
    allow = con.execute(f"SELECT count(*) FROM o WHERE NOT ({spec['exclude_where']})").fetchone()[0]
    L = S[S._labelled]
    if max_train: L = L.sort_values("_snap").tail(max_train)
    feats = [c for c in spec["features"] if c in df.columns]
    raw_te = _feat(score, feats, "_snap", dcols)
    Xtr, Xte, cat_idx = _encode(_feat(L, feats, "_snap", dcols), raw_te.copy())
    fit = fit_check(Xtr, L._y.values, Xte)
    key = hashlib.sha1(json.dumps([len(df), str(today), spec, engine, max_train], sort_keys=True, default=str).encode()).hexdigest()[:16]
    os.makedirs(cache_dir, exist_ok=True); cf = os.path.join(cache_dir, key + ".json")
    t = time.time(); cached = os.path.exists(cf); quote = None
    if len(score) == 0:
        p = np.array([])
    elif cached:
        p = np.array(json.load(open(cf))["p"])
    elif engine == "tabpfn":
        from tabpfn_client import set_access_token, estimate_cost, TabPFNClassifier
        set_access_token(os.environ["TABPFN_ACCESS_TOKEN"])
        quote = int(estimate_cost(Xtr, Xte).estimated_cost)
        if budget is not None and quote > budget:
            return {"engine": engine, "stopped": True, "credit_quote": quote, "budget": budget, "fit_check": fit,
                    "message": f"TabPFN-4 would cost about {quote:,} credits, over the {budget:,} budget. "
                               "Rerun with --budget to allow it, or --max-train to shrink it."}
        m = TabPFNClassifier(categorical_features_indices=cat_idx, ignore_pretraining_limits=len(Xtr) > MAX_ROWS)
        m.fit(Xtr, L._y.values); p = m.predict_proba(Xte)[:, 1]
    else:
        import lightgbm as lgb
        m = lgb.LGBMClassifier(n_estimators=300, learning_rate=.05, num_leaves=31, min_child_samples=40, verbose=-1)
        m.fit(Xtr, L._y.values); p = m.predict_proba(Xte)[:, 1]
    secs = time.time() - t
    if len(score) and not cached: json.dump({"p": list(map(float, p))}, open(cf, "w"))
    p2, why, mattered = _surrogate(Xtr, L._y.values, Xte, cat_idx, raw_te)
    score = score.assign(p=p, p_check_model=p2 if len(p2) else p, _why=why if why else [None] * len(score))
    score = score.sort_values("p", ascending=False)
    rows = []
    for _, r in score.head(15).iterrows():
        d = {k: v for k, v in r.items() if not str(k).startswith("_")}
        d["why"] = r["_why"]; rows.append(d)
    return {"engine": engine, "cached": cached, "seconds": secs, "credit_quote": quote, "fit_check": fit,
            "n_train": len(L), "n_features": Xtr.shape[1], "base_rate": float(L._y.mean()),
            "n_scored": len(score), "n_open_waiting": int(allow),
            "count_interval": _count_interval(np.asarray(p)) if len(p) > 1 else None,
            "what_mattered_check_model": mattered, "rows": rows}

def estimate(df, spec, today, dcols, max_train=None):
    from tabpfn_client import set_access_token, estimate_cost
    set_access_token(os.environ["TABPFN_ACCESS_TOKEN"])
    S = snapshots(df, spec, today); L = S[S._labelled]
    if max_train: L = L.sort_values("_snap").tail(max_train)
    feats = [c for c in spec["features"] if c in df.columns]
    Xtr, Xte, _ = _encode(_feat(L, feats, "_snap", dcols), _feat(S[S._snap == today], feats, "_snap", dcols))
    return estimate_cost(Xtr, Xte).estimated_cost
