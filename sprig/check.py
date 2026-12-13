"""Deterministic data check: facts about the file and the question, computed before any model routes it."""
import re
import pandas as pd

def is_text(s):
    """True for text columns under pandas 2 (object) and pandas 3 (str)."""
    return pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)

MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August',
          'September', 'October', 'November', 'December']
STOP = {'Will', 'Was', 'Which', 'How', 'What', 'Is', 'Are', 'Did', 'Does', 'Has', 'Who', 'When',
        'Christmas', 'Eve', 'New', 'Year', 'The', 'A', 'An', *MONTHS}

def load(path):
    df = pd.read_csv(path, low_memory=False)
    df = df.drop(columns=[c for c in df.columns if c.startswith(':@')])
    return df

def date_columns(df):
    out = []
    for c in df.columns:
        if is_text(df[c]) and re.search(r'date|time|_at$|dob|birth', c, re.I):
            if pd.to_datetime(df[c].dropna().head(200), errors='coerce').notna().mean() > .9:
                out.append(c)
    return out

def as_of(df, dcols):
    """'Today' for the file: the latest date found in any date column (birth dates excluded)."""
    m = [pd.to_datetime(df[c], errors='coerce').max() for c in dcols if not re.search('birth|dob', c, re.I)]
    return max(x for x in m if pd.notna(x)).normalize()

def resolve_dates(q, today):
    y = today.year
    found = []
    if re.search(r'christmas eve', q, re.I): found.append(("Christmas Eve", pd.Timestamp(y, 12, 24)))
    elif re.search(r'christmas', q, re.I): found.append(("Christmas", pd.Timestamp(y, 12, 25)))
    if re.search(r"new year'?s eve", q, re.I): found.append(("New Year's Eve", pd.Timestamp(y, 12, 31)))
    for d, m in re.findall(r'\b(\d{1,2}) (' + '|'.join(MONTHS) + r')\b', q):
        found.append((f"{d} {m}", pd.Timestamp(y, MONTHS.index(m) + 1, int(d))))
    for m, d in re.findall(r'\b(' + '|'.join(MONTHS) + r') (\d{1,2})(?:st|nd|rd|th)?\b(?! ?\d{3})', q):
        found.append((f"{m} {d}", pd.Timestamp(y, MONTHS.index(m) + 1, int(d))))
    for m, yy in re.findall(r'\b(' + '|'.join(MONTHS) + r') (\d{4})\b', q):
        found.append((f"{m} {yy} (whole month)", pd.Timestamp(int(yy), MONTHS.index(m) + 1, 1)))
    if re.search(r'next week', q, re.I): found.append(("next week", today + pd.Timedelta(days=7)))
    return found

def check(df, question, path_label):
    dcols = date_columns(df)
    today = as_of(df, dcols)
    facts = {"rows": len(df), "today": str(today.date()), "date_columns": dcols, "matches": [], "dates": []}
    lines = [f"File {path_label}: {len(df)} rows. The data runs through {today.date()}, which is today.",
             "Columns: " + ", ".join(f"{c} ({df[c].dtype})" for c in df.columns)]
    end_col = next((c for c in dcols if re.search('outcome|end|exit|left|close', c, re.I)), None)
    name_col = next((c for c in df.columns if c.lower() == 'name'), None)
    id_col = next((c for c in df.columns if c.lower() in ('id', 'animal_id', 'animalid')), None)
    if name_col:
        names = df[name_col].fillna('').astype(str).str.lstrip('*').str.title()
        for w in sorted(set(re.findall(r"\b[A-Z][a-z]+\b", question)) - STOP):
            hit = names == w
            if hit.any():
                waiting = int(df.loc[hit, end_col].isna().sum()) if end_col else 0
                facts["matches"].append({"name": w, "n": int(hit.sum()), "open": waiting})
                lines.append(f"'{w}' matches {int(hit.sum())} record(s); {waiting} still open (no {end_col} yet).")
                start_col = next((c for c in dcols if re.search('intake|start|open|created', c, re.I)), None)
                if int(hit.sum()) == 1 and start_col and end_col:
                    r0 = df.loc[hit].iloc[0]
                    st = str(r0[start_col])[:10]
                    if pd.isna(r0[end_col]):
                        lines.append(f"'{w}' started on {st} and is still open today: no outcome has happened yet, "
                                     f"so any past period shows no outcome for it.")
                    else:
                        lines.append(f"'{w}' started on {st} and ended on {str(r0[end_col])[:10]}.")
    if id_col:
        for aid in re.findall(r"\b[A-Z]\d{5,7}\b", question):
            hit = df[id_col] == aid
            facts["matches"].append({"id": aid, "n": int(hit.sum())})
            lines.append(f"ID {aid}: {'found' if hit.any() else 'not found in the table'}"
                         + (f", {int(df.loc[hit, end_col].isna().sum())} open record(s)." if hit.any() and end_col else "."))
    for label, d in resolve_dates(question, today):
        rel = 'before' if d < today else 'after'
        facts["dates"].append({"text": label, "date": str(d.date()), "relation": rel})
        lines.append(f"Date check: '{label}' means {d.date()}, which is {rel} the data's last date.")
    return "\n".join(lines), facts
