"""Prototype router: data probe -> Jev (with Claude fallback) ; also Claude-alone and keyword baselines."""
import json, os, re, sys, time, urllib.request
import pandas as pd

ROUTES = {
    "lookup": "The answer is already in the table: it can be read, counted or aggregated from rows dated on or before the data's last date.",
    "predict": "The answer concerns an outcome that has not happened yet as of the data's last date (a future date, an animal or item still waiting), and the table has the history needed to learn it.",
    "clarify": "The question is ambiguous: it names something that matches several rows, or it could mean either a past fact or a forecast, or it has no clear measurable target.",
    "missing": "Neither the table nor a prediction from it can answer: the needed column does not exist, or the thing named is not in the table at all.",
}
AS_OF = {"shelter_2024.csv": "2024-12-18", "toys_sales.csv": "2026-12-20", "toys_stock.csv": "2026-12-20"}

def probe(path, question):
    """Deterministic facts about the file and the question, given to the router."""
    df = pd.read_csv(path)
    f = os.path.basename(path)
    lines = [f"File {f}: {len(df)} rows. The data runs through {AS_OF[f]}, which is today.",
             "Columns: " + ", ".join(f"{c} ({str(df[c].dtype)})" for c in df.columns)]
    if "name" in df.columns:
        names = df.name.fillna("").str.lstrip("*")
        for w in set(re.findall(r"\b[A-Z][a-z]+\b", question)):
            n = (names == w).sum()
            if n:
                sub = df[names == w]
                waiting = sub.outcome_type.isna().sum()
                lines.append(f"'{w}' matches {n} animal(s); {waiting} still in care with no outcome yet.")
        for aid in re.findall(r"\bA\d{6}\b", question):
            lines.append(f"Animal ID {aid}: {'found' if (df.animal_id == aid).any() else 'not found in the table'}.")
    if "toy" in df.columns:
        lines.append("Toys: " + ", ".join(sorted(df.toy.unique())))
    return "\n".join(lines)

def keyword(question):
    return "predict" if re.search(r"\b(will|likely|odds|chance|chances|predict|forecast|soon|next week|going to)\b", question, re.I) else "lookup"

def _post(url, body, headers):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"content-type": "application/json", **headers})
    for k in range(4):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except Exception as e:
            if k == 3: raise
            time.sleep(2 * (k + 1))

def jev(state, question):
    body = {"model": "jev-latest", "state": state + "\n\nQuestion: " + question,
            "questions": {"route": {"type": "choice",
                                    "instructions": "Decide how a data assistant should handle the user's question about this table. Compare any date in the question with the data's last date, and use the entity matches listed.",
                                    "criteria": ROUTES}}}
    r = _post("https://api.typesafe.ai/v1/systemone", body, {"authorization": "Bearer " + os.environ["TYPESAFE_API_KEY"]})
    a = r["answers"]["route"]
    return a["choice"], a.get("confidence"), a.get("probabilities")

def claude(state, question, model="claude-sonnet-5-5"):
    schema = {"type": "object", "properties": {"route": {"type": "string", "enum": list(ROUTES)}, "reason": {"type": "string"}},
              "required": ["route", "reason"], "additionalProperties": False}
    sys_p = "You route questions about a table. Routes:\n" + "\n".join(f"- {k}: {v}" for k, v in ROUTES.items()) + \
            "\nCompare any date in the question with the data's last date, and use the entity matches listed. Give a one-sentence reason."
    body = {"model": model, "max_tokens": 800, "system": sys_p,
            "messages": [{"role": "user", "content": state + "\n\nQuestion: " + question}],
            "output_config": {"format": {"type": "json_schema", "schema": schema}}}
    r = _post("https://api.anthropic.com/v1/messages", body, {"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"})
    txt = "".join(b.get("text", "") for b in r["content"])
    d = json.loads(txt)
    return d["route"], d["reason"], r.get("usage", {})

if __name__ == "__main__":
    st = probe(sys.argv[1], sys.argv[2]); print(st)
    print("keyword:", keyword(sys.argv[2]))
    print("jev:", jev(st, sys.argv[2]))
    print("claude:", claude(st, sys.argv[2]))
