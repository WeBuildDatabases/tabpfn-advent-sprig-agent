"""Sprig: question + table in, answer out. Data check -> route (Jev, Claude fallback) -> lookup / TabPFN-4 forecast / ask / explain."""
import json, os, time
from .check import load, check, date_columns, as_of
from .route import route
from .lookup import lookup
from .forecast import plan, forecast
from .llm import claude_json

ANSWER = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"], "additionalProperties": False}
VOICE = ("You are Sprig, a helpful elf who answers questions about a shelter's (or any) records. Write 1 to 4 plain sentences. "
         "Never invent numbers: use only the results given. For forecasts, give the odds as a percentage and name the engine: "
         "'TabPFN-4' when engine is tabpfn, 'the offline test model' when it is lgbm. Add that the odds are best read as a ranking. "
         "Mention the base rate only if it helps, and call it the share of all past waiting animals adopted in that window. Do not comment on which engine was used beyond naming it. For clarify, ask one specific question. "
         "For missing, say which data would be needed. "
         "Start with one short sentence on why Sprig routed the question this way, from route_explanation. "
         "For forecasts, also give: the uncertainty (the check model's odds as a second opinion, or the expected count with its 90% range "
         "for group questions), and the one or two features that mattered most for that record, saying they come from a check model. "
         "If the forecast was stopped for cost, say so and give the credit quote.")

NAMES = {"lookup": "look it up", "predict": "make a prediction", "clarify": "ask you first", "missing": "say what's missing"}

def explain(r, facts):
    """Plain-language reason for the route, built from the data check and the routers' own outputs."""
    bits = []
    for d in facts.get("dates", []):
        bits.append(f"'{d['text']}' is {d['relation']} the data's last date ({facts['today']})")
    for m in facts.get("matches", []):
        if "name" in m:
            bits.append(f"'{m['name']}' matches {m['n']} record(s), {m['open']} still open")
        else:
            bits.append(f"ID {m['id']} {'is in' if m['n'] else 'is not in'} the table")
    facts_txt = ("; ".join(bits) + ". ") if bits else ""
    if r["by"] == "jev":
        alt = sorted(((v, k) for k, v in (r.get("jev_probs") or {}).items() if k != r["route"]), reverse=True)
        runner = f" (next best: {NAMES[alt[0][1]]}, {alt[0][0]:.0%})" if alt else ""
        return f"{facts_txt}Jev chose '{NAMES[r['route']]}' and was {r['jev_conf']:.0%} confident{runner}."
    lead = f"Jev leaned '{NAMES[r['jev']]}' but was only {r['jev_conf']:.0%} confident, so Claude decided. " if r.get("jev") else ""
    return f"{facts_txt}{lead}Claude chose '{NAMES[r['route']]}': {r['reason']}"

def ask(path, question, engine="tabpfn", max_train=None, budget=60_000, log=print):
    t0 = time.time(); trace = {"question": question, "file": os.path.basename(path)}
    df = load(path)
    state, facts = check(df, question, os.path.basename(path)); trace["check"] = facts
    log("check:", state.replace("\n", " | "))
    r = route(state, question); trace["route"] = r
    log((f"jev: {r['jev']} ({r['jev_conf']:.0%}, {r['jev_ms']} ms)" if r["jev"] else "jev: skipped (no TYPESAFE_API_KEY)") + (f" -> claude: {r['route']} ({r['claude_ms']} ms)" if r['by'] == 'claude' else ""))
    r["explanation"] = explain(r, facts); log("why:", r["explanation"])
    result = None
    if r["route"] == "lookup":
        result = lookup(df, state, question); log("sql:", result["sql"])
    elif r["route"] == "predict":
        dcols = date_columns(df); today = as_of(df, dcols)
        end_col = next((c for c in dcols if 'outcome' in c or 'end' in c), None)
        import hashlib
        pk = os.path.join(".sprig_cache", "plan_" + hashlib.sha1(f"{question}|{len(df)}|{today}".encode()).hexdigest()[:16] + ".json")
        if os.path.exists(pk):
            spec = json.load(open(pk))
        else:
            spec, _ = plan(df, state, question, end_col); os.makedirs(".sprig_cache", exist_ok=True); json.dump(spec, open(pk, "w"))
        trace["spec"] = spec
        log("forecast:", spec["target_text"], "| features:", ", ".join(spec["features"]), "| dropped:", ", ".join(d["col"] for d in spec["dropped"]))
        if not 0 < int(spec["horizon_days"]) <= 366:  # a past or far-off date: the answer is in the records, not a forecast
            log(f"guard: horizon of {spec['horizon_days']} days makes no sense for a forecast; looking it up instead")
            r["route"] = "lookup"; r["explanation"] += " Sprig's guard switched it to a lookup because the date has already passed."
            result = lookup(df, state, question); log("sql:", result["sql"])
    if r["route"] == "predict":
        result = forecast(df, spec, today, dcols, engine=engine, max_train=max_train, budget=budget)
        fc = result["fit_check"]
        log(f"fit check: {fc['task']}, {fc['train_rows']:,} training rows x {fc['features']} features, {fc['rows_to_score']} to score"
            + "".join(" | " + n for n in fc["notes"]))
        if result.get("stopped"):
            log("stopped:", result["message"])
        else:
            log(f"{engine}: scored {result['n_scored']} in {result['seconds']:.1f} s" + (" (cached)" if result["cached"] else "")
                + (f", quote {result['credit_quote']:,} credits" if result.get("credit_quote") else ""))
            if result.get("count_interval"):
                ci = result["count_interval"]; log(f"expected: {ci['expected']} of {result['n_scored']} (90% range {ci['low']} to {ci['high']})")
            for row in result["rows"][:3]:
                tops = ", ".join(f"{w['feature']}={w['value']} ({w['push']})" for w in (row.get("why") or []))
                log(f"  {row.get('name') or row.get('id') or ''}: {row['p']:.0%} (check model {row['p_check_model']:.0%}); mattered: {tops}")
    payload = json.dumps({"route": r["route"], "route_explanation": r["explanation"], "router_reason": r["reason"], "check": facts, "result": result}, default=str)[:12000]
    a, _ = claude_json(VOICE, f"Question: {question}\n\nWhat Sprig found:\n{payload}", ANSWER, max_tokens=1500)
    trace.update(result=result, answer=a["answer"], seconds=time.time() - t0)
    return trace
