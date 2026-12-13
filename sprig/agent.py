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
         "For missing, say which data would be needed.")

def ask(path, question, engine="tabpfn", max_train=None, log=print):
    t0 = time.time(); trace = {"question": question, "file": os.path.basename(path)}
    df = load(path)
    state, facts = check(df, question, os.path.basename(path)); trace["check"] = facts
    log("check:", state.replace("\n", " | "))
    r = route(state, question); trace["route"] = r
    log((f"jev: {r['jev']} ({r['jev_conf']:.0%}, {r['jev_ms']} ms)" if r["jev"] else "jev: skipped (no TYPESAFE_API_KEY)") + (f" -> claude: {r['route']} ({r['claude_ms']} ms)" if r['by'] == 'claude' else ""))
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
        result = forecast(df, spec, today, dcols, engine=engine, max_train=max_train)
        log(f"{engine}: trained on {result['n_train']} rows, scored {result['n_scored']} in {result['seconds']:.1f} s" + (" (cached)" if result["cached"] else ""))
    payload = json.dumps({"route": r["route"], "router_reason": r["reason"], "check": facts, "result": result}, default=str)[:12000]
    a, _ = claude_json(VOICE, f"Question: {question}\n\nWhat Sprig found:\n{payload}", ANSWER, max_tokens=600)
    trace.update(result=result, answer=a["answer"], seconds=time.time() - t0)
    return trace
