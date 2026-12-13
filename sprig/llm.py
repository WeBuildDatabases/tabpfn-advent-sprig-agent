"""Thin HTTP clients for Jev (TypeSafe) and Claude (Anthropic Messages API)."""
import json, os, time, urllib.request

def _post(url, body, headers, tries=4):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json", **headers})
    for k in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r)
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(2 * (k + 1))

def jev_choice(state, instructions, criteria):
    """Ask Jev one multiple-choice question. Returns (choice, confidence, probabilities, ms)."""
    body = {"model": "jev-latest", "state": state,
            "questions": {"q": {"type": "choice", "instructions": instructions, "criteria": criteria}}}
    t = time.time()
    r = _post("https://api.typesafe.ai/v1/systemone", body,
              {"authorization": "Bearer " + os.environ["TYPESAFE_API_KEY"]})
    a = r["answers"]["q"]
    return a["choice"], a.get("confidence") or 0.0, a.get("probabilities"), int((time.time() - t) * 1000)

def claude_json(system, user, schema, model=None, max_tokens=1200):
    """Claude with a JSON-schema structured output. Returns (dict, ms)."""
    key = os.environ["ANTHROPIC_API_KEY"]
    body = {"model": model or os.environ.get("SPRIG_CLAUDE_MODEL", "claude-sonnet-5-5"),
            "max_tokens": max_tokens, "system": system,
            "messages": [{"role": "user", "content": user}],
            "output_config": {"format": {"type": "json_schema", "schema": schema}}}
    t = time.time()
    r = _post("https://api.anthropic.com/v1/messages", body,
              {"x-api-key": key, "anthropic-version": "2023-06-01"})
    txt = "".join(b.get("text", "") for b in r["content"])
    return json.loads(txt), int((time.time() - t) * 1000)
