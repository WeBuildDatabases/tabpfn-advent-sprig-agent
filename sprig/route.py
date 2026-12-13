"""Route a question: Jev first, Claude when Jev is under the confidence bar."""
import os
from .llm import jev_choice, claude_json

ROUTES = {
    "lookup": "The answer is already in the table: it can be read, counted or aggregated from rows dated on or before the data's last date.",
    "predict": "The answer concerns an outcome that has not happened yet as of the data's last date (a future date, a record still open), and the table has the history needed to learn it.",
    "clarify": "The question is ambiguous: it names something that matches several records, or it could mean either a past fact or a forecast, or it has no clear measurable target.",
    "missing": "Neither the table nor a prediction from it can answer: the needed column does not exist, or the thing named is not in the table at all.",
}
BAR = 0.8

def route(state, question, bar=BAR):
    full = state + "\n\nQuestion: " + question
    if not os.environ.get("TYPESAFE_API_KEY"):  # no Jev key: Claude routes every question (91% in our benchmark)
        return _claude(full, {"jev": None, "jev_conf": 0.0, "jev_probs": None, "jev_ms": 0, "by": "jev", "route": None, "reason": None, "claude_ms": None})
    j, jc, jp, jm = jev_choice(full, "Decide how a data assistant should handle the user's question about this table. "
                               "Compare any date in the question with the data's last date, and use the matches listed.", ROUTES)
    out = {"jev": j, "jev_conf": jc, "jev_probs": jp, "jev_ms": jm, "by": "jev", "route": j, "reason": None, "claude_ms": None}
    if jc < bar:
        out = _claude(full, out)
    return out

def _claude(full, out):
    schema = {"type": "object", "properties": {"route": {"type": "string", "enum": list(ROUTES)}, "reason": {"type": "string"}},
              "required": ["route", "reason"], "additionalProperties": False}
    sys_p = ("You route questions about a table. Routes:\n" + "\n".join(f"- {k}: {v}" for k, v in ROUTES.items()) +
             "\nCompare any date in the question with the data's last date, and use the matches listed. "
             "A past date with a record still open means the answer is already in the table. Give a one-sentence reason.")
    r, cm = claude_json(sys_p, full, schema, max_tokens=800)
    out.update(by="claude", route=r["route"], reason=r["reason"], claude_ms=cm)
    return out
