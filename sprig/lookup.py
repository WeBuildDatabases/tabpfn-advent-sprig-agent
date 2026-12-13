"""Lookup route: Claude writes one read-only DuckDB query, Sprig runs it and shows the SQL."""
import duckdb
from .llm import claude_json

def lookup(df, state, question):
    schema = {"type": "object", "properties": {"sql": {"type": "string"}}, "required": ["sql"], "additionalProperties": False}
    sys_p = ("Write one DuckDB SELECT query over the table `t` that answers the question. Columns are as listed; "
             "date columns are stored as text, so cast them with CAST(col AS TIMESTAMP). Name matching is case-insensitive "
             "and may carry a leading '*'. Return at most 25 rows. SELECT only.")
    q, ms = claude_json(sys_p, state + "\n\nQuestion: " + question, schema, max_tokens=800)
    sql = q["sql"].strip().rstrip(";")
    if not sql.lower().lstrip("( \n").startswith(("select", "with")):
        raise ValueError("refusing non-SELECT SQL")
    con = duckdb.connect()
    con.register("t", df)
    res = con.execute(sql).fetchdf()
    return {"sql": sql, "rows": res.head(25).to_dict("records"), "n": len(res), "claude_ms": ms}
