"""
Natural-language query router (plan §10).

One LLM call classifies the question into one of three paths:
  analytics -> the answer is a number/aggregation  -> text-to-SQL, run it
  semantic  -> the answer is qualitative ("why...") -> RAG over reviews
  hybrid    -> filter with SQL, then RAG on the filtered set

Phase 2 replaces this hand-rolled router with a LangGraph graph.
"""
import os
import sys
import json

from openai import OpenAI

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
import config
from src.db import get_conn
from src import rag

client = OpenAI(api_key=config.OPENAI_API_KEY)

# Schema description handed to the model for text-to-SQL.
SCHEMA_HINT = f"""
Table reviews(review_id, app_id, review_text, rating int 1-5, review_date,
  app_version, helpful_votes, developer_response,
  sentiment_label in {config.SENTIMENT_LABELS},
  issue_category in {config.ISSUE_CATEGORIES},
  specific_issue text, product_mentioned text,
  intent in {config.INTENTS}, urgency in {config.URGENCIES})
Table apps(app_id, app_name, package_name, app_type, overall_rating, total_ratings)
Join reviews.app_id = apps.app_id.
"""


def classify(question):
    """Return 'analytics', 'semantic', or 'hybrid'."""
    resp = client.chat.completions.create(
        model=config.LLM_MODEL,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content":
                'Classify the question. Return JSON {"path": "analytics|semantic|hybrid"}. '
                'analytics = countable/aggregate (how many, average, top N). '
                'semantic = qualitative reasoning (why, what do users feel). '
                'hybrid = needs a filter AND reasoning (e.g. compare complaints between two apps).'},
            {"role": "user", "content": question},
        ],
    )
    return json.loads(resp.choices[0].message.content).get("path", "semantic")


def _text_to_sql(question, app_id=None):
    """Ask the model for a single SELECT, then sanity-check it."""
    scope = f"Only consider app_id = {app_id}." if app_id else ""
    resp = client.chat.completions.create(
        model=config.LLM_MODEL,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content":
                f"Write ONE PostgreSQL SELECT query answering the question. {SCHEMA_HINT} "
                f"{scope} Return JSON {{\"sql\": \"...\"}}. SELECT only, no writes."},
            {"role": "user", "content": question},
        ],
    )
    sql = json.loads(resp.choices[0].message.content).get("sql", "").strip().rstrip(";")
    # Safety guard: refuse anything that isn't a plain SELECT.
    low = sql.lower()
    if not low.startswith("select") or any(w in low for w in
            ("insert", "update", "delete", "drop", "alter", "truncate", ";")):
        raise ValueError("Generated query was not a safe SELECT.")
    return sql


def _run_analytics(question, app_id=None):
    sql = _text_to_sql(question, app_id)
    conn = get_conn()
    with conn.cursor() as cur:
        cur.execute(sql)
        cols = [c[0] for c in cur.description]
        rows = cur.fetchall()
    conn.close()
    return {"path": "analytics", "sql": sql, "columns": cols, "rows": rows}


def ask(question, app_id=None):
    """Top-level entry point used by the dashboard."""
    path = classify(question)

    if path == "analytics":
        try:
            return _run_analytics(question, app_id)
        except Exception as e:
            # If SQL generation fails, fall back to qualitative answering.
            path = "semantic"

    if path == "hybrid":
        # Pull negative reviews (the usual "complaints" intent) then reason over them.
        result = rag.answer(question, app_id=app_id, sentiment="negative")
        result["path"] = "hybrid"
        return result

    # semantic (default)
    result = rag.answer(question, app_id=app_id)
    result["path"] = "semantic"
    return result


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "How many negative reviews mention crashes?"
    print(json.dumps(ask(q), indent=2, default=str))
