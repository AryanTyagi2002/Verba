"""
STEP 4 OF THE PIPELINE  (steps 1-3 = scrape, enrich, load_to_db)

The "brain": answer a natural-language question about the reviews.

One small LLM call (the ROUTER) decides how to answer:
  - analytics -> the answer is a number/aggregate -> write SQL, run it on Postgres
  - semantic  -> the answer is qualitative ("why...") -> vector search + LLM summary
  - hybrid    -> filter on a category AND reason over the text -> filtered vector search

Everything lives in one pgvector-Postgres, so even hybrid is a single SQL query
(category filter in WHERE + semantic ranking in ORDER BY embedding <=> query).

Run:
    python ask.py "what is the split of positive vs negative in UPI payments"
    python ask.py "why are users unhappy with UPI?"
    python ask.py "summarise the negative login complaints"
"""

import os
import sys
import json
import time

from dotenv import load_dotenv
import psycopg2
from pgvector.psycopg2 import register_vector
from sentence_transformers import SentenceTransformer
from openai import OpenAI

from taxonomy import SENTIMENTS, INTENTS, SEVERITIES, COMPLAINT_CATEGORIES, DEFAULT_PRODUCT_AREAS

# ============================================================
# CONFIG
# ============================================================

load_dotenv()

DB = {
    "host": os.getenv("DB_HOST", "localhost"),
    "port": os.getenv("DB_PORT", "5432"),
    "dbname": os.getenv("DB_NAME", "reviews"),
    "user": os.getenv("DB_USER", "reviews"),
    "password": os.getenv("DB_PASSWORD", "reviews"),
}

BASE_URL = "https://openrouter.ai/api/v1"
MODEL = "openai/gpt-4o-mini"
EMBED_MODEL = "all-MiniLM-L6-v2"     # MUST match the model used in load_to_db.py
TOP_K = 12                           # how many reviews to retrieve for semantic answers

client = OpenAI(base_url=BASE_URL, max_retries=4, timeout=30.0)  # auto-retry transient connection blips

# The product areas we allow as filters = the ones that ACTUALLY exist in the data.
# (Single source of truth: read straight from the DB, so nothing is hardcoded here.)
# SENTIMENTS / INTENTS / SEVERITIES / COMPLAINT_CATEGORIES come from taxonomy.py.
def _live_product_areas():
    try:
        dsn = os.getenv("DATABASE_URL")
        conn = psycopg2.connect(dsn) if dsn else psycopg2.connect(**DB)
        with conn.cursor() as cur:
            cur.execute("SELECT DISTINCT product_area FROM reviews "
                        "WHERE product_area IS NOT NULL ORDER BY 1")
            areas = [r[0] for r in cur.fetchall()]
        conn.close()
        return areas or DEFAULT_PRODUCT_AREAS
    except Exception:
        return DEFAULT_PRODUCT_AREAS

PRODUCT_AREAS = _live_product_areas()

# A short description of the tables, handed to the model for text-to-SQL.
SCHEMA_HINT = f"""
Table reviews(
  review_id text, app_id int, user_name text, rating int (1-5), review_text text,
  review_date timestamp, app_version text, thumbs_up_count int,
  sentiment text in {SENTIMENTS},
  product_area text in {PRODUCT_AREAS},
  intent text in {INTENTS},
  complaint_category text, severity text in {SEVERITIES}, specific_issue text)
Table apps(app_id int, app_name text, package_name text, overall_rating real, total_ratings bigint)
Join reviews.app_id = apps.app_id.
""".strip()

# ============================================================
# SHARED HELPERS
# ============================================================

def get_conn(retries=4):
    """Connect with retries (Neon free tier auto-suspends and may drop the first try)."""
    dsn = os.getenv("DATABASE_URL")
    last = None
    for i in range(retries):
        try:
            conn = psycopg2.connect(dsn) if dsn else psycopg2.connect(**DB)
            register_vector(conn)
            return conn
        except psycopg2.OperationalError as e:
            last = e
            time.sleep(2 * (i + 1))
    raise last


_embed_model = None

def embed(text):
    """Embed the question with the SAME model used to embed the reviews."""
    global _embed_model
    if _embed_model is None:
        _embed_model = SentenceTransformer(EMBED_MODEL)
    return _embed_model.encode([text], normalize_embeddings=True)[0]


def _llm_json(system, user):
    """One LLM call that must return a JSON object."""
    resp = client.chat.completions.create(
        model=MODEL, temperature=0,
        response_format={"type": "json_object"},
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": user}],
    )
    return json.loads(resp.choices[0].message.content)

# ============================================================
# 1. ROUTER  -> analytics | semantic | hybrid
# ============================================================

def route(question):
    out = _llm_json(
        'Classify the user question into one path. Return JSON {"path": "..."}.\n'
        'analytics = the answer is countable/aggregate (how many, %, "split", average, '
        'top N, trend, compare apps).\n'
        'semantic = the answer is qualitative (why, what do users feel, summarise).\n'
        'hybrid = needs a category filter AND reasoning over the text '
        '(e.g. "summarise the NEGATIVE UPI reviews").',
        question,
    )
    path = out.get("path", "semantic")
    return path if path in ("analytics", "semantic", "hybrid") else "semantic"

# ============================================================
# 2. ANALYTICS  -> text-to-SQL -> run
# ============================================================

def text_to_sql(question, app_id=None):
    scope = f"IMPORTANT: only consider rows WHERE app_id = {int(app_id)} (add it to the WHERE)." if app_id else ""
    out = _llm_json(
        f"Write ONE PostgreSQL SELECT that answers the question.\n{SCHEMA_HINT}\n{scope}\n"
        'Return JSON {"sql": "..."}. SELECT only. No writes, no semicolons.',
        question,
    )
    sql = out.get("sql", "").strip().rstrip(";")
    low = sql.lower()
    # safety guard: only allow a single plain SELECT
    if not low.startswith("select") or ";" in sql or any(
            w in low for w in ("insert", "update", "delete", "drop",
                               "alter", "truncate", "grant", "create")):
        raise ValueError("Generated query was not a safe SELECT.")
    return sql


def run_sql(sql):
    conn = get_conn()
    with conn.cursor() as cur:
        cur.execute(sql)
        cols = [c[0] for c in cur.description]
        rows = cur.fetchall()
    conn.close()
    return cols, rows

# ============================================================
# 3. SEMANTIC / HYBRID  -> (filtered) vector search -> LLM summary
# ============================================================

def extract_filters(question):
    """Pull category filters out of the question, validated against the allowed lists."""
    out = _llm_json(
        'Extract any category filters from the question as JSON with optional keys: '
        f'product_area (one of {PRODUCT_AREAS}), sentiment (one of {SENTIMENTS}), '
        f'intent (one of {INTENTS}), severity (one of {SEVERITIES}). '
        'Prefer FEWER filters. Do NOT set "intent" just because the user is asking a '
        'question - only set it if they explicitly want complaints/praise/requests. '
        'Omit a key unless clearly implied. Return {} if none.',
        question,
    )
    allowed = {"product_area": PRODUCT_AREAS, "sentiment": SENTIMENTS,
               "intent": INTENTS, "severity": SEVERITIES}
    return {k: v for k, v in out.items() if k in allowed and v in allowed[k]}


def retrieve(question, filters=None, k=TOP_K, app_id=None):
    """Top-k reviews by semantic similarity, optionally filtered by category columns."""
    qvec = embed(question)
    where = ["embedding IS NOT NULL"]
    params = []
    if app_id is not None:
        where.append("app_id = %s")
        params.append(int(app_id))
    for col, val in (filters or {}).items():
        where.append(f"{col} = %s")       # col is whitelisted, val is parameterised
        params.append(val)
    sql = f"""
        SELECT review_id, review_text, rating, sentiment, product_area,
               complaint_category, severity
        FROM reviews
        WHERE {' AND '.join(where)}
        ORDER BY embedding <=> %s
        LIMIT {int(k)}
    """
    params.append(qvec)
    conn = get_conn()
    with conn.cursor() as cur:
        cur.execute(sql, params)
        cols = [c[0] for c in cur.description]
        rows = [dict(zip(cols, r)) for r in cur.fetchall()]
    conn.close()
    return rows


def synthesise(question, reviews):
    """Ask the LLM to answer using only the retrieved reviews, with citations."""
    if not reviews:
        return "No matching reviews found."
    context = "\n".join(
        f"[{i+1}] (rating {r['rating']}, {r['sentiment']}, {r['product_area']}): {r['review_text']}"
        for i, r in enumerate(reviews)
    )
    resp = client.chat.completions.create(
        model=MODEL, temperature=0,
        messages=[
            {"role": "system", "content":
                "You are a product analyst. Answer the question using ONLY the numbered "
                "reviews as evidence. Be concise. Cite reviews like [1], [3]. If the "
                "reviews don't contain the answer, say so."},
            {"role": "user", "content": f"Question: {question}\n\nReviews:\n{context}"},
        ],
    )
    return resp.choices[0].message.content

# ============================================================
# TOP-LEVEL ENTRY POINT
# ============================================================

def ask(question, app_id=None):
    path = route(question)

    if path == "analytics":
        try:
            sql = text_to_sql(question, app_id)
            cols, rows = run_sql(sql)
            return {"path": "analytics", "sql": sql, "columns": cols, "rows": rows}
        except Exception as e:
            path = "semantic"   # if SQL generation/validation fails, fall back

    filters = extract_filters(question) if path == "hybrid" else {}
    reviews = retrieve(question, filters, app_id=app_id)

    # Over-filtering guard: if the category filters matched nothing (common on sparse
    # data), drop them and fall back to plain semantic search so we still answer.
    relaxed = False
    if not reviews and filters:
        reviews = retrieve(question, {}, app_id=app_id)
        relaxed = True

    answer = synthesise(question, reviews)
    return {"path": path, "filters": filters, "relaxed": relaxed,
            "answer": answer, "sources": reviews}

# ============================================================
# CLI
# ============================================================

def main():
    question = " ".join(sys.argv[1:]).strip()
    if not question:
        question = "what is the split of positive vs negative reviews in UPI payments"
    print(f"\nQ: {question}")
    res = ask(question)
    print(f"Route: {res['path']}\n")

    if res["path"] == "analytics":
        print("SQL:", res["sql"])
        print("\nResult:")
        print(" | ".join(str(c) for c in res["columns"]))
        for row in res["rows"]:
            print(" | ".join(str(v) for v in row))
    else:
        if res.get("filters"):
            print("Filters:", res["filters"])
        if res.get("relaxed"):
            print("(filters matched 0 reviews -> relaxed to semantic search)")
        print(res["answer"])
        print(f"\n({len(res['sources'])} reviews cited)")


if __name__ == "__main__":
    main()
