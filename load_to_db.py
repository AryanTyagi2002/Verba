"""
STEP 3 OF THE PIPELINE  (step 1 = scrape, step 2 = enrich)

Load an enriched reviews CSV into Postgres + pgvector. One store holds the structured
columns (scraped fields + LLM tags) AND a per-review embedding, tied by review_id.

SPEED: we embed ALL reviews in one pass, then bulk-insert the rows WITH their vectors
using execute_values (a few hundred rows per round-trip). This avoids the slow
one-UPDATE-per-review pattern, which was minutes of network latency against a cloud DB.

Use it two ways:
    python load_to_db.py                  # standalone, ICICI defaults
    from load_to_db import run; run(...)  # called by pipeline.py for any app
"""

import os
import json
import time
from pathlib import Path

from dotenv import load_dotenv
import pandas as pd
import psycopg2
from psycopg2.extras import execute_values
from pgvector.psycopg2 import register_vector
from sentence_transformers import SentenceTransformer

load_dotenv()

DB = {
    "host": os.getenv("DB_HOST", "localhost"),
    "port": os.getenv("DB_PORT", "5432"),
    "dbname": os.getenv("DB_NAME", "reviews"),
    "user": os.getenv("DB_USER", "reviews"),
    "password": os.getenv("DB_PASSWORD", "reviews"),
}

EMBED_MODEL = "all-MiniLM-L6-v2"     # local, free, 384-dim. MUST match ask.py
EMBED_DIM = 384
WRITE_PAGE = 200                     # rows per DB round-trip on the bulk insert

DEFAULT_PACKAGE = "com.csam.icici.bank.imobile"
DEFAULT_DIR = Path("Playstore_scraping/output")
DEFAULT_APP_NAME = "ICICI iMobile Pay"
DEFAULT_APP_TYPE = "Finance"


def get_conn(retries=4):
    """Connect with retries (Neon free tier auto-suspends and may drop the first try)."""
    dsn = os.getenv("DATABASE_URL")
    last = None
    for i in range(retries):
        try:
            conn = psycopg2.connect(dsn) if dsn else psycopg2.connect(**DB)
            break
        except psycopg2.OperationalError as e:
            last = e
            time.sleep(2 * (i + 1))
    else:
        raise last
    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
    conn.commit()
    register_vector(conn)
    return conn


SCHEMA_SQL = f"""
CREATE TABLE IF NOT EXISTS apps (
    app_id          SERIAL PRIMARY KEY,
    app_name        TEXT,
    package_name    TEXT UNIQUE NOT NULL,
    app_type        TEXT,
    category        TEXT,
    developer       TEXT,
    overall_rating  REAL,
    total_ratings   BIGINT,
    installs        TEXT,
    icon            TEXT,
    last_updated    TIMESTAMP DEFAULT now()
);

CREATE TABLE IF NOT EXISTS reviews (
    review_id          TEXT PRIMARY KEY,
    app_id             INTEGER REFERENCES apps(app_id),
    user_name          TEXT,
    rating             INTEGER,
    review_text        TEXT,
    review_date        TIMESTAMP,
    app_version        TEXT,
    thumbs_up_count    INTEGER,
    reply_content      TEXT,
    reply_date         TIMESTAMP,
    sentiment          TEXT,
    product_area       TEXT,
    product_confidence REAL,
    intent             TEXT,
    complaint_category TEXT,
    severity           TEXT,
    specific_issue     TEXT,
    embedding          vector({EMBED_DIM})
);

ALTER TABLE reviews ADD COLUMN IF NOT EXISTS product_confidence REAL;
ALTER TABLE apps ADD COLUMN IF NOT EXISTS icon TEXT;

CREATE INDEX IF NOT EXISTS idx_reviews_app     ON reviews(app_id);
CREATE INDEX IF NOT EXISTS idx_reviews_product ON reviews(product_area);
CREATE INDEX IF NOT EXISTS idx_reviews_date    ON reviews(review_date);
"""

VECTOR_INDEX_SQL = """
CREATE INDEX IF NOT EXISTS idx_reviews_embedding
ON reviews USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);
"""


def _int(v):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    try:
        return int(v)
    except (ValueError, TypeError):
        return None


def _float(v):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


def _str(v):
    if v is None or (isinstance(v, float) and pd.isna(v)) or v == "":
        return None
    return str(v)


def load_app(conn, package, app_name, app_type, meta):
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO apps (app_name, package_name, app_type, category, developer,
                              overall_rating, total_ratings, installs, icon, last_updated)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, now())
            ON CONFLICT (package_name) DO UPDATE SET
                app_name = EXCLUDED.app_name,
                overall_rating = EXCLUDED.overall_rating,
                total_ratings  = EXCLUDED.total_ratings,
                installs       = EXCLUDED.installs,
                icon           = EXCLUDED.icon,
                last_updated   = now()
            RETURNING app_id;
            """,
            (app_name, package, app_type, meta.get("genre"), meta.get("developer"),
             meta.get("score"), meta.get("ratings"), meta.get("installs"), meta.get("icon")),
        )
        app_id = cur.fetchone()[0]
    conn.commit()
    return app_id


def load_reviews(conn, df, app_id, vectors):
    """Bulk upsert rows WITH their embedding (one round-trip per WRITE_PAGE rows)."""
    rows = []
    for r, vec in zip(df.to_dict("records"), vectors):
        rows.append((
            r["review_id"], app_id, _str(r.get("user_name")), _int(r.get("score")),
            _str(r.get("review_text")), _str(r.get("review_date")),
            _str(r.get("app_version")), _int(r.get("thumbs_up_count")),
            _str(r.get("reply_content")), _str(r.get("reply_date")),
            _str(r.get("sentiment")), _str(r.get("product_area")),
            _float(r.get("product_confidence")), _str(r.get("intent")),
            _str(r.get("complaint_category")), _str(r.get("severity")),
            _str(r.get("specific_issue")), vec,
        ))
    with conn.cursor() as cur:
        execute_values(
            cur,
            """
            INSERT INTO reviews (
                review_id, app_id, user_name, rating, review_text, review_date,
                app_version, thumbs_up_count, reply_content, reply_date,
                sentiment, product_area, product_confidence, intent,
                complaint_category, severity, specific_issue, embedding
            ) VALUES %s
            ON CONFLICT (review_id) DO UPDATE SET
                sentiment          = EXCLUDED.sentiment,
                product_area       = EXCLUDED.product_area,
                product_confidence = EXCLUDED.product_confidence,
                intent             = EXCLUDED.intent,
                complaint_category = EXCLUDED.complaint_category,
                severity           = EXCLUDED.severity,
                specific_issue     = EXCLUDED.specific_issue,
                embedding          = EXCLUDED.embedding;
            """,
            rows,
            page_size=WRITE_PAGE,
        )
    conn.commit()
    return len(rows)


def run(package, metadata_json, enriched_csv, app_name, app_type="", verbose=True,
        progress=None):
    meta = json.loads(Path(metadata_json).read_text(encoding="utf-8"))
    df = pd.read_csv(enriched_csv, encoding="utf-8-sig")
    df = df[df["review_text"].notna() & (df["review_text"].str.strip() != "")].reset_index(drop=True)

    # embed in chunks so we can report progress (encoding is the slow part)
    if verbose:
        print(f"  embedding {len(df)} reviews with {EMBED_MODEL}...")
    model = SentenceTransformer(EMBED_MODEL)
    texts = df["review_text"].astype(str).tolist()
    vectors, CH = [], 512
    for i in range(0, len(texts), CH):
        # batch_size feeds many texts to the model at once; PyTorch already spreads
        # that math across CPU cores, so this is the real speed lever (not threads).
        vectors.extend(model.encode(texts[i:i + CH], batch_size=128,
                                    normalize_embeddings=True))
        if progress:
            progress(0.05 + 0.70 * min((i + CH) / max(len(texts), 1), 1.0), "embedding")

    if progress:
        progress(0.80, "loading into Postgres")
    conn = get_conn()
    with conn.cursor() as cur:
        cur.execute(SCHEMA_SQL)
    conn.commit()
    app_id = load_app(conn, package, app_name, app_type, meta)

    if verbose:
        print(f"  bulk-inserting {len(df)} rows ({WRITE_PAGE}/round-trip)...")
    n = load_reviews(conn, df, app_id, vectors)

    with conn.cursor() as cur:
        cur.execute(VECTOR_INDEX_SQL)
        # cache per-app stats so the landing page / /api/apps stay fast (no full scan)
        cur.execute("""
            UPDATE apps SET n_reviews = s.n, avg_rating = s.ar, pct_neg = s.pn
            FROM (SELECT COUNT(*) n, ROUND(AVG(rating)::numeric,2) ar,
                         ROUND(100.0*AVG((sentiment='negative')::int)) pn
                  FROM reviews WHERE app_id=%s) s
            WHERE apps.app_id=%s
        """, (app_id, app_id))
    conn.commit()
    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*), COUNT(embedding) FROM reviews;")
        total, embedded = cur.fetchone()
    conn.close()
    if progress:
        progress(1.0, "done")
    if verbose:
        print(f"  loaded/updated {n} reviews | DB now has {total} ({embedded} embedded)")
    return {"rows_in_csv": n, "db_total": total, "db_embedded": embedded}


def main():
    print("\n=== STEP 3: LOAD INTO POSTGRES + PGVECTOR ===")
    meta_json = DEFAULT_DIR / f"{DEFAULT_PACKAGE}_metadata.json"
    enriched = DEFAULT_DIR / f"{DEFAULT_PACKAGE}_reviews_enriched.csv"
    run(DEFAULT_PACKAGE, meta_json, enriched, DEFAULT_APP_NAME, DEFAULT_APP_TYPE)


if __name__ == "__main__":
    main()
