"""
Database layer: connect to Postgres, register pgvector, create the schema.

Two tables (plan §7):
  apps     - one row per app (metadata, scraped once)
  reviews  - one row per review (scraped fields + LLM-enriched fields + embedding)
"""
import sys
import os

import psycopg2
from pgvector.psycopg2 import register_vector

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
import config


def get_conn():
    """Open a connection and make the `vector` type usable from Python."""
    conn = psycopg2.connect(**config.DB)
    # Make sure the extension exists before registering the type adapter.
    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
    conn.commit()
    register_vector(conn)
    return conn


# --- Schema -----------------------------------------------------------------

SCHEMA_SQL = f"""
CREATE TABLE IF NOT EXISTS apps (
    app_id           SERIAL PRIMARY KEY,
    app_name         TEXT NOT NULL,
    package_name     TEXT UNIQUE NOT NULL,
    app_type         TEXT,
    developer        TEXT,
    overall_rating   REAL,
    total_ratings    BIGINT,
    last_ingested_at TIMESTAMP DEFAULT now()
);

CREATE TABLE IF NOT EXISTS reviews (
    review_id          TEXT PRIMARY KEY,
    app_id             INTEGER REFERENCES apps(app_id),
    review_text        TEXT,
    rating             INTEGER,
    review_date        TIMESTAMP,
    app_version        TEXT,
    helpful_votes      INTEGER,
    developer_response TEXT,
    -- LLM-enriched fields (filled by enrich.py) --
    sentiment_label    TEXT,
    sentiment_score    REAL,
    issue_category     TEXT,
    specific_issue     TEXT,
    product_mentioned  TEXT,
    intent             TEXT,
    urgency            TEXT,
    -- local MiniLM embedding (filled by embed.py) --
    embedding          vector({config.EMBED_DIM})
);

CREATE INDEX IF NOT EXISTS idx_reviews_app  ON reviews(app_id);
CREATE INDEX IF NOT EXISTS idx_reviews_date ON reviews(review_date);
"""

# Approximate-nearest-neighbour index for fast vector search.
# Created separately because ivfflat needs at least some rows to train well;
# we build it after data is loaded (see embed.py).
VECTOR_INDEX_SQL = """
CREATE INDEX IF NOT EXISTS idx_reviews_embedding
ON reviews USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);
"""


def init_db():
    """Create the extension + tables. Safe to run repeatedly."""
    conn = get_conn()
    with conn.cursor() as cur:
        cur.execute(SCHEMA_SQL)
    conn.commit()
    conn.close()
    print("DB ready: tables 'apps' and 'reviews' created (if not already there).")


if __name__ == "__main__":
    init_db()
