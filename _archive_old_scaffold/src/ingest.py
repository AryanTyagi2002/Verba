"""
Ingestion: scrape Play Store metadata + reviews, cache raw to disk, load into DB.

Flow per app:
  1. scrape app metadata  -> upsert into `apps`, get app_id
  2. scrape N reviews     -> cache to data/raw/<package>.json (so re-runs don't re-scrape)
  3. insert reviews into `reviews` (enrichment + embedding columns left NULL)
"""
import os
import sys
import json

from google_play_scraper import app as gp_app, reviews as gp_reviews, Sort
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
import config
from src.db import get_conn


def _scrape_reviews(package):
    """Pull up to MAX_REVIEWS_PER_APP newest reviews, paging through results."""
    collected = []
    token = None
    while len(collected) < config.MAX_REVIEWS_PER_APP:
        batch, token = gp_reviews(
            package,
            lang=config.SCRAPE_LANG,
            country=config.SCRAPE_COUNTRY,
            sort=Sort.NEWEST,
            count=200,                 # max the API gives per call
            continuation_token=token,
        )
        if not batch:
            break
        collected.extend(batch)
        if token is None:             # no more pages
            break
    return collected[: config.MAX_REVIEWS_PER_APP]


def _load_raw(package):
    """Return cached raw reviews if present, else scrape and cache them."""
    os.makedirs(config.RAW_DIR, exist_ok=True)
    path = os.path.join(config.RAW_DIR, f"{package}.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    raw = _scrape_reviews(package)
    # `at` is a datetime -> make it JSON-serialisable
    with open(path, "w", encoding="utf-8") as f:
        json.dump(raw, f, default=str, ensure_ascii=False)
    return raw


def _upsert_app(conn, meta, app_cfg):
    """Insert/update one app row, return its app_id."""
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO apps (app_name, package_name, app_type, developer,
                              overall_rating, total_ratings, last_ingested_at)
            VALUES (%s, %s, %s, %s, %s, %s, now())
            ON CONFLICT (package_name) DO UPDATE SET
                overall_rating = EXCLUDED.overall_rating,
                total_ratings  = EXCLUDED.total_ratings,
                last_ingested_at = now()
            RETURNING app_id;
            """,
            (
                app_cfg["name"],
                app_cfg["package"],
                app_cfg["type"],
                meta.get("developer"),
                meta.get("score"),
                meta.get("ratings"),
            ),
        )
        return cur.fetchone()[0]


def _insert_reviews(conn, app_id, raw):
    """Insert reviews; skip any we've already stored (idempotent re-runs)."""
    rows = []
    for r in raw:
        rows.append((
            r["reviewId"],
            app_id,
            r.get("content"),
            r.get("score"),
            str(r.get("at")),            # 'at' is the review datetime
            r.get("reviewCreatedVersion"),
            r.get("thumbsUpCount"),
            r.get("replyContent"),
        ))
    with conn.cursor() as cur:
        cur.executemany(
            """
            INSERT INTO reviews (review_id, app_id, review_text, rating,
                                 review_date, app_version, helpful_votes,
                                 developer_response)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (review_id) DO NOTHING;
            """,
            rows,
        )
    return len(rows)


def run():
    conn = get_conn()
    for app_cfg in config.APPS:
        package = app_cfg["package"]
        print(f"\n-> {app_cfg['name']} ({package})")
        try:
            meta = gp_app(package, lang=config.SCRAPE_LANG, country=config.SCRAPE_COUNTRY)
        except Exception as e:
            print(f"   could not fetch metadata, skipping: {e}")
            continue
        app_id = _upsert_app(conn, meta, app_cfg)
        raw = _load_raw(package)
        n = _insert_reviews(conn, app_id, raw)
        conn.commit()
        print(f"   loaded {n} reviews")
    conn.close()
    print("\nIngestion done.")


if __name__ == "__main__":
    run()
