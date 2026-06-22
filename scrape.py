"""
STEP 1 OF THE PIPELINE: scrape Play Store metadata + reviews for ANY app.

Non-interactive version of Playstore_scraping/v1.py so the orchestrator can call it.

    from scrape import scrape
    info = scrape("https://play.google.com/store/apps/details?id=...", n_reviews=5000)
"""
import json
from pathlib import Path
from urllib.parse import urlparse, parse_qs

import pandas as pd
from google_play_scraper import app as gp_app, reviews as gp_reviews, Sort

LANG = "en"
COUNTRY = "in"
PER_REQUEST = 200


def extract_app_id(url_or_id):
    """Accept a full Play Store URL or a bare package id and return the package id."""
    if "play.google.com" in url_or_id:
        ids = parse_qs(urlparse(url_or_id).query).get("id")
        if not ids:
            raise ValueError("Could not find ?id=<package> in the Play Store URL.")
        return ids[0]
    return url_or_id.strip()


def _jsonable(v):
    try:
        json.dumps(v)
        return True
    except Exception:
        return False


def _normalize(r):
    """Map google-play-scraper's review fields to our CSV columns."""
    return {
        "review_id": r.get("reviewId"),
        "user_name": r.get("userName"),
        "score": r.get("score"),
        "review_text": r.get("content"),
        "review_date": r.get("at"),
        "thumbs_up_count": r.get("thumbsUpCount"),
        "app_version": r.get("reviewCreatedVersion"),
        "reply_content": r.get("replyContent"),
        "reply_date": r.get("repliedAt"),
    }


def scrape(url_or_id, n_reviews=5000, out_dir="Playstore_scraping/output",
           lang=LANG, country=COUNTRY, verbose=True, progress=None):
    package = extract_app_id(url_or_id)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- metadata ---
    meta = gp_app(package, lang=lang, country=country)
    cleaned = {k: (v if _jsonable(v) else str(v)) for k, v in meta.items()}
    meta_path = out_dir / f"{package}_metadata.json"
    meta_path.write_text(json.dumps(cleaned, indent=2, ensure_ascii=False), encoding="utf-8")

    # --- reviews (page through newest) ---
    collected, token = [], None
    while len(collected) < n_reviews:
        batch, token = gp_reviews(package, lang=lang, country=country, sort=Sort.NEWEST,
                                  count=PER_REQUEST, continuation_token=token)
        if not batch:
            break
        collected.extend(batch)
        if verbose:
            print(f"    scraped {len(collected)} reviews...", end="\r")
        if progress:
            progress(min(len(collected) / n_reviews, 1.0),
                     f"{len(collected)}/{n_reviews} reviews")
        if token is None:
            break
    collected = collected[:n_reviews]

    df = pd.DataFrame([_normalize(r) for r in collected])
    csv_path = out_dir / f"{package}_reviews.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    if verbose:
        print(f"  scraped {len(df)} reviews + metadata for {package}            ")

    return {
        "package": package,
        "app_name": meta.get("title") or package,
        "metadata_json": str(meta_path),
        "reviews_csv": str(csv_path),
        "n": len(df),
    }
