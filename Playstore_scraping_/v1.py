import json
import time
from pathlib import Path
from urllib.parse import urlparse, parse_qs

import pandas as pd
from tqdm import tqdm

from google_play_scraper import (
    app,
    reviews,
    Sort
)

# ============================================================
# CONFIG
# ============================================================

TARGET_REVIEW_COUNT = 10000
REVIEWS_PER_REQUEST = 200
MAX_RETRIES = 5

LANG = "en"
COUNTRY = "in"

OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

# ============================================================
# URL HELPERS
# ============================================================

def validate_playstore_url(url: str):

    if "play.google.com/store/apps/details" not in url:
        raise ValueError(
            "Invalid Google Play Store URL."
        )


def extract_app_id(url: str) -> str:

    parsed = urlparse(url)

    query_params = parse_qs(parsed.query)

    app_ids = query_params.get("id")

    if not app_ids:
        raise ValueError(
            "Could not find package name in URL."
        )

    return app_ids[0]

# ============================================================
# RETRY HELPER
# ============================================================

def retry_sleep(attempt):

    wait_time = 2 ** attempt

    print(
        f"Retrying in {wait_time} seconds..."
    )

    time.sleep(wait_time)

# ============================================================
# METADATA
# ============================================================

def fetch_metadata(app_id):

    print("\nFetching app metadata...")

    return app(
        app_id,
        lang=LANG,
        country=COUNTRY
    )


def save_metadata(metadata, app_id):

    output_file = (
        OUTPUT_DIR /
        f"{app_id}_metadata.json"
    )

    cleaned = {}

    for k, v in metadata.items():

        try:
            json.dumps(v)
            cleaned[k] = v
        except Exception:
            cleaned[k] = str(v)

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            cleaned,
            f,
            indent=2,
            ensure_ascii=False
        )

    print(
        f"Metadata saved: {output_file}"
    )

# ============================================================
# REVIEWS
# ============================================================

def fetch_reviews_batch(
        app_id,
        continuation_token
):

    for attempt in range(MAX_RETRIES):

        try:

            batch, token = reviews(
                app_id,
                lang=LANG,
                country=COUNTRY,
                sort=Sort.NEWEST,
                count=REVIEWS_PER_REQUEST,
                continuation_token=continuation_token
            )

            return batch, token

        except Exception as e:

            print(
                f"\nRequest failed: {e}"
            )

            if attempt < MAX_RETRIES - 1:
                retry_sleep(attempt)

    raise Exception(
        "Maximum retries exceeded."
    )


def fetch_latest_reviews(
        app_id,
        target_count=TARGET_REVIEW_COUNT
):

    print(
        f"\nCollecting latest "
        f"{target_count:,} reviews..."
    )

    all_reviews = []

    continuation_token = None

    progress = tqdm(
        total=target_count,
        unit="reviews"
    )

    while len(all_reviews) < target_count:

        batch, continuation_token = (
            fetch_reviews_batch(
                app_id,
                continuation_token
            )
        )

        if not batch:

            print(
                "\nNo more reviews available."
            )
            break

        all_reviews.extend(batch)

        progress.update(len(batch))

        if continuation_token is None:

            print(
                "\nReached end of review pages."
            )
            break

    progress.close()

    return all_reviews[:target_count]

# ============================================================
# REVIEW NORMALIZATION
# ============================================================

def normalize_review(review):

    return {

        "review_id":
            review.get("reviewId"),

        "user_name":
            review.get("userName"),

        "score":
            review.get("score"),

        "review_text":
            review.get("content"),

        "review_date":
            review.get("at"),

        "thumbs_up_count":
            review.get("thumbsUpCount"),

        "app_version":
            review.get("reviewCreatedVersion"),

        "reply_content":
            review.get("replyContent"),

        "reply_date":
            review.get("repliedAt")
    }

# ============================================================
# SAVE REVIEWS
# ============================================================

def save_reviews(reviews_data, app_id):

    rows = [
        normalize_review(r)
        for r in reviews_data
    ]

    df = pd.DataFrame(rows)

    output_file = (
        OUTPUT_DIR /
        f"{app_id}_reviews.csv"
    )

    df.to_csv(
        output_file,
        index=False,
        encoding="utf-8-sig"
    )

    print(
        f"\nSaved {len(df):,} reviews"
    )

    print(
        f"CSV file: {output_file}"
    )

# ============================================================
# SUMMARY
# ============================================================

def print_summary(metadata):

    print("\n========================")
    print("APP SUMMARY")
    print("========================")

    print(
        f"Title       : {metadata.get('title')}"
    )

    print(
        f"Developer   : {metadata.get('developer')}"
    )

    print(
        f"Category    : {metadata.get('genre')}"
    )

    print(
        f"Rating      : {metadata.get('score')}"
    )

    print(
        f"Installs    : {metadata.get('installs')}"
    )

    print("========================\n")

# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "\n================================="
    )

    print(
        " GOOGLE PLAY REVIEW SCRAPER"
    )

    print(
        "=================================\n"
    )

    playstore_url = input(
        "Paste Google Play URL:\n"
    ).strip()

    validate_playstore_url(
        playstore_url
    )

    app_id = extract_app_id(
        playstore_url
    )

    print(
        f"\nPackage Name: {app_id}"
    )

    metadata = fetch_metadata(
        app_id
    )

    print_summary(metadata)

    save_metadata(
        metadata,
        app_id
    )

    reviews_data = fetch_latest_reviews(
        app_id,
        TARGET_REVIEW_COUNT
    )

    save_reviews(
        reviews_data,
        app_id
    )

    print(
        "\nScraping completed successfully."
    )


if __name__ == "__main__":
    main()