"""
Shared taxonomy for the whole pipeline.

Most label sets are app-agnostic and fixed (sentiment, intent, severity, and the
generic complaint problem-types). Only PRODUCT AREAS are app-specific: what a review
can be "about" depends on the app. So we derive product areas from the app's own
Play Store metadata (its listed offerings) and cache them to a file, so enrichment,
the router and the dashboard all share ONE list.

Two reserved buckets are always present:
  - "App General": the review is about the app overall (speed, crashes, design).
  - "General"    : a catch-all, also used when the model isn't confident enough
                   about any specific product (see the confidence gate in enrich.py).
"""
import json
from pathlib import Path

# ---- app-agnostic label sets (the same for any app) ----
SENTIMENTS = ["positive", "negative", "neutral"]
INTENTS = ["complaint", "praise", "request", "question"]
SEVERITIES = ["high", "medium", "low"]
COMPLAINT_CATEGORIES = [
    "Login Issue", "App Crash", "Slow Performance", "Payment/Txn Failure",
    "Account Access", "KYC Issue", "Notifications", "Customer Support", "Other",
]

# Reserved product-area buckets (always available, for any app).
APP_GENERAL = "App General"     # confidently about the whole app
GENERAL = "General"             # catch-all / low-confidence sink

# Fallback product areas (also a sensible banking list) if generation isn't possible.
DEFAULT_PRODUCT_AREAS = [
    "UPI & Payments", "Cards", "Loans", "Savings & Accounts", "Deposits (FD/RD)",
    "Investments", "Insurance", "Bill Pay & Recharge", "Rewards & Offers",
    "Customer Support", APP_GENERAL, GENERAL,
]

BASE_URL = "https://openrouter.ai/api/v1"
MODEL = "openai/gpt-4o-mini"


def generate_product_areas(metadata):
    """One LLM call: read the app's description/offerings -> ~20 product areas."""
    # imported here so just loading the lists doesn't require an API client
    from openai import OpenAI
    from dotenv import load_dotenv
    load_dotenv()
    client = OpenAI(base_url=BASE_URL)

    desc = (metadata.get("description") or metadata.get("summary") or "")[:4000]
    resp = client.chat.completions.create(
        model=MODEL, temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content":
                "Given a Play Store app description, list about 20 short, distinct "
                "PRODUCT AREAS a user review could be about (the app's features / "
                "offerings). Keep each to 1-3 words. Do NOT include generic buckets "
                "like 'App General' or 'General' (those are added automatically). "
                'Return JSON {"product_areas": ["...", ...]}.'},
            {"role": "user", "content": desc},
        ],
    )
    areas = json.loads(resp.choices[0].message.content).get("product_areas", [])
    # always append the two reserved buckets
    for must in (APP_GENERAL, GENERAL):
        if must not in areas:
            areas.append(must)
    return areas or DEFAULT_PRODUCT_AREAS


def get_product_areas(package, metadata_path=None):
    """
    Return this app's product areas, in order of preference:
      1. a cached <package>_taxonomy.json next to the metadata
      2. generate from the metadata JSON (and cache it for next time)
      3. the default banking list (fallback)
    """
    metadata_path = Path(metadata_path) if metadata_path else None
    out_dir = metadata_path.parent if metadata_path else Path(".")
    tpath = out_dir / f"{package}_taxonomy.json"

    if tpath.exists():
        return json.loads(tpath.read_text(encoding="utf-8"))

    if metadata_path and metadata_path.exists():
        meta = json.loads(metadata_path.read_text(encoding="utf-8"))
        areas = generate_product_areas(meta)
        tpath.write_text(json.dumps(areas, indent=2, ensure_ascii=False), encoding="utf-8")
        return areas

    return DEFAULT_PRODUCT_AREAS
