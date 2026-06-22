"""
LLM enrichment: ask GPT-4o-mini to tag each review, then write the tags to the DB.

Key idea (plan §12): cache every result to disk keyed by review_id, so we NEVER
pay to enrich the same review twice. Re-running is free for already-seen reviews.

Output fields per review:
  sentiment_label, sentiment_score, issue_category (fixed list), specific_issue,
  product_mentioned, intent, urgency
"""
import os
import sys
import json

from openai import OpenAI
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
import config
from src.db import get_conn

client = OpenAI(api_key=config.OPENAI_API_KEY)

# The prompt pins the model to our fixed taxonomy so categories stay consistent.
SYSTEM_PROMPT = f"""You label app-store reviews for a product team. Return ONLY JSON.

Use exactly these fields:
- sentiment_label: one of {config.SENTIMENT_LABELS}
- sentiment_score: number from -1.0 (very negative) to 1.0 (very positive)
- issue_category: one of {config.ISSUE_CATEGORIES}
- specific_issue: short free-text phrase naming the concrete problem or topic (e.g. "UPI payment failure", "fingerprint login broken"). Use "" if none.
- product_mentioned: the feature/area named, if any (e.g. "UPI", "statement download"). Use "" if none.
- intent: one of {config.INTENTS}
- urgency: one of {config.URGENCIES}
"""


def _enrich_one(text):
    """Call the LLM for a single review and return a validated dict."""
    resp = client.chat.completions.create(
        model=config.LLM_MODEL,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Review: {text}"},
        ],
    )
    data = json.loads(resp.choices[0].message.content)

    # Defend against the model drifting off the allowed lists.
    if data.get("issue_category") not in config.ISSUE_CATEGORIES:
        data["issue_category"] = "Other"
    if data.get("sentiment_label") not in config.SENTIMENT_LABELS:
        data["sentiment_label"] = "neutral"
    if data.get("intent") not in config.INTENTS:
        data["intent"] = "question"
    if data.get("urgency") not in config.URGENCIES:
        data["urgency"] = "low"
    return data


def _cached(review_id):
    path = os.path.join(config.ENRICH_CACHE_DIR, f"{review_id}.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return None


def _save_cache(review_id, data):
    with open(os.path.join(config.ENRICH_CACHE_DIR, f"{review_id}.json"), "w",
              encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)


def run():
    os.makedirs(config.ENRICH_CACHE_DIR, exist_ok=True)
    conn = get_conn()

    # Only enrich reviews that don't have a sentiment label yet.
    with conn.cursor() as cur:
        cur.execute("""
            SELECT review_id, review_text FROM reviews
            WHERE sentiment_label IS NULL AND review_text IS NOT NULL
        """)
        todo = cur.fetchall()

    print(f"Enriching {len(todo)} reviews...")
    for review_id, text in tqdm(todo):
        data = _cached(review_id)
        if data is None:
            try:
                data = _enrich_one(text)
                _save_cache(review_id, data)
            except Exception as e:
                print(f"  skip {review_id}: {e}")
                continue

        with conn.cursor() as cur:
            cur.execute("""
                UPDATE reviews SET
                    sentiment_label = %s, sentiment_score = %s,
                    issue_category = %s, specific_issue = %s,
                    product_mentioned = %s, intent = %s, urgency = %s
                WHERE review_id = %s
            """, (
                data.get("sentiment_label"), data.get("sentiment_score"),
                data.get("issue_category"), data.get("specific_issue"),
                data.get("product_mentioned"), data.get("intent"),
                data.get("urgency"), review_id,
            ))
        conn.commit()

    conn.close()
    print("Enrichment done.")


if __name__ == "__main__":
    run()
