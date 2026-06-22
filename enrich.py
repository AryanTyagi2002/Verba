"""
STEP 2 OF THE PIPELINE  (step 1 = scrape)

Take a reviews CSV and ask an LLM to tag each review with:
    - sentiment           (positive / negative / neutral)
    - product_area        (which part of the app; from the app's own taxonomy)
    - product_confidence  (0-1: how sure the model is about product_area)
    - intent              (complaint / praise / request / question)
    - complaint_category  (what is wrong)            [complaints only]
    - severity            (high / medium / low)      [complaints only]
    - specific_issue      (a short phrase)

Confidence gate: if product_confidence < CONF_THRESHOLD, we drop the review into the
generic "General" bucket instead of forcing a shaky specific tag.

Speed: BATCH_SIZE reviews per call, MAX_WORKERS calls at once.

Use it two ways:
    python enrich.py                     # standalone, uses the ICICI defaults below
    from enrich import run; run(...)     # called by pipeline.py for any app
"""

import os
import json
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from openai import OpenAI

from taxonomy import (SENTIMENTS, INTENTS, SEVERITIES, COMPLAINT_CATEGORIES,
                      GENERAL, get_product_areas)

load_dotenv()

# ---- model / pricing ----
BASE_URL = "https://openrouter.ai/api/v1"
MODEL = "openai/gpt-4o-mini"
PRICE_INPUT_PER_M = 0.15
PRICE_OUTPUT_PER_M = 0.60
client = OpenAI(base_url=BASE_URL)

# ---- defaults used when run standalone ----
DEFAULT_INPUT_CSV = Path("Playstore_scraping/output/com.csam.icici.bank.imobile_reviews.csv")
DEFAULT_OUTPUT_CSV = Path("Playstore_scraping/output/com.csam.icici.bank.imobile_reviews_enriched.csv")
DEFAULT_NUM_REVIEWS = 5000
BATCH_SIZE = 150
MAX_WORKERS = 24
MAX_CHARS_PER_REVIEW = 500
CONF_THRESHOLD = 0.40        # below this, product_area -> "General"


def build_prompt(product_areas):
    """Build a TERSE tagging prompt: short keys + numeric codes = fewer output tokens = faster."""
    areas = "\n".join(f"{i}: {a}" for i, a in enumerate(product_areas))
    cats = "\n".join(f"{i}: {c}" for i, c in enumerate(COMPLAINT_CATEGORIES))
    return f"""You tag Google Play reviews for a product team. Be fast and terse.

Input: a JSON array of reviews, each with "id" and "text".
Return ONLY: {{"r":[ ...one object per review, same ids... ]}}
Each object uses these SHORT keys (keep output minimal):
- id: echo the id
- s: sentiment - positive | negative | neutral
- pa: the NUMBER of the product area from this list:
{areas}
- pc: 0.0-1.0, your confidence that pa is right
- in: intent - complaint | praise | request | question
- cc: ONLY if in=complaint, the NUMBER of the problem from:
{cats}
  otherwise -1
- sv: ONLY if in=complaint - high | medium | low ; otherwise ""
- si: short phrase naming the issue, max 6 words; "" if none
"""


def clean_tags(data, product_areas, conf_threshold):
    """Decode the terse model output (short keys + numeric codes) into full fields,
    snapping anything off-list back to a safe default and applying the confidence gate."""
    sentiment = data.get("s")
    if sentiment not in SENTIMENTS:
        sentiment = "neutral"

    # product area comes back as an index into product_areas
    try:
        area = product_areas[int(data.get("pa"))]
    except (TypeError, ValueError, IndexError):
        area = GENERAL

    try:
        conf = float(data.get("pc"))
    except (TypeError, ValueError):
        conf = 0.5
    conf = max(0.0, min(1.0, conf))
    if conf < conf_threshold:          # not sure enough about a specific product
        area = GENERAL

    intent = data.get("in")
    if intent not in INTENTS:
        intent = "question"

    if intent == "complaint":
        try:
            comp = COMPLAINT_CATEGORIES[int(data.get("cc"))]
        except (TypeError, ValueError, IndexError):
            comp = "Other"
        sev = data.get("sv")
        if sev not in SEVERITIES:
            sev = "medium"
    else:
        comp = ""
        sev = ""

    return {
        "sentiment": sentiment,
        "product_area": area,
        "product_confidence": round(conf, 2),
        "intent": intent,
        "complaint_category": comp,
        "severity": sev,
        "specific_issue": data.get("si", "") or "",
    }


DEFAULT_TAGS = {
    "sentiment": "neutral", "product_area": GENERAL, "product_confidence": 0.0,
    "intent": "question", "complaint_category": "", "severity": "", "specific_issue": "",
}


def enrich_batch(texts, system_prompt, product_areas, conf_threshold):
    """Tag one batch of reviews in a single API call."""
    items = [{"id": i, "text": str(t)[:MAX_CHARS_PER_REVIEW]} for i, t in enumerate(texts)]
    resp = client.chat.completions.create(
        model=MODEL, temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(items, ensure_ascii=False)},
        ],
    )
    results = json.loads(resp.choices[0].message.content).get("r", [])
    by_id = {r.get("id"): r for r in results if isinstance(r, dict)}
    tags = []
    for i in range(len(texts)):
        if i in by_id:
            tags.append(clean_tags(by_id[i], product_areas, conf_threshold))
        else:
            tags.append(dict(DEFAULT_TAGS))
    usage = resp.usage
    return tags, usage.prompt_tokens, usage.completion_tokens, len(results)


def run(input_csv, output_csv, package, metadata_json,
        num_reviews=DEFAULT_NUM_REVIEWS, batch_size=BATCH_SIZE,
        max_workers=MAX_WORKERS, conf_threshold=CONF_THRESHOLD, verbose=True,
        progress=None):
    """Enrich `input_csv` and write `output_csv`. Returns a small stats dict."""
    input_csv, output_csv = Path(input_csv), Path(output_csv)
    product_areas = get_product_areas(package, metadata_json)
    print(f"[taxonomy] {len(product_areas)} product areas for {package}:")
    for a in product_areas:
        print(f"    - {a}")
    system_prompt = build_prompt(product_areas)

    df = pd.read_csv(input_csv, encoding="utf-8-sig")
    df = df[df["review_text"].notna() & (df["review_text"].str.strip() != "")]
    df = df.head(num_reviews).copy().reset_index(drop=True)

    batches = [df["review_text"].iloc[b:b + batch_size].tolist()
               for b in range(0, len(df), batch_size)]
    n_batches = len(batches)
    if verbose:
        print(f"  enriching {len(df)} reviews | {len(product_areas)} product areas | "
              f"{n_batches} calls x {batch_size}, {max_workers} at a time")

    def work(b):
        # retry on transient errors (e.g. 429 rate limits) so a high MAX_WORKERS
        # doesn't turn a momentary hiccup into defaulted (garbage) tags.
        for attempt in range(3):
            try:
                tags, ni, no, nret = enrich_batch(batches[b], system_prompt,
                                                  product_areas, conf_threshold)
                return b, tags, ni, no, (nret < len(batches[b]))
            except Exception as e:
                if attempt < 2:
                    time.sleep(2 * (attempt + 1))   # 2s, then 4s backoff
                    continue
                print(f"    batch {b} failed after retries ({e}); using defaults")
                return b, [dict(DEFAULT_TAGS) for _ in batches[b]], 0, 0, False

    results_by_batch, total_in, total_out, n_warn = {}, 0, 0, 0
    start = time.time()
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(work, b) for b in range(n_batches)]
        it = as_completed(futures)
        if verbose:
            it = tqdm(it, total=n_batches, unit="batch")
        done = 0
        for f in it:
            b, tags, ni, no, warn = f.result()
            results_by_batch[b] = tags
            total_in += ni; total_out += no
            if warn:
                n_warn += 1
            done += 1
            if progress:
                progress(done / n_batches, f"{done}/{n_batches} batches")
    elapsed = time.time() - start

    all_tags = []
    for b in range(n_batches):
        all_tags.extend(results_by_batch[b])
    out = pd.concat([df.reset_index(drop=True), pd.DataFrame(all_tags)], axis=1)

    save_path = output_csv
    try:
        out.to_csv(save_path, index=False, encoding="utf-8-sig")
    except PermissionError:
        save_path = output_csv.with_name(
            output_csv.stem + time.strftime("_%H%M%S") + output_csv.suffix)
        out.to_csv(save_path, index=False, encoding="utf-8-sig")
        print(f"    '{output_csv.name}' was locked; saved to '{save_path.name}' instead.")

    cost = (total_in / 1e6) * PRICE_INPUT_PER_M + (total_out / 1e6) * PRICE_OUTPUT_PER_M
    if verbose:
        print(f"  enriched {len(out)} reviews in {elapsed:.1f}s | "
              f"~${cost:.4f} | {n_warn} short batch(es)")
    return {"output_csv": str(save_path), "rows": len(out),
            "elapsed": elapsed, "cost": cost}


def main():
    package = DEFAULT_INPUT_CSV.stem.replace("_reviews", "")
    metadata_json = DEFAULT_INPUT_CSV.parent / f"{package}_metadata.json"
    print("\n=== STEP 2: ENRICH ===")
    run(DEFAULT_INPUT_CSV, DEFAULT_OUTPUT_CSV, package, metadata_json,
        num_reviews=DEFAULT_NUM_REVIEWS)


if __name__ == "__main__":
    main()
