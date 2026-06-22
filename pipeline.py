"""
ONE-COMMAND PIPELINE.

Paste a Play Store URL and it runs the whole thing end to end, printing each step
and the TOTAL time taken to reach the answer:

    scrape  ->  enrich (LLM tags)  ->  load into Postgres+pgvector  ->  answer a question

Examples:
    python pipeline.py "https://play.google.com/store/apps/details?id=com.csam.icici.bank.imobile"
    python pipeline.py "<url>" -q "what is the split of positive vs negative in UPI?"
    python pipeline.py "<url>" --reviews 5000 -q "why are users unhappy?"

Notes:
    - needs .env with OPENAI_API_KEY (OpenRouter) and DATABASE_URL (or local DB).
    - re-running the same app is safe: scrape refreshes, load updates existing rows.
"""
import sys
import time
import argparse
from pathlib import Path

import scrape
import enrich
import load_to_db


def banner(text):
    print("\n" + "=" * 60)
    print(text)
    print("=" * 60)


def main():
    ap = argparse.ArgumentParser(description="Review-intelligence pipeline.")
    ap.add_argument("url", help="Play Store URL or package id")
    ap.add_argument("-q", "--question", default=None, help="question to answer at the end")
    ap.add_argument("--reviews", type=int, default=5000, help="how many reviews to pull")
    ap.add_argument("--app-type", default="", help="optional label, e.g. Finance")
    args = ap.parse_args()

    t0 = time.time()
    times = {}

    # ---- STEP 1: scrape ----
    banner("STEP 1/4  SCRAPE")
    t = time.time()
    info = scrape.scrape(args.url, n_reviews=args.reviews, verbose=True)
    times["scrape"] = time.time() - t
    package = info["package"]
    out_dir = Path(info["reviews_csv"]).parent
    enriched_csv = out_dir / f"{package}_reviews_enriched.csv"

    # ---- STEP 2: enrich ----
    banner("STEP 2/4  ENRICH (LLM tagging)")
    t = time.time()
    e = enrich.run(info["reviews_csv"], enriched_csv, package, info["metadata_json"],
                   num_reviews=args.reviews, verbose=True)
    times["enrich"] = time.time() - t
    enriched_csv = e["output_csv"]   # may have changed if the file was locked

    # ---- STEP 3: load ----
    banner("STEP 3/4  LOAD INTO POSTGRES + PGVECTOR")
    t = time.time()
    load_to_db.run(package, info["metadata_json"], enriched_csv,
                   info["app_name"], args.app_type, verbose=True)
    times["load"] = time.time() - t

    # ---- STEP 4: ask ----
    banner("STEP 4/4  ASK")
    question = args.question or "what is the split of positive vs negative reviews?"
    print(f"  Q: {question}")
    t = time.time()
    import ask   # imported here so it reads the product areas AFTER data is loaded
    res = ask.ask(question)
    times["ask"] = time.time() - t

    print(f"\n  route: {res['path']}")
    if res["path"] == "analytics":
        print("  SQL:", res["sql"])
        print("  " + " | ".join(str(c) for c in res["columns"]))
        for row in res["rows"]:
            print("  " + " | ".join(str(v) for v in row))
    else:
        if res.get("relaxed"):
            print("  (filters matched 0 reviews -> relaxed to semantic search)")
        print("  " + str(res["answer"]).replace("\n", "\n  "))

    # ---- timing summary ----
    banner("DONE")
    for k in ("scrape", "enrich", "load", "ask"):
        print(f"  {k:7}: {times[k]:6.1f}s")
    print(f"  {'TOTAL':7}: {time.time() - t0:6.1f}s  (URL -> answer)")


if __name__ == "__main__":
    main()
