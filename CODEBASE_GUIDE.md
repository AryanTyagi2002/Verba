# Review Intelligence — Codebase Guide

A handoff document. Give this to a fresh Claude chat (or any developer) and it should
understand the whole system and be able to change it safely.

---

## 1. What this product does

Paste a **Google Play Store app URL** → the system scrapes that app's reviews, uses an
LLM to tag every review, stores everything in Postgres + pgvector, and gives you:
- a **dashboard** (sentiment, ratings, product-area breakdown, top complaints, recent reviews), and
- a **natural-language Q&A box** ("why are users unhappy with UPI?", "how many 1-star reviews mention crashes?") that answers from the actual reviews.

It is a Voice-of-Customer / review-analytics tool. Built as a portfolio project to show
RAG, LLM enrichment, vector search, text-to-SQL routing, and dashboarding.

There are **two front ends** over the same backend logic:
1. **`api.py` + `web/index.html`** — the main custom web app (FastAPI + vanilla JS).
2. **`app.py`** — a Streamlit dashboard (older/alternate UI, still works).

---

## 2. The pipeline (mental model)

```
Play Store URL
   │  scrape.py
   ▼
<package>_metadata.json  +  <package>_reviews.csv          (Playstore_scraping/output/)
   │  enrich.py  (LLM tags each review via OpenRouter)
   ▼
<package>_reviews_enriched.csv
   │  load_to_db.py  (embed with MiniLM + bulk upsert)
   ▼
Postgres + pgvector   (apps table + reviews table)
   │
   ├── ask.py     → NL Q&A (router: analytics / semantic / hybrid)
   ├── summary.py → "what to fix this month" brief
   └── api.py / app.py → dashboard UI
```

`pipeline.py` runs scrape→enrich→load→ask end to end from the CLI.

---

## 3. Tech stack & external services

- **Python 3.11**. Deps in `requirements.txt`.
- **LLM**: gpt-4o-mini via **OpenRouter** (OpenAI-compatible). Base URL
  `https://openrouter.ai/api/v1`, model id `openai/gpt-4o-mini`. Key read from
  `OPENAI_API_KEY` in `.env` (it holds an OpenRouter key, `sk-or-...`).
- **Embeddings**: local `sentence-transformers` model `all-MiniLM-L6-v2` (384 dims, CPU, free).
- **Database**: **Neon** (managed Postgres) with the **pgvector** extension. Connection
  string in `.env` as `DATABASE_URL`. (Local Postgres via `docker-compose.yml` also works.)
- **Web**: FastAPI + uvicorn; frontend is a single static `web/index.html` (no build step).
- **Streamlit + Plotly** for the alternate dashboard.

### `.env` (required, not committed)
```
OPENAI_API_KEY=sk-or-...            # OpenRouter key
DATABASE_URL=postgresql://user:pass@<neon-host>/db?sslmode=require
```
If `DATABASE_URL` is unset, the DB helpers fall back to localhost defaults
(host=localhost, db/user/pass = reviews) — for the docker-compose Postgres.

---

## 4. Database schema (created by `load_to_db.py`)

**apps**: `app_id` (serial PK), `app_name`, `package_name` (unique), `app_type`,
`category`, `developer`, `overall_rating`, `total_ratings`, `installs`, `icon`, `last_updated`.

**reviews**: `review_id` (PK), `app_id` (FK), `user_name`, `rating` (1-5), `review_text`,
`review_date`, `app_version`, `thumbs_up_count`, `reply_content`, `reply_date`,
`sentiment`, `product_area`, `product_confidence`, `intent`, `complaint_category`,
`severity`, `specific_issue`, `embedding vector(384)`.

Indexes: btree on `app_id`, `product_area`, `review_date`; **ivfflat** on `embedding`
(`vector_cosine_ops`). `review_id` is the join key between structured data and the vector.

---

## 5. The LLM tag taxonomy (`taxonomy.py`)

App-agnostic fixed sets:
- `SENTIMENTS = [positive, negative, neutral]`
- `INTENTS = [complaint, praise, request, question]`
- `SEVERITIES = [high, medium, low]`
- `COMPLAINT_CATEGORIES = [Login Issue, App Crash, Slow Performance, Payment/Txn Failure,
  Account Access, KYC Issue, Notifications, Customer Support, Other]`

**Product areas are per-app**, generated from the app's Play Store description/offerings
via one LLM call, then cached to `<package>_taxonomy.json`. Two reserved buckets always
exist: `"App General"` (about the whole app) and `"General"` (catch-all / low-confidence).
`get_product_areas(package, metadata_path)` loads the cache, else generates+caches, else
falls back to `DEFAULT_PRODUCT_AREAS` (a banking list).

**Design rule (important):** `product_area` = *which* part of the app (one axis);
`complaint_category` = *what is wrong* (a second, orthogonal axis, only set for complaints).
Keep them separate — that cross-tab (product × problem) is a key view.

---

## 6. File-by-file reference

### `scrape.py` — step 1
- `scrape(url_or_id, n_reviews=5000, out_dir="Playstore_scraping/output", lang="en", country="in", verbose=True, progress=None)`
  → scrapes metadata + reviews, writes `<package>_metadata.json` and `<package>_reviews.csv`,
  returns `{package, app_name, metadata_json, reviews_csv, n}`.
- `extract_app_id(url_or_id)` pulls the package id from a Play URL or accepts a bare package.
- `progress(frac, msg)` optional callback (used by the web UI for the live progress bar).
- Reviews normalized to columns: review_id, user_name, score, review_text, review_date,
  thumbs_up_count, app_version, reply_content, reply_date.

### `enrich.py` — step 2 (LLM tagging)
- `run(input_csv, output_csv, package, metadata_json, num_reviews=5000, batch_size=100,
   max_workers=16, conf_threshold=0.40, verbose=True, progress=None)` → reads the reviews
  CSV, tags each review, writes `<package>_reviews_enriched.csv`, returns stats dict.
- Sends **BATCH_SIZE reviews per LLM call** and runs **MAX_WORKERS calls concurrently**
  (ThreadPoolExecutor) — enrichment is I/O-bound, so threads help. Per-batch retry w/ backoff.
- **Confidence gate**: model returns `product_confidence`; if `< conf_threshold`, the review
  is forced into `"General"` instead of a shaky specific tag.
- `build_prompt(product_areas)` builds the tagging prompt; `clean_tags()` validates the
  model output against the allowed lists and applies the gate.
- Prints the active product-area taxonomy to console.

### `load_to_db.py` — step 3 (embed + store)
- `run(package, metadata_json, enriched_csv, app_name, app_type="", verbose=True, progress=None)`
  → embeds all `review_text` in one pass (chunked, `batch_size=128`), bulk-upserts rows
  **with their vectors** via `execute_values` (200/round-trip), builds the ivfflat index.
- `get_conn()` creates the `vector` extension, registers the pgvector type, **retries** the
  connect (Neon cold-start). `ON CONFLICT (review_id) DO UPDATE` re-tags existing rows
  (so re-running with a new taxonomy updates them).
- Embedding is **CPU-bound**; PyTorch already uses all cores. Don't add Python threads here.

### `taxonomy.py`
- `get_product_areas(package, metadata_path=None)` and `generate_product_areas(metadata)`
  (described in §5). Holds all the fixed label lists + `APP_GENERAL`, `GENERAL`.

### `ask.py` — the router + RAG (powers Q&A)
- `ask(question, app_id=None)` is the entry point. Flow:
  1. `route(question)` → `"analytics"` | `"semantic"` | `"hybrid"` (one cheap LLM call).
  2. **analytics** → `text_to_sql(question, app_id)` writes a single SELECT (guarded:
     SELECT-only, no writes/semicolons; scoped to `app_id`), `run_sql()` executes it.
  3. **semantic** → `retrieve()` embeds the question, pgvector top-k (`embedding <=>`),
     `synthesise()` writes a cited answer.
  4. **hybrid** → `extract_filters()` pulls safe category filters (product_area/sentiment/
     intent/severity), filtered vector search, then synthesise.
  - Over-filter guard: if filters match 0 rows, it relaxes to plain semantic search.
  - `TOP_K=12`. All retrieval is **scoped by `app_id`** so multi-app DBs stay isolated.
  - `_live_product_areas()` reads `SELECT DISTINCT product_area` from the DB (no hardcoding).
- Returns either `{path:"analytics", sql, columns, rows}` or
  `{path, filters, relaxed, answer, sources}`.

### `summary.py`
- `generate(run_df, where, params)` → pulls aggregated stats (top complaint product×problem,
  top specific issues, sample quotes, what users praise) and asks the LLM for a prioritized
  "Top 5 things to fix this month" brief. Takes a `run_df`-style query fn so it reuses the
  caller's DB connection/caching.

### `api.py` — FastAPI backend (main web app)
- DB helpers `get_conn()` (retry) and `run_df(sql, params, retries)` (retry on dropped conn).
- `_ensure_schema()` runs at startup (adds `apps.icon`, `reviews.product_confidence` if missing).
- Global exception handler returns `{error, type}` JSON instead of a blank 500.
- **Endpoints:**
  - `POST /api/analyze {url, n_reviews}` → starts a background thread running the pipeline,
    returns `{job_id}`. Capped at 50,000 reviews.
  - `GET /api/stream/{job_id}` → **SSE** stream of `{type: stage|log|progress|done|error}`
    events that drive the processing screen (orb, stepper counts, live console).
  - `GET /api/apps` → list of analyzed apps (+ n_reviews, avg_rating, icon).
  - `GET /api/dashboard?app_id=` → all chart data (kpi, sentiment, ratings, areas,
    complaints, recent).
  - `POST /api/ask {question, app_id}` → calls `ask.ask()`.
  - `GET /` → serves `web/index.html` (with no-cache header).
- App icons: `_icon(package, db_icon)` backfills the icon from the metadata JSON if the DB
  column is null.
- Run: `uvicorn api:app --port 8000` → open http://localhost:8000

### `web/index.html` — the frontend (vanilla HTML/CSS/JS, dark theme, green accent)
Three phases toggled by JS (`show('url'|'proc'|'dash')`):
1. **URL phase**: left rail = "Analyzed apps" cards (from `/api/apps`); right = hero + URL
   input (typewriter placeholder) + reviews-count box (max 50,000) with validation.
2. **Processing phase**: progress orb (live count + ring %), 3-step stepper with per-step
   counts, streaming `pipeline.log` console — all fed by the SSE stream.
3. **Dashboard phase**: header (app icon + KPIs), sentiment donut, rating bars, top
   complaints, product-area bars, recent reviews, and a **glowing ask bar** that calls
   `/api/ask` and renders the answer + cited reviews (or SQL + table + mini chart for
   analytics). A full-screen blurred **loading overlay** with a 0–100% ring shows when
   opening a saved app.
Key JS fns: `start()`, `streamJob()`, `loadApps()`, `openSaved()`, `loadDashboard()`,
`renderDashboard()`, `doAsk()`, `renderAnswer()`, `iconBox()`, `typePlaceholder()`.

### `app.py` — Streamlit dashboard (alternate UI)
Same DB, reads via its own `get_conn`/`run_df`. KPI strip, charts, the product×problem
heatmap, a one-click exec summary (`summary.py`), and the Q&A box (`ask.ask`).
Run: `python -m streamlit run app.py`. (Pinned `streamlit==1.40.0`.)

### `pipeline.py` — one-command CLI
`python pipeline.py "<play store url>" --reviews 5000 -q "your question"` → runs
scrape→enrich→load→ask with per-step timing.

### `dbtest.py` — connectivity check
`python dbtest.py` → quick standalone "can this machine reach Neon?" test.

---

## 7. How to run

```
pip install -r requirements.txt
# create .env with OPENAI_API_KEY (OpenRouter) and DATABASE_URL (Neon)

# Web app (main):
uvicorn api:app --port 8000          # open http://localhost:8000

# Or the CLI pipeline for one app:
python pipeline.py "https://play.google.com/store/apps/details?id=com.whatsapp" --reviews 500

# Or the Streamlit dashboard:
python -m streamlit run app.py
```

---

## 8. Gotchas / things to know before editing

- **Neon free tier auto-suspends.** First DB call after idle is slow (cold start) and can
  drop the connection. All `get_conn()` use **plain `psycopg2.connect` + a retry loop** —
  do NOT add `connect_timeout`/`keepalives` kwargs; on Windows those caused connects to fail
  before Neon woke. If TCP:5432 times out entirely, that's Neon-down or a network blocking
  port 5432 — not the code (verify with `dbtest.py`).
- **Embeddings dim is 384** (MiniLM). If you switch embedding models, change `EMBED_DIM` in
  `load_to_db.py` AND the `vector(384)` column (recreate the table / column).
- **For cloud deploy**, `sentence-transformers`/torch is ~2GB and too heavy for free tiers;
  plan to swap embeddings to an API embedding (e.g. OpenAI `text-embedding-3-small`, 1536-d).
- **Decimals**: Postgres `ROUND/AVG` return `Decimal`; convert to `float` before Streamlit
  `st.metric` or JSON (helpers already do this — keep doing it).
- **Reserved SQL words**: don't use `month` as a bare column alias in Postgres (use `AS period`).
- **One front end at a time conceptually**: `api.py`+`web/` is the main app; `app.py`
  (Streamlit) is the alternate. They share `ask.py`, `summary.py`, the DB, and the pipeline.
- This machine's editor occasionally **truncates / injects null bytes** on save — after any
  edit, verify with `python -c "import ast; ast.parse(open('file.py').read())"`.

---

## 9. Likely next steps (not done yet)

- Cloud deploy: frontend (Vercel/Netlify), API (Render/Railway), DB (Neon), embeddings via API.
- Competitive view: analyze multiple apps and compare them side by side (DB already supports it).
- README + architecture diagram + 2-min demo script for interviews.
