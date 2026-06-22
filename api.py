"""
FastAPI backend for Review Intelligence.

Wraps the pipeline (scrape -> enrich -> load) + the router/RAG + dashboard data
behind HTTP, and streams live log + progress over SSE for the processing screen.
Also serves the web frontend at "/".

Run:
    pip install -r requirements.txt
    uvicorn api:app --port 8000
    open http://localhost:8000
"""
import os
import json
import queue
import threading
import uuid
import time
from pathlib import Path
from decimal import Decimal

import psycopg2
from dotenv import load_dotenv
import traceback
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel

import scrape
import enrich
import load_to_db
import ask as ask_mod

load_dotenv()

DB = {
    "host": os.getenv("DB_HOST", "localhost"),
    "port": os.getenv("DB_PORT", "5432"),
    "dbname": os.getenv("DB_NAME", "reviews"),
    "user": os.getenv("DB_USER", "reviews"),
    "password": os.getenv("DB_PASSWORD", "reviews"),
}
OUT_DIR = "Playstore_scraping/output"


def get_conn(retries=4):
    """Connect to Postgres. Retries because Neon's free tier auto-suspends and may
    drop/refuse the first connection while the compute wakes up."""
    dsn = os.getenv("DATABASE_URL")
    last = None
    for i in range(retries):
        try:
            return psycopg2.connect(dsn) if dsn else psycopg2.connect(**DB)
        except psycopg2.OperationalError as e:
            last = e
            time.sleep(2 * (i + 1))   # wait out Neon's cold-start wake, then retry
    raise last


def _clean(v):
    if isinstance(v, Decimal):
        return float(v)
    if hasattr(v, 'isoformat'):
        return v.isoformat()
    return v


def run_df(sql, params=None, retries=3):
    """Run SQL -> list of dicts (JSON-friendly). Retries if Neon drops the connection."""
    last = None
    for i in range(retries):
        conn = None
        try:
            conn = get_conn()
            with conn.cursor() as cur:
                cur.execute(sql, params or ())
                cols = [c[0] for c in cur.description]
                return [{c: _clean(v) for c, v in zip(cols, row)} for row in cur.fetchall()]
        except psycopg2.OperationalError as e:
            last = e
            time.sleep(1.0 * (i + 1))
        finally:
            if conn is not None:
                try: conn.close()
                except Exception: pass
    raise last


def _ensure_schema():
    """Make sure columns the API queries exist, even if load_to_db hasn't re-run."""
    try:
        conn = get_conn()
        with conn.cursor() as cur:
            cur.execute("ALTER TABLE apps ADD COLUMN IF NOT EXISTS icon TEXT;")
            cur.execute("ALTER TABLE apps ADD COLUMN IF NOT EXISTS n_reviews INT;")
            cur.execute("ALTER TABLE apps ADD COLUMN IF NOT EXISTS avg_rating REAL;")
            cur.execute("ALTER TABLE apps ADD COLUMN IF NOT EXISTS pct_neg REAL;")
            cur.execute("ALTER TABLE reviews ADD COLUMN IF NOT EXISTS product_confidence REAL;")
            # one-time backfill of the cached stats for apps that don't have them yet
            cur.execute("""
                UPDATE apps a SET n_reviews = s.n, avg_rating = s.ar, pct_neg = s.pn
                FROM (SELECT app_id, COUNT(*) n, ROUND(AVG(rating)::numeric,2) ar,
                             ROUND(100.0*AVG((sentiment='negative')::int)) pn
                      FROM reviews GROUP BY app_id) s
                WHERE a.app_id = s.app_id AND a.n_reviews IS NULL;
            """)
        conn.commit()
        conn.close()
    except Exception as e:
        print("[api] schema ensure skipped:", e)


_ensure_schema()

app = FastAPI(title="Review Intelligence")


@app.exception_handler(Exception)
async def _all_errors(request: Request, exc: Exception):
    traceback.print_exc()
    return JSONResponse(status_code=500, content={"error": str(exc), "type": type(exc).__name__})


def _icon(package, db_icon):
    if db_icon:
        return db_icon
    try:
        meta = json.loads(Path(f"{OUT_DIR}/{package}_metadata.json").read_text(encoding="utf-8"))
        return meta.get("icon")
    except Exception:
        return None

# ============================================================
# BACKGROUND JOBS + SSE
# ============================================================
JOBS = {}   # job_id -> {"q": Queue, "done": bool}


def _emit(q, typ, **data):
    q.put({"type": typ, **data})


def _run_job(job_id, url, n_reviews):
    q = JOBS[job_id]["q"]
    try:
        # ---- scrape ----
        _emit(q, "stage", stage="scrape", status="active")
        _emit(q, "log", text=f"scraper · target = {url}")

        def sp(frac, msg=""):
            _emit(q, "progress", stage="scrape", frac=frac, big=msg.split('/')[0].strip(),
                  label="reviews scraped", tail=msg)
            _emit(q, "log", text=f"GET /reviews → {msg}")
        info = scrape.scrape(url, n_reviews=n_reviews, out_dir=OUT_DIR,
                             verbose=False, progress=sp)
        package = info["package"]
        _emit(q, "log", text=f"✓ scrape complete · {info['n']} reviews for {info['app_name']}")
        _emit(q, "stage", stage="scrape", status="done")

        # ---- enrich ----
        _emit(q, "stage", stage="enrich", status="active")
        _emit(q, "log", text=f"enrich · model = gpt-4o-mini · tagging {info['n']} reviews")
        enriched = Path(info["reviews_csv"]).with_name(f"{package}_reviews_enriched.csv")

        def ep(frac, msg=""):
            _emit(q, "progress", stage="enrich", frac=frac, big=msg.split('/')[0].strip(),
                  label="batches tagged", tail=msg)
            _emit(q, "log", text=f"batch {msg} → sentiment + product + severity")
        e = enrich.run(info["reviews_csv"], enriched, package, info["metadata_json"],
                       num_reviews=n_reviews, verbose=False, progress=ep)
        _emit(q, "log", text="✓ enrichment complete")
        _emit(q, "stage", stage="enrich", status="done")

        # ---- embed + load ----
        _emit(q, "stage", stage="load", status="active")
        _emit(q, "log", text="embed · all-MiniLM-L6-v2 · dim = 384")

        def lp(frac, msg=""):
            _emit(q, "progress", stage="load", frac=frac, big=msg, label="vector store", tail=msg)
            _emit(q, "log", text=f"pgvector · {msg}")
        load_to_db.run(package, info["metadata_json"], e["output_csv"],
                       info["app_name"], verbose=False, progress=lp)
        _emit(q, "log", text="✓ pgvector ready · index built")
        _emit(q, "stage", stage="load", status="done")

        rows = run_df("SELECT app_id FROM apps WHERE package_name=%s", (package,))
        app_id = rows[0]["app_id"] if rows else None
        _emit(q, "done", app_id=app_id, app_name=info["app_name"], package=package)
    except Exception as ex:
        _emit(q, "error", message=str(ex))
    finally:
        JOBS[job_id]["done"] = True


class AnalyzeReq(BaseModel):
    url: str
    n_reviews: int = 500


@app.post("/api/analyze")
def analyze(req: AnalyzeReq):
    n = max(1, min(50000, req.n_reviews))   # hard cap
    req.n_reviews = n
    job_id = uuid.uuid4().hex
    JOBS[job_id] = {"q": queue.Queue(), "done": False}
    threading.Thread(target=_run_job, args=(job_id, req.url, req.n_reviews),
                     daemon=True).start()
    return {"job_id": job_id}


@app.get("/api/stream/{job_id}")
def stream(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        return HTMLResponse("unknown job", status_code=404)

    def gen():
        q = job["q"]
        while True:
            try:
                ev = q.get(timeout=20)
            except queue.Empty:
                yield ": keepalive\n\n"
                continue
            yield f"data: {json.dumps(ev)}\n\n"
            if ev["type"] in ("done", "error"):
                break
    return StreamingResponse(gen(), media_type="text/event-stream")


# ============================================================
# DASHBOARD DATA
# ============================================================
@app.get("/api/apps")
def apps():
    rows = run_df("""
        SELECT app_id, app_name, overall_rating, total_ratings, package_name,
               COALESCE(n_reviews, 0) AS n_reviews, avg_rating, pct_neg
        FROM apps
        ORDER BY last_updated DESC NULLS LAST, app_name
    """)
    for r in rows:
        r["icon"] = _icon(r.get("package_name"), None)
    return rows


@app.get("/api/dashboard")
def dashboard(app_id: int):
    P = (app_id,)
    app_row = run_df("SELECT app_name, overall_rating, total_ratings, package_name "
                     "FROM apps WHERE app_id=%s", P)
    if not app_row:
        return {"error": "app not found"}
    app_row[0]["icon"] = _icon(app_row[0].get("package_name"), None)

    kpi = run_df("""SELECT COUNT(*) total,
                          ROUND(AVG(rating)::numeric,2) avg_rating,
                          ROUND(100.0*AVG((sentiment='positive')::int)) pos,
                          ROUND(100.0*AVG((sentiment='negative')::int)) neg,
                          ROUND(100.0*AVG((sentiment='neutral')::int)) neu,
                          SUM((intent='complaint' AND severity='high')::int) high_sev
                   FROM reviews WHERE app_id=%s""", P)[0]
    sentiment = run_df("""SELECT sentiment, COUNT(*) n FROM reviews
                          WHERE app_id=%s AND sentiment IS NOT NULL GROUP BY sentiment""", P)
    ratings = run_df("""SELECT rating, COUNT(*) n FROM reviews
                        WHERE app_id=%s AND rating IS NOT NULL
                        GROUP BY rating ORDER BY rating DESC""", P)
    areas = run_df("""SELECT product_area, COUNT(*) n,
                             ROUND(100.0*AVG((sentiment='negative')::int)) pct_neg
                      FROM reviews WHERE app_id=%s AND product_area IS NOT NULL
                      GROUP BY product_area ORDER BY n DESC LIMIT 8""", P)
    complaints = run_df("""SELECT specific_issue, COUNT(*) n,
                            CASE WHEN SUM((severity='high')::int)>0 THEN 'high'
                                 WHEN SUM((severity='medium')::int)>0 THEN 'medium'
                                 ELSE 'low' END sev
                          FROM reviews WHERE app_id=%s AND intent='complaint'
                            AND specific_issue IS NOT NULL AND specific_issue<>''
                          GROUP BY specific_issue ORDER BY n DESC LIMIT 6""", P)
    recent = run_df("""SELECT user_name, rating, sentiment, product_area,
                             review_text, review_date
                      FROM reviews WHERE app_id=%s AND review_text IS NOT NULL
                      ORDER BY review_date DESC LIMIT 6""", P)

    return {"app": app_row[0], "kpi": kpi, "sentiment": sentiment, "ratings": ratings,
            "areas": areas, "complaints": complaints, "recent": recent}


class AskReq(BaseModel):
    question: str
    app_id: int | None = None


@app.post("/api/ask")
def ask_ep(req: AskReq):
    res = ask_mod.ask(req.question, req.app_id)
    # make sure it's JSON-serialisable (rows may contain Decimals)
    if res.get("path") == "analytics":
        res["rows"] = [[_clean(v) for v in row] for row in res.get("rows", [])]
    return res


# ============================================================
# FRONTEND
# ============================================================
@app.get("/")
def index():
    html = Path("web/index.html")
    if not html.exists():
        return HTMLResponse("<h1>Frontend not built yet (web/index.html missing)</h1>")
    return HTMLResponse(html.read_text(encoding="utf-8"),
                        headers={"Cache-Control": "no-store, max-age=0"})
