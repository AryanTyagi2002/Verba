# App Review Intelligence — Roadmap

*A Voice-of-Customer product for Indian banking apps. Built to showcase RAG, LLM enrichment, vector search, and dashboards for a PM portfolio.*

---

## 1. The product in one line

**"Paste a Play Store URL, get a dashboard that tells a product team what users are complaining about, why, and how it compares to competitors — backed by the actual reviews as evidence."**

That framing matters more than the tech list. In an interview you lead with the *problem* (banks get thousands of reviews a month; nobody reads them; insights are buried), the *user* (product/CX teams at a bank — your actual world at ICICI), and the *outcome* (issues surfaced and ranked automatically). The RAG/LangChain/pgvector stuff is *how*, not *what*.

---

## 2. Honest read of where it stands today

| Piece | State |
|---|---|
| Scraper (`v1.py`) | **Done.** Pulls metadata + ~10k ICICI reviews to CSV. |
| DB layer, ingest, embed, enrich, RAG, router, dashboard | **Skeleton written, never run.** Code is clean but untested end-to-end. |
| `run_pipeline.py` orchestrator | **Missing** (the dashboard tells you to run it). |
| README / architecture diagram / demo | **Missing.** |

**Two gaps to fix before adding anything new:**

1. **Scraper output is orphaned.** `v1.py` writes a CSV, but `ingest.py` re-scrapes from scratch and ignores it. Your 10k reviews get thrown away. Fix: `ingest.py` should read the CSV you already produced.
2. **Count mismatch.** `config.py` caps at 300 reviews/app but you scraped 10k. Pick a real number (see Phase 1).

---

## 3. Phases

### Phase 1 — Make it actually run (the foundation)
*Goal: a working end-to-end demo on your machine, proven on a small slice.*

- Connect `v1.py` CSV → `ingest.py` (stop re-scraping; load what you have).
- Add `run_pipeline.py` that runs ingest → enrich → embed in order.
- **Run enrichment on 200 reviews first** (you decided this) to confirm cost + speed before scaling. Expect ~2–4 min and under 2 cents.
- Get the Streamlit dashboard rendering on real enriched data.
- **Exit criteria:** you can run `docker compose up`, `python run_pipeline.py`, `streamlit run app.py` and see live charts.

### Phase 2 — The "impress a PM interviewer" layer
*Goal: move from "I wired up frameworks" to "I built a product that produces insight."*

- **Competitive benchmarking.** Scrape the other 4 banks (HDFC, SBI, Axis, Kotak — already in `config.py`). The app-vs-app comparison is the single most PM-relevant view: "ICICI's login complaints are 2x SBI's."
- **Auto-generated exec summary.** One LLM call that reads the top issues and writes a 5-bullet "what the product team should fix this month." This is the money feature in a demo.
- **Release-impact view.** "Did version 30.3 break login?" — sentiment by app version. Charts already stubbed; make sure it tells a story.
- **(Optional) Swap the hand-rolled router for LangGraph.** Only if you can *explain why* a graph beats an if/else. Don't add it just for the buzzword — an interviewer will ask and a weak answer hurts more than the missing keyword helps.

### Phase 3 — Polish for the interview
*Goal: someone can understand and run it in 5 minutes.*

- README with an architecture diagram (scrape → store → enrich → embed → RAG/SQL → dashboard).
- 3–4 screenshots of the dashboard.
- A 2-minute demo script: the problem, one "wow" query, the competitive view, the exec summary.
- Deploy to Streamlit Community Cloud so you can send a live link (use a tiny cached dataset, not the live DB).
- A short "product doc" page: problem, target user, success metrics, what you'd build next. **This is what separates a PM candidate from an engineer candidate.**

---

## 4. Straight pushback (you asked me to be direct)

**Don't cram every framework in to tick boxes.** The project goal lists RAG + LangChain + LlamaIndex + LLMs + dashboards + Claude. That's a lot of logos for one project. A PM interviewer is *more* impressed by one coherent, working product you can explain end-to-end than by five half-wired frameworks. Right now you have LlamaIndex (RAG) + raw OpenAI (enrich/router). That's already enough story. Add LangChain/LangGraph **only** if it earns its place (Phase 2), and be ready to defend the choice. Cutting scope here makes you look *more* senior, not less.

**The PM angle is underbuilt.** The code is solid engineering, but nothing in the repo yet frames *the product decision*: who's the user, what problem, what metric moves. That's the Phase 3 product doc — and honestly the highest-leverage thing for landing a product role. Don't skip it.

---

## 5. Immediate next action

When you're ready to start Phase 1, I'll:
1. Rewrite `ingest.py` to load your existing CSV.
2. Write a standalone `enrich_test.py` that tags 200 reviews straight from the CSV (no DB needed) so you can measure real cost + time before committing to the full pipeline.

That gives you a number to decide the full-run scope on.
