"""
STEP 5: THE DASHBOARD  (Voice-of-Customer for an app's reviews)

A Streamlit screen that reads LIVE from the pgvector-Postgres the pipeline filled.
Pattern throughout: one SQL query -> one DataFrame -> one chart. Nothing fancy.

Run:
    streamlit run app.py
"""
import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import psycopg2
import streamlit as st

import ask       # the router + RAG module powers the Q&A box
import summary   # the one-click exec summary
import scrape       # pipeline step 1
import enrich       # pipeline step 2
import load_to_db   # pipeline step 3

# ============================================================
# DB CONNECTION  (same .env as the rest of the pipeline)
# ============================================================
DB = {
    "host": os.getenv("DB_HOST", "localhost"),
    "port": os.getenv("DB_PORT", "5432"),
    "dbname": os.getenv("DB_NAME", "reviews"),
    "user": os.getenv("DB_USER", "reviews"),
    "password": os.getenv("DB_PASSWORD", "reviews"),
}


def get_conn():
    dsn = os.getenv("DATABASE_URL")
    return psycopg2.connect(dsn) if dsn else psycopg2.connect(**DB)


@st.cache_data(ttl=300)
def run_df(sql, params=None):
    """Run SQL and return a DataFrame. Cached for 5 min so the page is snappy."""
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(sql, params or ())
            cols = [c[0] for c in cur.description]
            rows = cur.fetchall()
        return pd.DataFrame(rows, columns=cols)
    finally:
        conn.close()


def analyze_new_app(url, n_reviews):
    """Run the whole pipeline (scrape -> enrich -> load) on a pasted URL, live."""
    def _cb(bar, label):
        # callback the pipeline steps call with (fraction, message)
        return lambda frac, msg="": bar.progress(
            min(max(frac, 0.0), 1.0), text=f"{label}: {msg}")
    try:
        with st.status("Analyzing app...", expanded=True) as status:
            st.write("Step 1/3 - scraping reviews + metadata")
            b1 = st.progress(0.0, text="scraping")
            info = scrape.scrape(url, n_reviews=n_reviews,
                                 out_dir="Playstore_scraping/output",
                                 verbose=False, progress=_cb(b1, "scraping"))
            b1.progress(1.0, text=f"scraped {info['n']} reviews")

            enriched = Path(info["reviews_csv"]).with_name(
                f"{info['package']}_reviews_enriched.csv")
            st.write("Step 2/3 - tagging reviews with the LLM (the slow part)")
            b2 = st.progress(0.0, text="enriching")
            e = enrich.run(info["reviews_csv"], enriched, info["package"],
                           info["metadata_json"], num_reviews=n_reviews,
                           verbose=False, progress=_cb(b2, "enriching"))
            b2.progress(1.0, text="enriched")

            st.write("Step 3/3 - embedding + loading into Postgres")
            b3 = st.progress(0.0, text="loading")
            load_to_db.run(info["package"], info["metadata_json"], e["output_csv"],
                           info["app_name"], verbose=False, progress=_cb(b3, "loading"))
            b3.progress(1.0, text="loaded")
            status.update(label=f"Done - {info['app_name']} loaded", state="complete")
    except Exception as ex:
        st.error(f"Couldn't analyze that app: {ex}")
        return
    st.cache_data.clear()                       # so the new app shows up
    st.session_state["selected_app"] = info["app_name"]
    st.rerun()


# ============================================================
# PAGE + FILTERS
# ============================================================
st.set_page_config(page_title="App Review Intelligence", layout="wide")

# --- Analyze any Play Store app, live from the UI ---
st.sidebar.header("Analyze a new app")
new_url = st.sidebar.text_input(
    "Play Store URL", placeholder="https://play.google.com/store/apps/details?id=...")
new_n = st.sidebar.slider("Reviews to pull", 200, 5000, 500, step=100,
                          help="Fewer = faster. ~500 is good for a quick demo.")
if st.sidebar.button("Analyze app", type="primary") and new_url.strip():
    analyze_new_app(new_url.strip(), new_n)
st.sidebar.divider()

apps = run_df("SELECT app_id, app_name, overall_rating, total_ratings FROM apps ORDER BY app_name")
if apps.empty:
    st.warning("No data yet. Run the pipeline first:  python pipeline.py \"<play store url>\"")
    st.stop()

st.sidebar.header("Filters")
_names = apps["app_name"].tolist()
_default = st.session_state.get("selected_app")
_idx = _names.index(_default) if _default in _names else 0
app_name = st.sidebar.selectbox("App", _names, index=_idx)
app_row = apps[apps["app_name"] == app_name].iloc[0]
app_id = int(app_row["app_id"])

# date range from this app's data
drange = run_df("SELECT MIN(review_date)::date lo, MAX(review_date)::date hi "
                "FROM reviews WHERE app_id = %s", (app_id,))
lo, hi = drange.iloc[0]["lo"], drange.iloc[0]["hi"]
if pd.isna(lo):
    st.warning("This app has no reviews yet.")
    st.stop()
start, end = st.sidebar.date_input("Date range", value=(lo, hi), min_value=lo, max_value=hi)

# product-area + sentiment filters (options come straight from the data)
area_opts = run_df("SELECT DISTINCT product_area FROM reviews WHERE app_id=%s "
                   "AND product_area IS NOT NULL ORDER BY 1", (app_id,))["product_area"].tolist()
chosen_areas = st.sidebar.multiselect("Product area", area_opts)
chosen_sent = st.sidebar.multiselect("Sentiment", ["positive", "negative", "neutral"])

# build a shared WHERE clause + params
where = ["app_id = %s", "review_date::date BETWEEN %s AND %s"]
params = [app_id, start, end]
if chosen_areas:
    where.append("product_area IN %s")
    params.append(tuple(chosen_areas))
if chosen_sent:
    where.append("sentiment IN %s")
    params.append(tuple(chosen_sent))
WHERE = " AND ".join(where)
P = tuple(params)

# ============================================================
# HEADER + KPIs
# ============================================================
st.title("App Review Intelligence")
st.caption(f"{app_name}  ·  Play Store rating {app_row['overall_rating']:.2f} "
           f"from {int(app_row['total_ratings']):,} ratings  ·  "
           f"Voice-of-Customer from scraped reviews")

kpi = run_df(f"""
    SELECT COUNT(*) total,
           ROUND(AVG(rating)::numeric, 2) avg_rating,
           ROUND(100.0*AVG((sentiment='positive')::int)) pos,
           ROUND(100.0*AVG((sentiment='negative')::int)) neg,
           SUM((intent='complaint' AND severity='high')::int) high_sev
    FROM reviews WHERE {WHERE}
""", P).iloc[0]

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Reviews (filtered)", f"{int(kpi['total']):,}")
c2.metric("Avg rating", float(kpi["avg_rating"]) if kpi["avg_rating"] is not None else "-")
c3.metric("% Positive", f"{int(kpi['pos'])}%")
c4.metric("% Negative", f"{int(kpi['neg'])}%")
c5.metric("High-severity complaints", int(kpi["high_sev"]))

st.divider()

# ============================================================
# EXEC SUMMARY  (the "what to fix this month" brief)
# ============================================================
st.subheader("Monthly exec summary")
st.caption("One click: the LLM reads the tagged data for the current filters and "
           "writes a prioritised product brief.")
if st.button("Generate 'what to fix this month'"):
    with st.spinner("Reading the data and writing the brief..."):
        st.session_state["exec_summary"] = summary.generate(run_df, WHERE, P)
if st.session_state.get("exec_summary"):
    st.markdown(st.session_state["exec_summary"])

st.divider()

# ============================================================
# ROW 1: sentiment split + rating distribution
# ============================================================
col1, col2 = st.columns(2)
with col1:
    st.subheader("Sentiment split")
    df = run_df(f"SELECT sentiment, COUNT(*) n FROM reviews WHERE {WHERE} "
                "AND sentiment IS NOT NULL GROUP BY sentiment", P)
    fig = px.pie(df, names="sentiment", values="n", hole=0.45,
                 color="sentiment",
                 color_discrete_map={"positive": "#2ca02c", "negative": "#d62728",
                                     "neutral": "#7f7f7f"})
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("Rating distribution")
    df = run_df(f"SELECT rating, COUNT(*) n FROM reviews WHERE {WHERE} "
                "AND rating IS NOT NULL GROUP BY rating ORDER BY rating", P)
    st.plotly_chart(px.bar(df, x="rating", y="n"), use_container_width=True)

# ============================================================
# ROW 2: sentiment trend over time
# ============================================================
st.subheader("Sentiment trend over time")
df = run_df(f"""
    SELECT date_trunc('month', review_date)::date AS period, sentiment, COUNT(*) AS n
    FROM reviews WHERE {WHERE} AND sentiment IS NOT NULL
    GROUP BY 1, 2 ORDER BY 1
""", P)
if not df.empty:
    fig = px.line(df, x="period", y="n", color="sentiment", markers=True,
                  color_discrete_map={"positive": "#2ca02c", "negative": "#d62728",
                                      "neutral": "#7f7f7f"})
    st.plotly_chart(fig, use_container_width=True)

# ============================================================
# ROW 3: product-area volume + sentiment
# ============================================================
st.subheader("Where are reviews coming from? (by product area)")
df = run_df(f"""
    SELECT product_area,
           COUNT(*) total,
           ROUND(100.0*AVG((sentiment='negative')::int)) pct_negative
    FROM reviews WHERE {WHERE} AND product_area IS NOT NULL
    GROUP BY product_area ORDER BY total DESC
""", P)
if not df.empty:
    fig = px.bar(df, x="total", y="product_area", orientation="h",
                 color="pct_negative", color_continuous_scale="Reds",
                 labels={"total": "reviews", "pct_negative": "% negative"})
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig, use_container_width=True)

# ============================================================
# ROW 4: the money view -> product x problem heatmap (complaints only)
# ============================================================
st.subheader("Complaint hot-spots: product area x problem type")
st.caption("Counts of complaints. Darker = more pain. This is the 'what to fix' map.")
df = run_df(f"""
    SELECT product_area, complaint_category, COUNT(*) n
    FROM reviews
    WHERE {WHERE} AND intent='complaint'
      AND complaint_category IS NOT NULL AND complaint_category <> ''
    GROUP BY product_area, complaint_category
""", P)
if not df.empty:
    pivot = df.pivot_table(index="product_area", columns="complaint_category",
                           values="n", aggfunc="sum", fill_value=0)
    fig = px.imshow(pivot, text_auto=True, aspect="auto",
                    color_continuous_scale="Reds",
                    labels={"x": "problem type", "y": "product area", "color": "complaints"})
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("No complaints in the current filter.")

# ============================================================
# ROW 5: severity split + top specific issues
# ============================================================
col3, col4 = st.columns(2)
with col3:
    st.subheader("Complaint severity")
    df = run_df(f"""SELECT severity, COUNT(*) n FROM reviews
                    WHERE {WHERE} AND intent='complaint' AND severity <> ''
                    GROUP BY severity""", P)
    if not df.empty:
        fig = px.pie(df, names="severity", values="n", hole=0.45, color="severity",
                     color_discrete_map={"high": "#d62728", "medium": "#ff7f0e",
                                         "low": "#2ca02c"})
        st.plotly_chart(fig, use_container_width=True)

with col4:
    st.subheader("Top specific issues (negative)")
    df = run_df(f"""SELECT specific_issue, COUNT(*) n FROM reviews
                    WHERE {WHERE} AND sentiment='negative'
                      AND specific_issue IS NOT NULL AND specific_issue <> ''
                    GROUP BY specific_issue ORDER BY n DESC LIMIT 12""", P)
    st.dataframe(df, use_container_width=True, hide_index=True)

# ============================================================
# ASK A QUESTION  (router + RAG)
# ============================================================
st.divider()
st.subheader("Ask a question about these reviews")
st.caption('e.g. "split of positive vs negative in UPI"  ·  "why are users unhappy with login?"  '
           '·  "summarise the high-severity payment complaints"')
SENT_COLORS = {"positive": "#2ca02c", "negative": "#d62728", "neutral": "#7f7f7f"}

q = st.text_input("Your question", "")
if q:
    with st.spinner("Routing + answering..."):
        res = ask.ask(q)
    st.write(f"**Route taken:** `{res.get('path')}`")

    if res.get("path") == "analytics":
        st.code(res["sql"], language="sql")
        dfr = pd.DataFrame(res["rows"], columns=res["columns"])
        st.dataframe(dfr, use_container_width=True, hide_index=True)
        # auto mini-chart: if the result is label + number, draw a quick bar
        if dfr.shape[1] == 2 and len(dfr) > 1:
            dfr2 = dfr.copy()
            dfr2[dfr2.columns[1]] = pd.to_numeric(dfr2[dfr2.columns[1]], errors="coerce")
            if dfr2[dfr2.columns[1]].notna().all():
                st.plotly_chart(px.bar(dfr2, x=dfr2.columns[0], y=dfr2.columns[1]),
                                use_container_width=True)
    else:
        if res.get("relaxed"):
            st.caption("Filters matched 0 reviews -> relaxed to semantic search.")
        st.write(res["answer"])

        # supporting data: small charts built from the reviews actually cited
        src = pd.DataFrame(res.get("sources", []))
        if not src.empty:
            st.caption(f"Supporting data - from the {len(src)} reviews behind this answer")
            g1, g2 = st.columns(2)
            with g1:
                sc = src["sentiment"].value_counts().reset_index()
                sc.columns = ["sentiment", "n"]
                st.plotly_chart(
                    px.pie(sc, names="sentiment", values="n", hole=0.45,
                           color="sentiment", color_discrete_map=SENT_COLORS,
                           title="Sentiment of cited reviews"),
                    use_container_width=True)
            with g2:
                rc = src["rating"].value_counts().reset_index()
                rc.columns = ["rating", "n"]
                rc = rc.sort_values("rating")
                st.plotly_chart(px.bar(rc, x="rating", y="n", title="Ratings of cited reviews"),
                                use_container_width=True)

        with st.expander(f"Sources ({len(res.get('sources', []))} reviews cited)"):
            for s in res.get("sources", []):
                st.markdown(f"- *(rating {s['rating']}, {s['sentiment']}, "
                            f"{s['product_area']})* {s['review_text']}")
