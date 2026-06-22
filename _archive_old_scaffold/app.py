"""
App Review Intelligence — Streamlit dashboard (plan §9 + §10).

Pattern throughout: one SQL query -> one DataFrame -> one chart. Nothing fancy.
Run:  streamlit run app.py
"""
import os
import sys

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.append(os.path.dirname(__file__))
import config
from src.db import get_conn
from src import router

st.set_page_config(page_title="App Review Intelligence", layout="wide")


# --- small helper: run SQL -> DataFrame -------------------------------------
@st.cache_data(ttl=300)
def run_df(sql, params=None):
    conn = get_conn()
    df = pd.read_sql(sql, conn, params=params)
    conn.close()
    return df


@st.cache_data(ttl=300)
def load_apps():
    return run_df("SELECT app_id, app_name, app_type FROM apps ORDER BY app_name")


apps_df = load_apps()
if apps_df.empty:
    st.warning("No apps in the database yet. Run `python run_pipeline.py` first.")
    st.stop()

# --- Sidebar filters --------------------------------------------------------
st.sidebar.header("Filters")
app_types = ["All"] + sorted(apps_df["app_type"].dropna().unique().tolist())
chosen_type = st.sidebar.selectbox("App type", app_types)

visible = apps_df if chosen_type == "All" else apps_df[apps_df["app_type"] == chosen_type]
app_name = st.sidebar.selectbox("App", visible["app_name"].tolist())
app_id = int(visible.loc[visible["app_name"] == app_name, "app_id"].iloc[0])

# Date range from this app's data
drange = run_df(
    "SELECT MIN(review_date)::date AS lo, MAX(review_date)::date AS hi "
    "FROM reviews WHERE app_id = %s", (app_id,))
lo, hi = drange.iloc[0]["lo"], drange.iloc[0]["hi"]
if pd.isna(lo):
    st.warning("This app has no reviews yet.")
    st.stop()
start, end = st.sidebar.date_input("Date range", value=(lo, hi),
                                   min_value=lo, max_value=hi)

# Common WHERE clause for the selected app + date window
WHERE = "app_id = %s AND review_date::date BETWEEN %s AND %s"
P = (app_id, start, end)

st.title(f"App Review Intelligence — {app_name}")

# --- 1. KPI strip -----------------------------------------------------------
kpi = run_df(f"""
    SELECT COUNT(*) AS total,
           ROUND(AVG(rating)::numeric, 2) AS avg_rating,
           ROUND(100.0*AVG((sentiment_label='positive')::int), 0) AS pos,
           ROUND(100.0*AVG((sentiment_label='negative')::int), 0) AS neg,
           ROUND(100.0*AVG((sentiment_label='neutral')::int), 0)  AS neu
    FROM reviews WHERE {WHERE}
""", P).iloc[0]

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total reviews", int(kpi["total"]))
c2.metric("Avg rating", kpi["avg_rating"])
c3.metric("% Positive", f"{kpi['pos']:.0f}%")
c4.metric("% Negative", f"{kpi['neg']:.0f}%")
c5.metric("% Neutral", f"{kpi['neu']:.0f}%")

st.divider()
left, right = st.columns(2)

# --- 2. Sentiment split -----------------------------------------------------
with left:
    st.subheader("Sentiment split")
    df = run_df(f"""SELECT sentiment_label, COUNT(*) AS n
                    FROM reviews WHERE {WHERE} AND sentiment_label IS NOT NULL
                    GROUP BY sentiment_label""", P)
    st.plotly_chart(px.pie(df, names="sentiment_label", values="n", hole=0.4),
                    use_container_width=True)

# --- 3. Rating distribution -------------------------------------------------
with right:
    st.subheader("Rating distribution")
    df = run_df(f"""SELECT rating, COUNT(*) AS n FROM reviews
                    WHERE {WHERE} GROUP BY rating ORDER BY rating""", P)
    st.plotly_chart(px.bar(df, x="rating", y="n"), use_container_width=True)

# --- 4. Sentiment trend over time -------------------------------------------
st.subheader("Sentiment trend over time")
df = run_df(f"""
    SELECT date_trunc('month', review_date)::date AS month,
           sentiment_label, COUNT(*) AS n
    FROM reviews WHERE {WHERE} AND sentiment_label IS NOT NULL
    GROUP BY 1, 2 ORDER BY 1
""", P)
if not df.empty:
    st.plotly_chart(px.line(df, x="month", y="n", color="sentiment_label", markers=True),
                    use_container_width=True)

left2, right2 = st.columns(2)

# --- 5. Top issue categories ------------------------------------------------
with left2:
    st.subheader("Top issue categories")
    df = run_df(f"""SELECT issue_category, COUNT(*) AS n FROM reviews
                    WHERE {WHERE} AND issue_category IS NOT NULL
                    GROUP BY issue_category ORDER BY n DESC""", P)
    st.plotly_chart(px.bar(df, x="n", y="issue_category", orientation="h"),
                    use_container_width=True)

# --- 6. Top complaints (negative drill-down) --------------------------------
with right2:
    st.subheader("Top complaints (negative)")
    df = run_df(f"""SELECT specific_issue, COUNT(*) AS n FROM reviews
                    WHERE {WHERE} AND sentiment_label='negative'
                      AND specific_issue <> '' AND specific_issue IS NOT NULL
                    GROUP BY specific_issue ORDER BY n DESC LIMIT 10""", P)
    st.dataframe(df, use_container_width=True, hide_index=True)

# --- 7. Did a release break it? (sentiment by app version) ------------------
st.subheader("Did a release break it? — avg rating by app version")
df = run_df(f"""SELECT app_version, COUNT(*) AS reviews,
                       ROUND(AVG(rating)::numeric, 2) AS avg_rating
                FROM reviews WHERE {WHERE} AND app_version IS NOT NULL
                GROUP BY app_version HAVING COUNT(*) >= 5
                ORDER BY app_version""", P)
if not df.empty:
    st.plotly_chart(px.bar(df, x="app_version", y="avg_rating",
                           hover_data=["reviews"]), use_container_width=True)

# --- 8. App vs app comparison -----------------------------------------------
st.subheader("App vs app — avg rating & negative %")
df = run_df("""
    SELECT a.app_name,
           COUNT(*) AS reviews,
           ROUND(AVG(r.rating)::numeric, 2) AS avg_rating,
           ROUND(100.0*AVG((r.sentiment_label='negative')::int), 0) AS pct_negative
    FROM reviews r JOIN apps a ON a.app_id = r.app_id
    GROUP BY a.app_name ORDER BY avg_rating DESC
""")
if not df.empty:
    st.plotly_chart(px.bar(df, x="app_name", y="avg_rating",
                           color="pct_negative", hover_data=["reviews"]),
                    use_container_width=True)

# --- Natural-language search ------------------------------------------------
st.divider()
st.subheader("Ask a question about these reviews")
st.caption("e.g. \"Why are users unhappy with UPI?\" · \"How many negative reviews "
           "mention crashes?\" · \"What are the top complaints?\"")
q = st.text_input("Your question", "")
if q:
    with st.spinner("Routing + answering..."):
        res = router.ask(q, app_id=app_id)
    st.write(f"**Route taken:** `{res.get('path')}`")

    if res.get("path") == "analytics":
        st.code(res["sql"], language="sql")
        st.dataframe(pd.DataFrame(res["rows"], columns=res["columns"]),
                     use_container_width=True, hide_index=True)
    else:
        st.write(res["answer"])
        with st.expander(f"Sources ({len(res.get('sources', []))} reviews cited)"):
            for s in res.get("sources", []):
                st.markdown(f"- *(rating {s['rating']}, {s['sentiment_label']})* "
                            f"{s['review_text']}")
