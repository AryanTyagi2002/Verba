"""
EXEC SUMMARY: the "what to fix this month" brief.

We do NOT send raw reviews to the LLM. We send AGGREGATED stats (top complaint
areas, top specific issues, a few representative quotes) so the brief is grounded
in real numbers, cheap, and fast. The LLM just turns the numbers into a prioritised
product brief.

Used by app.py:
    import summary
    text = summary.generate(run_df, WHERE, P)   # run_df + the dashboard's filters
"""
import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
BASE_URL = "https://openrouter.ai/api/v1"
MODEL = "openai/gpt-4o-mini"
client = OpenAI(base_url=BASE_URL)

SYSTEM_PROMPT = """You are a product analyst writing a concise MONTHLY BRIEF for a
mobile app's product team. Using ONLY the data provided (do not invent numbers),
write in markdown:

1. **Health check** - one line: overall state (volume, % negative, avg rating).
2. **Top 5 things to fix this month** - a numbered list. For each: a bold one-line
   headline, then the size of the problem citing the actual numbers, then a concrete
   recommended action. Prioritise by impact = volume x severity.
3. **Keep doing** - one thing users clearly love, so the team protects it.

Be specific and numeric. No filler, no hedging."""


def _bullets(df, fmt):
    return "\n".join(fmt(r) for _, r in df.iterrows()) or "(none)"


def generate(run_df, where, params):
    """run_df: the dashboard's cached query fn. where/params: current filter."""
    kpi = run_df(f"""SELECT COUNT(*) total,
                            ROUND(100.0*AVG((sentiment='negative')::int)) pct_neg,
                            ROUND(AVG(rating)::numeric, 2) avg_rating
                     FROM reviews WHERE {where}""", params).iloc[0]

    combos = run_df(f"""SELECT product_area, complaint_category, COUNT(*) n,
                               SUM((severity='high')::int) high_sev
                        FROM reviews WHERE {where} AND intent='complaint'
                          AND complaint_category IS NOT NULL AND complaint_category <> ''
                        GROUP BY 1, 2 ORDER BY n DESC LIMIT 12""", params)

    issues = run_df(f"""SELECT specific_issue, COUNT(*) n FROM reviews
                        WHERE {where} AND sentiment='negative'
                          AND specific_issue IS NOT NULL AND specific_issue <> ''
                        GROUP BY 1 ORDER BY n DESC LIMIT 12""", params)

    quotes = run_df(f"""SELECT review_text FROM reviews
                        WHERE {where} AND intent='complaint' AND review_text IS NOT NULL
                        ORDER BY (severity='high') DESC, thumbs_up_count DESC NULLS LAST
                        LIMIT 6""", params)

    loves = run_df(f"""SELECT specific_issue, COUNT(*) n FROM reviews
                       WHERE {where} AND sentiment='positive'
                         AND specific_issue IS NOT NULL AND specific_issue <> ''
                       GROUP BY 1 ORDER BY n DESC LIMIT 6""", params)

    data = [
        f"Total reviews: {int(kpi['total'])} | % negative: {kpi['pct_neg']} | avg rating: {kpi['avg_rating']}",
        "",
        "TOP COMPLAINT AREAS (product | problem | count | high-severity count):",
        _bullets(combos, lambda r: f"- {r['product_area']} | {r['complaint_category']} | "
                                   f"{int(r['n'])} | {int(r['high_sev'] or 0)}"),
        "",
        "TOP SPECIFIC NEGATIVE ISSUES (issue | count):",
        _bullets(issues, lambda r: f"- {r['specific_issue']} | {int(r['n'])}"),
        "",
        "REPRESENTATIVE COMPLAINT QUOTES:",
        _bullets(quotes, lambda r: f"- {str(r['review_text'])[:200]}"),
        "",
        "WHAT USERS PRAISE (topic | count):",
        _bullets(loves, lambda r: f"- {r['specific_issue']} | {int(r['n'])}"),
    ]
    block = "\n".join(data)

    resp = client.chat.completions.create(
        model=MODEL, temperature=0.2,
        messages=[{"role": "system", "content": SYSTEM_PROMPT},
                  {"role": "user", "content": block}],
    )
    return resp.choices[0].message.content
