"""
RAG (plan §11): answer a question using the actual reviews as evidence.

Pipeline:
  question -> MiniLM embedding (local)
           -> pgvector similarity search (top-k, filtered by app/sentiment)
           -> LlamaIndex assembles the retrieved reviews + synthesises a cited answer

We do the vector search ourselves with one SQL query (transparent + fast), then hand
the retrieved reviews to LlamaIndex's response synthesizer so the answer is grounded
and cites the reviews it used.
"""
import os
import sys

from sentence_transformers import SentenceTransformer
from llama_index.core.schema import TextNode, NodeWithScore
from llama_index.core import get_response_synthesizer
from llama_index.core.settings import Settings
from llama_index.llms.openai import OpenAI as LlamaOpenAI

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
import config
from src.db import get_conn

# Load the embedding model once (module-level) so the dashboard reuses it.
_embed_model = None


def _get_embed_model():
    global _embed_model
    if _embed_model is None:
        _embed_model = SentenceTransformer(config.EMBED_MODEL)
    return _embed_model


def retrieve(question, app_id=None, sentiment=None, k=8):
    """Return the top-k most similar reviews as a list of dicts."""
    qvec = _get_embed_model().encode([question], normalize_embeddings=True)[0]

    where, params = [], [qvec]
    if app_id is not None:
        where.append("app_id = %s")
        params.append(app_id)
    if sentiment is not None:
        where.append("sentiment_label = %s")
        params.append(sentiment)
    where.append("embedding IS NOT NULL")
    where_sql = "WHERE " + " AND ".join(where)

    # `<=>` is pgvector cosine distance: smaller = more similar.
    sql = f"""
        SELECT review_id, review_text, rating, issue_category, sentiment_label
        FROM reviews
        {where_sql}
        ORDER BY embedding <=> %s::vector
        LIMIT {int(k)}
    """
    params.append(qvec)  # the ORDER BY also needs the query vector

    conn = get_conn()
    with conn.cursor() as cur:
        cur.execute(sql, params)
        cols = [c[0] for c in cur.description]
        rows = [dict(zip(cols, r)) for r in cur.fetchall()]
    conn.close()
    return rows


def answer(question, app_id=None, sentiment=None, k=8):
    """Retrieve relevant reviews and synthesise a grounded answer with LlamaIndex."""
    rows = retrieve(question, app_id=app_id, sentiment=sentiment, k=k)
    if not rows:
        return {"answer": "No matching reviews found.", "sources": []}

    # Wrap each review as a LlamaIndex node (the evidence the LLM may cite).
    nodes = []
    for r in rows:
        text = f"[Review {r['review_id']}] (rating {r['rating']}, {r['sentiment_label']}): {r['review_text']}"
        nodes.append(NodeWithScore(node=TextNode(text=text), score=1.0))

    Settings.llm = LlamaOpenAI(model=config.LLM_MODEL, api_key=config.OPENAI_API_KEY,
                               temperature=0)
    synth = get_response_synthesizer(response_mode="compact")
    response = synth.synthesize(query=question, nodes=nodes)

    return {"answer": str(response), "sources": rows}


if __name__ == "__main__":
    import json
    q = " ".join(sys.argv[1:]) or "Why are users unhappy with UPI payments?"
    print(json.dumps(answer(q), indent=2, default=str))
