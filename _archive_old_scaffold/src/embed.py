"""
Local embeddings: turn each review_text into a 384-dim MiniLM vector and store it
in the `embedding` column. Runs on CPU, no API cost.

After loading vectors we build the ivfflat index so similarity search is fast.
"""
import os
import sys

from sentence_transformers import SentenceTransformer
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
import config
from src.db import get_conn, VECTOR_INDEX_SQL

BATCH = 64  # encode in small batches so 8GB RAM is comfortable


def run():
    conn = get_conn()

    with conn.cursor() as cur:
        cur.execute("""
            SELECT review_id, review_text FROM reviews
            WHERE embedding IS NULL AND review_text IS NOT NULL
        """)
        todo = cur.fetchall()

    if not todo:
        print("Nothing to embed.")
        conn.close()
        return

    print(f"Embedding {len(todo)} reviews with MiniLM (CPU)...")
    model = SentenceTransformer(config.EMBED_MODEL)

    for i in tqdm(range(0, len(todo), BATCH)):
        chunk = todo[i:i + BATCH]
        texts = [t for _, t in chunk]
        vectors = model.encode(texts, normalize_embeddings=True)  # cosine-ready
        with conn.cursor() as cur:
            for (review_id, _), vec in zip(chunk, vectors):
                cur.execute(
                    "UPDATE reviews SET embedding = %s WHERE review_id = %s",
                    (vec, review_id),
                )
        conn.commit()

    # Build the ANN index now that rows exist.
    with conn.cursor() as cur:
        cur.execute(VECTOR_INDEX_SQL)
    conn.commit()
    conn.close()
    print("Embedding done + vector index built.")


if __name__ == "__main__":
    run()
