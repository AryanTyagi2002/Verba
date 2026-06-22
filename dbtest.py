"""
Quick DB connectivity check — bypasses the whole app.
Run:  python dbtest.py
Tells you, fast, whether THIS machine can reach Neon (separate from any app code).
"""
import os
import time
from dotenv import load_dotenv
import psycopg2

load_dotenv()
url = os.getenv("DATABASE_URL")
print("DATABASE_URL set :", bool(url))
if url:
    try:
        host = url.split("@", 1)[1].split("/", 1)[0]
        print("host            :", host)
    except Exception:
        pass

t = time.time()
try:
    conn = psycopg2.connect(url, connect_timeout=10)
    with conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM apps;")
        n = cur.fetchone()[0]
    conn.close()
    print(f"RESULT          : CONNECTED OK in {time.time()-t:.1f}s  ·  apps rows = {n}")
except Exception as e:
    print(f"RESULT          : FAILED in {time.time()-t:.1f}s")
    print("error type      :", type(e).__name__)
    print("error           :", str(e)[:400])
