"""
Central configuration for the whole project.
Everything you might want to tweak lives here so you never hunt through code.
"""
import os
from dotenv import load_dotenv

load_dotenv()  # read .env into environment variables

# ---------------------------------------------------------------------------
# Database (defaults match docker-compose.yml)
# ---------------------------------------------------------------------------
DB = {
    "host": os.getenv("DB_HOST", "localhost"),
    "port": os.getenv("DB_PORT", "5432"),
    "dbname": os.getenv("DB_NAME", "reviews"),
    "user": os.getenv("DB_USER", "reviews"),
    "password": os.getenv("DB_PASSWORD", "reviews"),
}

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
LLM_MODEL = "gpt-4o-mini"                       # enrichment, routing, RAG answers
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # local, 384 dims
EMBED_DIM = 384

# ---------------------------------------------------------------------------
# Apps to load (Indian banking). package_name is the Play Store id in the URL:
# https://play.google.com/store/apps/details?id=<package_name>
# ---------------------------------------------------------------------------
APPS = [
    {"name": "ICICI iMobile Pay", "package": "com.csam.icici.bank.imobile", "type": "Finance"},
    {"name": "HDFC Bank",         "package": "com.snapwork.hdfc",          "type": "Finance"},
    {"name": "SBI YONO",          "package": "com.sbi.lotusintouch",       "type": "Finance"},
    {"name": "Axis Mobile",       "package": "com.axis.mobile",            "type": "Finance"},
    {"name": "Kotak811",          "package": "com.msf.kbank.mobile",       "type": "Finance"},
]

# How many reviews to pull per app. 300 keeps the demo fast + cheap
# (~1500 reviews total ≈ a couple of dollars on gpt-4o-mini). Raise for more depth.
MAX_REVIEWS_PER_APP = 300
SCRAPE_LANG = "en"
SCRAPE_COUNTRY = "in"

# ---------------------------------------------------------------------------
# Fixed, app-agnostic issue taxonomy (plan §8).
# The LLM MUST classify every review into exactly one of these top-level buckets.
# ---------------------------------------------------------------------------
ISSUE_CATEGORIES = [
    "Performance",
    "Crashes/Bugs",
    "Login/Account",
    "Payments/Transactions",
    "UX/Usability",
    "Features/Requests",
    "Ads/Pricing",
    "Customer Support",
    "Other",
]

SENTIMENT_LABELS = ["positive", "negative", "neutral"]
INTENTS = ["complaint", "praise", "request", "question"]
URGENCIES = ["low", "medium", "high"]

# ---------------------------------------------------------------------------
# Local folders for caches (so we never re-scrape or re-enrich the same review)
# ---------------------------------------------------------------------------
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")                 # scraped reviews per app
ENRICH_CACHE_DIR = os.path.join(DATA_DIR, "enrichment_cache")  # one json per review
