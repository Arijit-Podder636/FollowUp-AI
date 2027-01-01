import os
from dotenv import load_dotenv
load_dotenv()

def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()

# gemini | anthropic | demo. A live provider without its API key falls back to demo.
AI_PROVIDER = _env("AI_PROVIDER", "gemini").lower()
GEMINI_API_KEY = _env("GEMINI_API_KEY")
GEMINI_MODEL = _env("GEMINI_MODEL", "gemini-3.5-flash")
GEMINI_EMBED_MODEL = _env("GEMINI_EMBED_MODEL", "gemini-embedding-001")
USE_NEURAL_EMBEDDINGS = _env("USE_NEURAL_EMBEDDINGS", "true").lower() not in ("0", "false", "no")
GEMINI_BASE_URL = _env("GEMINI_BASE_URL") or None  # optional: proxy / local test double
ANTHROPIC_API_KEY = _env("ANTHROPIC_API_KEY")
ANTHROPIC_MODEL = _env("ANTHROPIC_MODEL", "claude-sonnet-4-6")
TIMEZONE = _env("APP_TIMEZONE", "Asia/Kolkata")
DATABASE_URL = _env("DATABASE_URL", "sqlite:///./followup.db")
