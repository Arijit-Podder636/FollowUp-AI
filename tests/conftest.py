"""Tests never use real keys or a developer's .env: env vars set here take precedence over load_dotenv()."""
import os, sys, tempfile
os.environ.update({"AI_PROVIDER": "gemini", "GEMINI_API_KEY": "", "GEMINI_BASE_URL": "", "ANTHROPIC_API_KEY": "",
                   "DATABASE_URL": f"sqlite:///{tempfile.mkdtemp()}/t.db"})
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))
