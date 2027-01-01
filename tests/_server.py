"""Starts the real FastAPI app (uvicorn) on a free port with a throwaway SQLite DB."""
import os, socket, subprocess, sys, tempfile, time, urllib.request
from contextlib import contextmanager
BACKEND = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "backend")

def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); return s.getsockname()[1]

def env_for(db_path, extra=None):
    """Isolated env: no real keys leak in; AI_PROVIDER=gemini with an empty key means Demo Mode fallback."""
    return {**os.environ, "DATABASE_URL": f"sqlite:///{db_path}", "AI_PROVIDER": "gemini", "GEMINI_API_KEY": "",
            "GEMINI_BASE_URL": "", "ANTHROPIC_API_KEY": "", **(extra or {})}

@contextmanager
def server(db_path, seed=False, extra_env=None):
    env = env_for(db_path, extra_env)
    if seed:
        subprocess.run([sys.executable, "-m", "app.seed"], cwd=BACKEND, env=env, check=True, capture_output=True)
    port = free_port()
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--port", str(port)],
                            cwd=BACKEND, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(60):
            try: urllib.request.urlopen(base + "/api/health", timeout=1); break
            except Exception: time.sleep(0.25)
        else: raise RuntimeError("server did not start")
        yield base
    finally:
        proc.terminate(); proc.wait(timeout=10)

def new_db():
    return os.path.join(tempfile.mkdtemp(), "e2e.db")
