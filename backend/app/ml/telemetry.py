"""AI observability & telemetry helpers: token estimation, latency percentiles, and eval/ablation report loaders."""
import json
import math
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parents[3] / "evals"
EVAL_REPORT_PATH = EVAL_DIR / "latest_report.json"
ABLATION_REPORT_PATH = EVAL_DIR / "ablation_report.json"


def estimate_tokens(text: str) -> int:
    """Approximate token count (~4 chars/token) for telemetry & cost tracking."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


def percentile(values: list[int | float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    idx = (len(s) - 1) * p
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return round(float(s[lo]), 1)
    return round(float(s[lo] + (s[hi] - s[lo]) * (idx - lo)), 1)


def _load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def load_latest_eval_report() -> dict | None:
    return _load_json(EVAL_REPORT_PATH)


def load_ablation_report() -> dict | None:
    return _load_json(ABLATION_REPORT_PATH)
