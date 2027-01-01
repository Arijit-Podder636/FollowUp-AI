"""ONE real Gemini analysis + ONE real draft. Needs GEMINI_API_KEY (env or backend/.env). Never prints the key.
Run from the repo root:  python tests/live_gemini_check.py"""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "backend"))
from app import config, ai_service
from app.ai_providers import GeminiProvider, AIUnavailable
from app.dates import today_local

TEXT = ("I submitted my internship application two weeks ago. You mentioned that I would hear back within 5 working days, "
        "but I haven't received any update yet.")
if not config.GEMINI_API_KEY:
    print("Real Gemini API could not be tested because GEMINI_API_KEY was not available."); sys.exit(2)
config.AI_PROVIDER = "gemini"
p = ai_service.get_provider(); assert isinstance(p, GeminiProvider)
print(f"model: {p.model}")
try:
    a = ai_service.analyze(TEXT, today_local())
    print("ANALYSIS:", json.dumps(a.model_dump(mode="json"), indent=2))
    assert a.mode == "ai" and a.title and a.summary and a.pending_action and a.recommended_action and a.reasoning
    assert a.priority in ("low", "medium", "high", "urgent") and 0 <= a.confidence <= 1
    assert a.follow_up_date == today_local(), f"expected today (window passed), got {a.follow_up_date}"
    d, mode = ai_service.draft({"title": a.title, "summary": a.summary, "original_text": TEXT,
                                "person_or_organization": a.person_or_organization, "pending_action": a.pending_action}, "professional", "")
    print("DRAFT:\n" + d); assert mode == "ai" and len(d) > 40
except AIUnavailable:
    print("FAIL: Gemini call failed (check key, model name, quota, network). Details are intentionally not printed."); sys.exit(1)
print("LIVE GEMINI CHECK OK")
