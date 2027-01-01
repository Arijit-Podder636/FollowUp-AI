"""Provider layer tests. Gemini tests run the REAL google-genai SDK against a local fake server (tests/fake_gemini.py);
nothing here calls Google. Run tests/live_gemini_check.py with a key for a genuine API check."""
import json, os, sys
from datetime import date
import pytest
sys.path.insert(0, os.path.dirname(__file__))
from fake_gemini import FakeGemini
from fastapi.testclient import TestClient
from app import ai_providers as P, ai_service, config
from app.main import app
from app.dates import today_local

TEXT = "I submitted my internship application two weeks ago. You mentioned that I would hear back within 5 working days, but I haven't received any update yet."
SECRET = "sk-test-SECRET-12345"

@pytest.fixture
def fake():
    f = FakeGemini(); yield f; f.stop()

def use_gemini(monkeypatch, url):
    monkeypatch.setattr(config, "AI_PROVIDER", "gemini"); monkeypatch.setattr(config, "GEMINI_API_KEY", SECRET)
    monkeypatch.setattr(config, "GEMINI_BASE_URL", url); monkeypatch.setattr(config, "GEMINI_MODEL", "gemini-test-model")

# ---- provider selection / Demo Mode ----
@pytest.mark.parametrize("prov,gk,ak,expected,mode", [
    ("gemini", SECRET, "", P.GeminiProvider, "ai"), ("gemini", "", "", P.DemoProvider, "demo"),
    ("anthropic", "", "ak", P.AnthropicProvider, "ai"), ("anthropic", SECRET, "", P.DemoProvider, "demo"),
    ("demo", SECRET, "ak", P.DemoProvider, "demo"), ("GEMINI", SECRET, "", P.GeminiProvider, "ai"), ("nonsense", SECRET, "ak", P.DemoProvider, "demo")])
def test_provider_selection(monkeypatch, prov, gk, ak, expected, mode):
    monkeypatch.setattr(config, "AI_PROVIDER", prov); monkeypatch.setattr(config, "GEMINI_API_KEY", gk); monkeypatch.setattr(config, "ANTHROPIC_API_KEY", ak)
    p = P.get_provider(); assert type(p) is expected and p.mode == mode

def test_missing_gemini_key_falls_back_to_labelled_demo(monkeypatch):
    monkeypatch.setattr(config, "AI_PROVIDER", "gemini"); monkeypatch.setattr(config, "GEMINI_API_KEY", "")
    with TestClient(app) as c:
        h = c.get("/api/health").json()
        assert h["ai_mode"] == "demo" and h["ai_provider"] == "demo" and "Demo Mode" in h["ai_label"] and "GEMINI_API_KEY not set" in h["ai_label"]
        assert c.post("/api/analyze", json={"text": TEXT}).json()["mode"] == "demo"

# ---- schema ----
def test_schema_sent_to_models_is_clean():
    s = P.ANALYSIS_SCHEMA
    assert s["required"] == ["title", "summary"] and "title" in s["properties"] and "anchor_expression" in s["properties"]
    assert "follow_up_date" not in s["properties"]  # the model never supplies final dates
    assert "default" not in json.dumps(s)

# ---- Gemini via the real SDK ----
def test_gemini_structured_analysis(fake):
    a = P.GeminiProvider(SECRET, "gemini-test-model", fake.url).analyze(TEXT, date(2026, 10, 4))
    assert (a.title, a.priority, a.status, a.person_or_organization) == ("Internship Application", "high", "waiting_for_response", "Recruiter")
    assert a.pending_action and a.expected_response and a.recommended_action and a.reasoning and 0 < a.confidence <= 1
    r = fake.requests[0]
    assert r["path"].endswith("/models/gemini-test-model:generateContent") and r["key"] == SECRET
    cfg = r["body"]["generationConfig"]
    assert cfg["responseMimeType"] == "application/json" and "title" in cfg["responseJsonSchema"]["properties"]
    assert "<communication>" in json.dumps(r["body"]["contents"]) and "NEVER compute calendar dates" in json.dumps(r["body"]["systemInstruction"])

def test_gemini_draft(fake):
    d = P.GeminiProvider(SECRET, "m", fake.url).draft({"title": "Internship Application", "summary": "s", "original_text": TEXT,
                                                         "person_or_organization": "Recruiter", "pending_action": "Follow up"}, "friendly", "Asha")
    assert d.startswith("Dear Recruiter") and "[Your name]" in d
    body = json.dumps(fake.requests[0]["body"]); assert "Tone: friendly" in body and "Asha" in body and "never invent facts" in body

def test_dates_are_computed_by_backend_not_model(fake, monkeypatch):
    fake.behavior = "extra_dates"  # model tries to supply a bogus follow_up_date
    use_gemini(monkeypatch, fake.url)
    r = ai_service.analyze(TEXT, today_local())
    assert r.mode == "ai" and r.follow_up_date == today_local()  # two weeks ago + 5 working days has passed -> today

@pytest.mark.parametrize("behavior", ["http500", "http429", "empty", "garbage", "no_title"])
def test_gemini_failures_raise_ai_unavailable(fake, behavior):
    fake.behavior = behavior
    with pytest.raises(P.AIUnavailable): P.GeminiProvider(SECRET, "m", fake.url).analyze(TEXT, date.today())

def test_gemini_unreachable_raises_ai_unavailable():
    with pytest.raises(P.AIUnavailable): P.GeminiProvider(SECRET, "m", "http://127.0.0.1:9").analyze(TEXT, date.today())

def test_gemini_draft_failure(fake):
    fake.behavior = "garbage"
    with pytest.raises(P.AIUnavailable): P.GeminiProvider(SECRET, "m", fake.url).draft({}, "formal", "")

def test_gemini_tolerates_fences_nulls_and_bad_enums(fake):
    g = P.GeminiProvider(SECRET, "m", fake.url)
    fake.behavior = "fenced"; assert g.analyze(TEXT, date.today()).title == "Internship Application"
    fake.behavior = "nulls"; a = g.analyze(TEXT, date.today()); assert a.intent == "general" and a.person_or_organization == ""
    fake.behavior = "bad_priority"; a = g.analyze(TEXT, date.today()); assert a.priority == "medium" and a.confidence == 1.0

# ---- through the HTTP API ----
def test_api_with_gemini_and_no_key_leak(fake, monkeypatch):
    use_gemini(monkeypatch, fake.url)
    with TestClient(app) as c:
        h = c.get("/api/health"); assert h.json()["ai_provider"] == "gemini" and h.json()["ai_model"] == "gemini-test-model" and SECRET not in h.text
        a = c.post("/api/analyze", json={"text": TEXT}); assert a.status_code == 200 and a.json()["mode"] == "ai" and SECRET not in a.text
        f = c.post("/api/followups", json={"title": "T", "person_or_organization": "Recruiter", "original_text": TEXT, "analysis_mode": "ai"}).json()
        d = c.post(f"/api/followups/{f['id']}/draft", json={"tone": "professional"}); assert d.json()["mode"] == "ai" and SECRET not in d.text
        assert c.get(f"/api/followups/{f['id']}/activity").json()[0]["message"] == "AI analyzed communication"
        fake.behavior = "http500"
        e = c.post("/api/analyze", json={"text": TEXT})
        assert e.status_code == 503 and e.json()["detail"] == "AI analysis is temporarily unavailable. Please try again."
        assert SECRET not in e.text and "Traceback" not in e.text
        assert c.post(f"/api/followups/{f['id']}/draft", json={}).status_code == 503

def test_anthropic_provider_still_supported(monkeypatch):
    monkeypatch.setattr(P.AnthropicProvider, "_structured", lambda self, *a, **k: {"title": "T", "summary": "S", "priority": "high"})
    assert P.AnthropicProvider("k", "m").analyze("x", date.today()).priority == "high"
