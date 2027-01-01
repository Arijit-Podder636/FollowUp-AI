"""Regression tests for the follow-up date bug: explicit dates / 'tomorrow' were ignored in favour of the response window."""
from datetime import date, timedelta
import pytest
from fastapi.testclient import TestClient
from app import ai_providers, ai_service, config
from app.dates import resolve_date, pick_follow_up_date, find_explicit_followup_phrase, today_local
from app.main import app
from app.schemas import AIAnalysis

MON = date(2026, 10, 5)  # a Monday
BASE = "I'll forward your application today.\nYou should hear back within 5 working days.\n"
CASE1 = BASE + "If you don't hear back, please follow up with me."
CASE2 = BASE + "If you don't hear back, please follow up with me on October 15."
CASE3 = BASE + "If you don't hear back, please check back with me tomorrow."

def run(text, today=MON): return ai_service.analyze(text, today)

def test_case1_response_window_only():
    r = run(CASE1)
    assert r.follow_up_date == date(2026, 10, 12) and r.follow_up_source == "window" and not r.needs_date_confirmation

def test_case2_explicit_date_wins():
    r = run(CASE2)
    assert r.follow_up_date == date(2026, 10, 15) and r.follow_up_source == "explicit"

def test_case3_tomorrow_wins():
    r = run(CASE3)
    assert r.follow_up_date == date(2026, 10, 6) and r.follow_up_source == "explicit"

def test_explicit_date_overrides_working_day_window():
    assert pick_follow_up_date("October 15", "within 5 working days", MON) == (date(2026, 10, 15), "explicit")
    assert pick_follow_up_date(None, "within 5 working days", MON) == (date(2026, 10, 12), "window")

@pytest.mark.parametrize("expr,expected", [
    ("tomorrow", date(2026, 10, 6)), ("in 2 days", date(2026, 10, 7)), ("October 15", date(2026, 10, 15)),
    ("Oct. 15th", date(2026, 10, 15)), ("15 October", date(2026, 10, 15)), ("Monday, October 12", date(2026, 10, 12)),
    ("next Friday", date(2026, 10, 9)), ("within 5 working days", date(2026, 10, 12)), ("2026-10-20", date(2026, 10, 20)),
    ("sometime soon", None), ("October 32", None), ("may 5 working days", date(2026, 10, 12))])
def test_resolve_date_expressions(expr, expected):
    assert resolve_date(expr, MON) == expected

def test_in_n_days_is_extracted_as_explicit():
    r = run(BASE + "Please follow up with me in 2 days.")
    assert r.follow_up_date == date(2026, 10, 7) and r.follow_up_source == "explicit"

def test_working_day_phrase_after_follow_up_is_not_explicit():
    assert find_explicit_followup_phrase("please follow up in 5 working days") is None

def test_missing_timing_is_not_invented():
    r = run("Thanks for your email, hope all is well.")
    assert r.follow_up_date is None and r.follow_up_source is None and r.needs_date_confirmation

def test_past_explicit_date_is_not_silently_moved():
    r = run(BASE.replace("within 5 working days", "soon") + "Please follow up with me on October 2.")
    assert r.follow_up_date is None and r.needs_date_confirmation

def test_live_ai_explicit_field_beats_window(monkeypatch):
    fake = {"title": "T", "summary": "S", "response_window_expression": "within 5 working days",
            "follow_up_date_expression": "October 15", "follow_up_condition": "If no reply"}
    monkeypatch.setattr(config, "AI_PROVIDER", "gemini"); monkeypatch.setattr(config, "GEMINI_API_KEY", "k")
    monkeypatch.setattr(ai_providers.GeminiProvider, "_structured", lambda *a, **k: fake)
    r = run("x")
    assert r.mode == "ai" and r.follow_up_date == date(2026, 10, 15) and r.follow_up_source == "explicit"

def test_literal_null_strings_from_model_are_cleaned():
    a = AIAnalysis.model_validate({"title": "T", "summary": "S", "person_or_organization": "null", "their_commitment": "None",
                                   "follow_up_date_expression": "null", "response_window_expression": "undefined"})
    assert a.person_or_organization == "" and a.their_commitment == "" and a.follow_up_date_expression is None and a.response_window_expression is None

def test_missing_who_never_serialises_as_null_text(monkeypatch):
    fake = {"title": "T", "summary": "S", "person_or_organization": "null", "their_commitment": None}
    monkeypatch.setattr(config, "AI_PROVIDER", "gemini"); monkeypatch.setattr(config, "GEMINI_API_KEY", "k")
    monkeypatch.setattr(ai_providers.GeminiProvider, "_structured", lambda *a, **k: fake)
    with TestClient(app) as c:
        d = c.post("/api/analyze", json={"text": "x"}).json()
        assert d["person_or_organization"] == "" and d["their_commitment"] == ""
        f = c.post("/api/followups", json={"title": "T", "person_or_organization": "null", "pending_action": "None"}).json()
        assert f["person_or_organization"] == "" and f["pending_action"] == ""

def test_frontend_guards_against_null_text():
    with TestClient(app) as cl:
        html = cl.get("/").text
    assert "const cl=" in html and "The sender" in html and "Unknown sender" not in html

def test_canonical_date_drives_created_followup_bucket():
    """The date the analysis returns is the date that is stored, bucketed and flagged overdue/due-today."""
    with TestClient(app) as c:
        a = c.post("/api/analyze", json={"text": BASE + "If you don't hear back, please check back with me tomorrow."}).json()
        assert a["follow_up_date"] == (today_local() + timedelta(days=1)).isoformat() and a["follow_up_source"] == "explicit"
        f = c.post("/api/followups", json={"title": a["title"], "follow_up_date": a["follow_up_date"]}).json()
        assert f["follow_up_date"] == a["follow_up_date"] and f["bucket"] == "upcoming"
        today_f = c.post("/api/followups", json={"title": "t", "follow_up_date": today_local().isoformat()}).json()
        past_f = c.post("/api/followups", json={"title": "p", "follow_up_date": (today_local() - timedelta(days=1)).isoformat()}).json()
        assert today_f["bucket"] == "today" and past_f["bucket"] == "overdue"
