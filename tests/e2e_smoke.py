"""End-to-end API workflow against a real server process. Run: python tests/e2e_smoke.py"""
import json, sys, urllib.error, urllib.request
sys.path.insert(0, __import__("os").path.dirname(__file__))
from _server import server, new_db
from fake_gemini import FakeGemini

LIVE = "--fake-gemini" in sys.argv  # real google-genai SDK -> local fake Gemini server (simulation, not Google)
FAKE = FakeGemini() if LIVE else None
EXTRA = {"GEMINI_API_KEY": "fake-test-key", "GEMINI_BASE_URL": FAKE.url} if LIVE else {}
MODE = "ai" if LIVE else "demo"
print(f"== E2E: {'simulated Gemini (real SDK, fake server)' if LIVE else 'Demo Mode (no key)'} ==")

TEXT = "I submitted my internship application two weeks ago. You mentioned that I would hear back within 5 working days. I haven't received an update yet."

def call(base, method, path, body=None):
    req = urllib.request.Request(base + "/api" + path, json.dumps(body).encode() if body is not None else None,
                                 {"content-type": "application/json"}, method=method)
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read() or "null")

def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond: sys.exit(1)

db = new_db()
with server(db, seed=True, extra_env=EXTRA) as base:
    h = call(base, "GET", "/health"); check(h["ai_mode"] == MODE, f"health reports {h['ai_label']}")
    before = call(base, "GET", "/dashboard")["stats"]
    check(before["completed"] == 2 and before["today"] >= 3, f"seed data on dashboard {before}")
    a = call(base, "POST", "/analyze", {"text": TEXT})
    check(a["mode"] == MODE and a["priority"] == "high" and a["reasoning"], "analyze returns priority + explanation")
    f = call(base, "POST", "/followups", {**{k: a[k] for k in ("title", "summary", "person_or_organization", "pending_action",
        "follow_up_date", "priority", "recommended_action", "reasoning")}, "original_text": TEXT, "analysis_mode": MODE})
    check(f["bucket"] == "today", "created follow-up appears under Follow Up Today")
    check(call(base, "GET", "/dashboard")["stats"]["today"] == before["today"] + 1, "dashboard count increased")
    check(call(base, "GET", f"/followups/{f['id']}")["id"] == f["id"], "open follow-up")
    d = call(base, "POST", f"/followups/{f['id']}/draft", {"tone": "professional"})
    check(d["mode"] == MODE and d["draft"], "draft generated")
    s = call(base, "POST", f"/followups/{f['id']}/snooze", {"option": "in_3_days"})
    check(s["bucket"] == "upcoming", f"snoozed to {s['follow_up_date']}")
    c = call(base, "POST", f"/followups/{f['id']}/complete")
    check(c["status"] == "completed" and c["completed_at"], "completed")
    try: call(base, "POST", "/analyze", {"text": ""}); check(False, "empty input rejected")
    except urllib.error.HTTPError as e: check(e.code == 422, "empty input rejected (422)")
# restart on the same DB: persistence
with server(db, extra_env=EXTRA) as base:
    g = call(base, "GET", f"/followups/{f['id']}")
    check(g["status"] == "completed" and g["ai_generated_draft"], "state persisted across server restart")
    kinds = [x["kind"] for x in call(base, "GET", f"/followups/{f['id']}/activity")]
    check(kinds == ["analyzed", "created", "draft_generated", "snoozed", "completed"], f"activity persisted {kinds}")
print("E2E OK")
if FAKE: FAKE.stop()
