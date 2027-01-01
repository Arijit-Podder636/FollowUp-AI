"""Drives the real UI in headless Chromium. Needs: pip install playwright && playwright install chromium
Run: python tests/browser_check.py   (screenshots go to tests/screenshots/)"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from playwright.sync_api import sync_playwright, expect
from _server import server, new_db
from fake_gemini import FakeGemini

LIVE = "--fake-gemini" in sys.argv  # real google-genai SDK -> local fake Gemini server (simulation, not Google)
FAKE = FakeGemini() if LIVE else None
EXTRA = {"GEMINI_API_KEY": "fake-test-key", "GEMINI_BASE_URL": FAKE.url} if LIVE else {}
print(f"== BROWSER: {'simulated Gemini (real SDK, fake server)' if LIVE else 'Demo Mode (no key)'} ==")

SHOTS = os.path.join(os.path.dirname(__file__), "screenshots"); os.makedirs(SHOTS, exist_ok=True)
MSG = "Hi, I applied for the Data Analyst internship at Orbit Analytics two weeks ago. The recruiter said I would hear back within 5 working days. I haven't received an update yet."
results = []
def ok(name): results.append(name); print("PASS", name)

with server(new_db(), seed=True, extra_env=EXTRA) as base, sync_playwright() as p:
    b = p.chromium.launch(); ctx = b.new_context(viewport={"width": 1280, "height": 900}); pg = ctx.new_page()
    errors = []; pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.goto(base); expect(pg.get_by_text("Here's what needs your attention.")).to_be_visible()
    expect(pg.get_by_role("heading", name="Scholarship Office")).to_be_visible()
    expect(pg.get_by_text("AI Status:")).to_contain_text("Connected · gemini" if LIVE else "Demo Mode"); pg.screenshot(path=f"{SHOTS}/1_dashboard.png"); ok("1-2 dashboard loads with seed data + correct AI status label")
    # empty input
    pg.get_by_role("link", name="Analyze").click(); pg.get_by_role("button", name="Analyze with AI").click()
    expect(pg.get_by_text("Paste a message first.")).to_be_visible(); ok("empty input shows error")
    # AI failure + network failure
    pg.route("**/api/analyze", lambda r: r.fulfill(status=503, json={"detail": "AI analysis is temporarily unavailable. Please try again."}))
    pg.fill("#txt", MSG); pg.get_by_role("button", name="Analyze with AI").click()
    expect(pg.get_by_text("temporarily unavailable")).to_be_visible(); ok("AI failure (503) shows friendly error")
    pg.unroute("**/api/analyze"); pg.route("**/api/analyze", lambda r: r.abort())
    pg.get_by_role("button", name="Analyze with AI").click(); expect(pg.get_by_text("Cannot reach the server")).to_be_visible(); ok("network failure shows friendly error")
    pg.unroute("**/api/analyze")
    # real analyze
    pg.get_by_role("button", name="Analyze with AI").click()
    expect(pg.get_by_role("heading", name="AI Understanding")).to_be_visible()
    for h in ("Recommended Action", "Follow-Up", "Priority", "Confidence", "Why this recommendation?"): expect(pg.get_by_role("heading", name=h)).to_be_visible()
    banner = pg.get_by_text("Demo Mode: results come from deterministic rules")
    (expect(banner).to_have_count(0) if LIVE else expect(banner).to_be_visible())
    expect(pg.locator("#fd")).not_to_have_value(""); pg.screenshot(path=f"{SHOTS}/2_analysis.png"); ok("3-7 analysis shows all fields + correct mode banner")
    pg.get_by_role("button", name="Create Follow-Up").click()
    expect(pg.get_by_role("heading", name="Situation")).to_be_visible(); expect(pg.get_by_role("heading", name="Why this recommendation?")).to_be_visible(); ok("8,10 created and detail opens (with explanation)")
    pg.get_by_role("button", name="Generate Follow-Up").click()
    expect(pg.locator("#draft")).not_to_have_value("", timeout=8000); expect(pg.get_by_text("AI-generated draft — review before sending.")).to_be_visible(); ok("11-12 draft generated + review notice")
    pg.fill("#draft", pg.input_value("#draft") + "\nP.S. Edited by me."); pg.get_by_role("button", name="Save edits").click(); expect(pg.get_by_text("Saved")).to_be_visible()
    ctx.grant_permissions(["clipboard-read", "clipboard-write"]); pg.get_by_role("button", name="Copy").click(); expect(pg.get_by_text("Copied to clipboard")).to_be_visible()
    assert "Edited by me" in pg.evaluate("navigator.clipboard.readText()"); ok("13 edit, save and copy (clipboard verified)")
    pg.get_by_role("button", name="Snooze").click(); pg.get_by_role("button", name="Tomorrow").click()
    expect(pg.locator(".tl")).to_contain_text("snoozed until"); expect(pg.locator(".badges")).to_contain_text("Scheduled"); ok("14-15 snooze via dialog updates timing + activity")
    pg.screenshot(path=f"{SHOTS}/3_detail.png", full_page=True)
    pg.get_by_role("button", name="Mark Complete").click(); expect(pg.get_by_text("Here's what needs your attention.")).to_be_visible(); ok("16 mark complete returns to dashboard")
    pg.get_by_role("link", name="Completed").click(); expect(pg.get_by_role("heading", name="Internship Application").first).to_be_visible(); ok("17 appears under Completed")
    pg.reload(); expect(pg.get_by_role("heading", name="Internship Application").first).to_be_visible(); ok("18-19 persists after refresh")
    # search + filter
    pg.get_by_role("link", name="Follow Ups").click(); pg.fill("#q", "Scholarship"); expect(pg.get_by_role("heading", name="Scholarship Office")).to_be_visible()
    expect(pg.locator("article")).to_have_count(1); ok("search works")
    pg.fill("#q", ""); pg.select_option("#fp", "urgent"); expect(pg.locator("article").first).to_contain_text("urgent"); ok("priority filter works")
    pg.get_by_role("link", name="Dashboard").click(); pg.get_by_role("button", name="Load Demo Scenario").click()
    expect(pg.get_by_role("heading", name="Why this recommendation?")).to_be_visible(timeout=8000); expect(pg.locator("#fd")).to_have_value(__import__("datetime").date.today().isoformat())
    ok("Load Demo Scenario auto-analyzes and lands on today's date"); pg.get_by_role("button", name="Create Follow-Up").click(); expect(pg.get_by_role("heading", name="Situation")).to_be_visible()
    expect(pg.locator(".badges")).to_contain_text("Follow Up Today"); ok("demo scenario creates a Follow Up Today item")
    pg.set_viewport_size({"width": 390, "height": 800}); pg.get_by_role("link", name="Dashboard", exact=True).click(); expect(pg.get_by_role("heading", name="Follow Up Today")).to_be_visible()
    assert pg.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"); pg.screenshot(path=f"{SHOTS}/4_mobile.png"); ok("mobile layout has no horizontal overflow")
    assert not errors, errors; ok("no JavaScript errors")
    b.close()
print(f"BROWSER CHECK OK ({len(results)} checks)")
if FAKE: FAKE.stop()
