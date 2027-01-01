"""Local stand-in for the Gemini REST API (generateContent). Lets the REAL google-genai SDK run offline.
This is a test double, NOT Google's service: it returns canned, schema-shaped JSON."""
import json, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ANALYSIS = {
    "title": "Internship Application", "summary": "Waiting for an update on an internship application.",
    "intent": "application_followup", "status": "waiting_for_response", "person_or_organization": "Recruiter",
    "pending_action": "Follow up with recruiter", "expected_response": "Application status update",
    "follow_up_required": True, "anchor_expression": "two weeks ago", "response_window_expression": "within 5 working days",
    "deadline_expression": None, "priority": "high", "confidence": 0.94,
    "recommended_action": "Send a polite follow-up message",
    "reasoning": "The recruiter promised a reply within 5 working days, which has already passed."}
DRAFT = {"draft": "Dear Recruiter,\n\nI hope you are well. I'm following up on my internship application, submitted two weeks ago. "
                  "You mentioned I would hear back within 5 working days, and I haven't received an update yet. "
                  "Could you let me know the current status?\n\nThank you,\n[Your name]"}

class FakeGemini:
    """behavior: ok | http500 | http429 | empty | garbage | fenced | nulls | bad_priority | no_title | extra_dates"""
    def __init__(self, behavior="ok"):
        self.behavior, self.requests = behavior, []
        outer = self
        class H(BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))) or b"{}")
                outer.requests.append({"path": self.path, "key": self.headers.get("x-goog-api-key"), "body": body})
                status, payload = outer._respond(body)
                raw = json.dumps(payload).encode()
                self.send_response(status); self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(raw))); self.end_headers(); self.wfile.write(raw)
        self._srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self._srv.server_address[1]}"
        threading.Thread(target=self._srv.serve_forever, daemon=True).start()

    def _respond(self, body):
        b = self.behavior
        if b == "http500": return 500, {"error": {"code": 500, "message": "internal", "status": "INTERNAL"}}
        if b == "http429": return 429, {"error": {"code": 429, "message": "quota", "status": "RESOURCE_EXHAUSTED"}}
        schema = json.dumps(body.get("generationConfig", {}).get("responseJsonSchema", {}))
        is_analysis = "anchor_expression" in schema
        data = dict(ANALYSIS if is_analysis else DRAFT)
        text = json.dumps(data)
        if b == "empty": text = ""
        elif b == "garbage": text = "I'm sorry, I can't help with that."
        elif b == "fenced": text = "```json\n" + text + "\n```"
        elif b == "nulls" and is_analysis: text = json.dumps({**data, "intent": None, "deadline_expression": None, "person_or_organization": None})
        elif b == "bad_priority" and is_analysis: text = json.dumps({**data, "priority": "SUPER", "confidence": 5})
        elif b == "no_title" and is_analysis: text = json.dumps({k: v for k, v in data.items() if k != "title"})
        elif b == "extra_dates" and is_analysis: text = json.dumps({**data, "follow_up_date": "2020-01-01"})
        return 200, {"candidates": [{"content": {"role": "model", "parts": [{"text": text}]}, "finishReason": "STOP", "index": 0}],
                     "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 10, "totalTokenCount": 20}}

    def stop(self): self._srv.shutdown(); self._srv.server_close()
