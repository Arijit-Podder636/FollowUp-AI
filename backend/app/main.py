import asyncio
import logging
import time
from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from fastapi import FastAPI, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import select, or_
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session
from . import ai_service, config
from .database import FollowUp, Activity, FeedbackPair, TelemetryEvent, get_db, init_db
from .dates import today_local
from .schemas import *
from .ml.rag import (
    build_followup_document,
    active_embedding_backend,
    embed_text_with_meta,
    retrieve_matching_threads,
    semantic_rank_followups,
    serialize_embedding,
)
from .ml.feedback import (
    build_dpo_jsonl,
    compute_edit_distance_ratio,
    format_few_shot_block,
    retrieve_style_examples,
)
from .ml.telemetry import estimate_tokens, load_ablation_report, load_latest_eval_report, percentile
from .ml.triage import load_triage_model

log = logging.getLogger("followup")

@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield

app = FastAPI(
    title="FollowUp AI",
    version="2.0.0",
    lifespan=lifespan,
)

STATIC = Path(__file__).parent / "static"
AI_DOWN = "AI analysis is temporarily unavailable. Please try again."

@app.exception_handler(ai_service.AIUnavailable)
async def _ai(_: Request, __):
    return JSONResponse({"detail": AI_DOWN}, status_code=503)

@app.exception_handler(SQLAlchemyError)
async def _db(_: Request, e):
    log.exception("db error")
    return JSONResponse({"detail": "Something went wrong saving your data. Please try again."}, status_code=500)

@app.exception_handler(Exception)
async def _any(_: Request, e):
    log.exception("unhandled")
    return JSONResponse({"detail": "Unexpected error. Please try again."}, status_code=500)

def bucket_of(f: FollowUp, today: date) -> tuple[str, int]:
    if f.status == "completed": return "completed", 0
    if f.status == "cancelled": return "cancelled", 0
    d = f.follow_up_date
    if d and d < today: return "overdue", (today - d).days
    if d and d == today: return "today", 0
    if f.status in ("scheduled", "snoozed") and d: return "upcoming", 0
    return "waiting", 0

def out(f: FollowUp) -> FollowUpOut:
    o = FollowUpOut.model_validate(f)
    o.bucket, o.days_overdue = bucket_of(f, today_local())
    return o

def log_activity(db: Session, f: FollowUp, kind: str, message: str, at: datetime | None = None):
    db.add(
        Activity(
            followup_id=f.id,
            kind=kind,
            message=message,
            created_at=at or datetime.now(timezone.utc).replace(tzinfo=None),
        )
    )

def record_telemetry(
    db: Session,
    endpoint: str,
    provider: str,
    model: str,
    routing_path: str,
    latency_ms: int,
    input_tokens_est: int,
    output_tokens_est: int,
    pii_redacted_count: int = 0,
    success: bool = True,
):
    try:
        db.add(
            TelemetryEvent(
                endpoint=endpoint,
                provider=provider or "demo",
                model=model or "",
                routing_path=routing_path or "local_ml_hybrid",
                latency_ms=int(latency_ms or 0),
                input_tokens_est=int(input_tokens_est or 0),
                output_tokens_est=int(output_tokens_est or 0),
                pii_redacted_count=int(pii_redacted_count or 0),
                success=success,
            )
        )
        db.commit()
    except Exception:
        db.rollback()

def _compute_embedding_for_followup(f: FollowUp) -> str:
    doc = build_followup_document(f.title, f.person_or_organization, f.summary, f.their_commitment, f.original_text)
    vec, backend = embed_text_with_meta(doc)
    return serialize_embedding(vec, backend)

def get_or_404(db: Session, id: int) -> FollowUp:
    f = db.get(FollowUp, id)
    if not f: raise HTTPException(404, "Follow-up not found.")
    return f

@app.get("/api/health")
def health():
    return {"status": "ok", **ai_service.status(), "timezone": config.TIMEZONE, "today": today_local().isoformat()}

@app.post("/api/analyze", response_model=AnalysisResult)
async def analyze(body: AnalyzeIn, db: Session = Depends(get_db)):
    text = body.text.strip()
    if not text:
        raise HTTPException(422, "Please paste a message to analyze.")
    st = ai_service.status()
    try:
        res = await asyncio.to_thread(ai_service.analyze, text, today_local())
    except ai_service.AIUnavailable:
        record_telemetry(
            db, "analyze", st["ai_provider"], st["ai_model"] or "",
            "llm_escalated", 0, estimate_tokens(text), 0, 0, False,
        )
        raise

    # Thread-aware RAG: retrieve top-3 semantically similar open follow-ups & detect resolution
    open_rows = list(db.scalars(select(FollowUp).where(FollowUp.status != "completed")))
    candidates = [
        {
            "id": r.id,
            "title": r.title,
            "person_or_organization": r.person_or_organization,
            "summary": r.summary,
            "their_commitment": r.their_commitment,
            "original_text": r.original_text,
            "status": r.status,
            "embedding_json": r.embedding_json,
        }
        for r in open_rows
    ]
    matches = retrieve_matching_threads(text, candidates, top_k=3, min_similarity=0.30)
    res.matched_threads = [
        ThreadMatchOut(
            followup_id=m.followup_id,
            title=m.title,
            person_or_organization=m.person_or_organization,
            status=m.status,
            similarity=m.similarity,
            transition=m.transition,
            transition_reason=m.transition_reason,
        )
        for m in matches
    ]

    out_tokens = 0 if res.routing_path == "local_ml_fast_path" else estimate_tokens(res.summary + " " + res.reasoning)
    in_tokens = 0 if res.routing_path == "local_ml_fast_path" else estimate_tokens(text)
    record_telemetry(
        db,
        endpoint="analyze",
        provider=st["ai_provider"],
        model=st["ai_model"] or "",
        routing_path=res.routing_path or "local_ml_hybrid",
        latency_ms=res.latency_ms or 0,
        input_tokens_est=in_tokens,
        output_tokens_est=out_tokens,
        pii_redacted_count=res.pii_redacted_count,
        success=True,
    )
    return res

@app.post("/api/demo/seed")
def seed_demo_workspace(force: bool = False, db: Session = Depends(get_db)):
    """Populate a realistic 4-item demo workspace (overdue, due today, waiting, completed)."""
    existing = db.query(FollowUp).count()
    if existing > 0 and not force:
        return {"created": 0, "message": "Workspace already has follow-ups."}
    t = today_local()
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    demo_items = [
        dict(
            title="ML Intern Application",
            person_or_organization="Acme Labs Recruiter",
            priority="high",
            follow_up_date=t - timedelta(days=2),
            status="waiting",
            intent="application_followup",
            summary="Submitted ML internship application two weeks ago; promised a reply within 5 working days.",
            their_commitment="Forward application to hiring manager and share update within 5 working days.",
            pending_action="Send a polite follow-up checking on interview shortlist status.",
            expected_response="Interview invite or application status update",
            follow_up_condition="If no update arrives after 5 working days",
            recommended_action="Follow up with Acme Labs Recruiter today.",
            reasoning="The promised 5-working-day response window passed 2 days ago without an update.",
            original_text="Hi, thanks for applying to the ML Intern role at Acme Labs two weeks ago. I'll forward your resume to the hiring manager and you should hear back within 5 working days.",
            confidence=0.92,
            created_at=now - timedelta(days=7),
        ),
        dict(
            title="Scholarship Document Verification",
            person_or_organization="Merit Scholarship Office",
            priority="urgent",
            follow_up_date=t,
            status="waiting",
            intent="general_followup",
            summary="Uploaded transcripts and fee receipt; confirmation of receipt is due today.",
            their_commitment="Verify submitted documents and send confirmation email before deadline.",
            pending_action="Confirm that all uploaded documents were verified.",
            expected_response="Written verification confirmation",
            follow_up_condition="If verification email does not arrive today",
            recommended_action="Check in with the Merit Scholarship Office today before closing hours.",
            reasoning="Verification confirmation was expected today ahead of the disbursement cutoff.",
            original_text="We received your scholarship packet last Monday. Our office verifies documents within 5 working days—please check back today if you haven't received confirmation.",
            confidence=0.95,
            created_at=now - timedelta(days=5),
        ),
        dict(
            title="Capstone Proposal Feedback",
            person_or_organization="Prof. Mehta",
            priority="medium",
            follow_up_date=t + timedelta(days=4),
            status="scheduled",
            intent="general_followup",
            summary="Shared draft capstone proposal for review; feedback expected early next week.",
            their_commitment="Review the capstone methodology section and share comments.",
            pending_action="Follow up for proposal sign-off if no comments arrive.",
            expected_response="Approval or revision notes on proposal",
            follow_up_condition="If no feedback by next week",
            recommended_action="Wait until the scheduled check-in date, then ask for feedback.",
            reasoning="Still within the review window Prof. Mehta requested.",
            original_text="Thanks for sending over the capstone proposal. I'll review it over the next few days—feel free to check back next week if you haven't heard from me.",
            confidence=0.88,
            created_at=now - timedelta(days=2),
        ),
        dict(
            title="Technical Interview Confirmation",
            person_or_organization="Helix Corp Talent Team",
            priority="high",
            follow_up_date=t - timedelta(days=3),
            status="completed",
            previous_status="waiting",
            intent="application_followup",
            summary="Confirmed interview slot and received calendar invite from Helix Corp.",
            their_commitment="Send calendar invite and coding round link.",
            pending_action="Confirm attendance for the technical interview.",
            expected_response="Calendar invite with meeting link",
            follow_up_condition="If invite is missing 24 hours before interview",
            recommended_action="No further action needed.",
            reasoning="The recruiter sent the invite and the follow-up was completed.",
            original_text="We'd love to schedule your technical interview. I'll send the calendar invite within 24 hours.",
            confidence=0.94,
            created_at=now - timedelta(days=6),
            completed_at=now - timedelta(hours=5),
        ),
    ]
    created = []
    for item in demo_items:
        f = FollowUp(**item)
        f.embedding_json = _compute_embedding_for_followup(f)
        db.add(f)
        db.flush()
        log_activity(db, f, "analyzed", "AI analyzed communication (demo workspace)", f.created_at)
        log_activity(db, f, "created", "Follow-up created", f.created_at)
        if f.completed_at:
            log_activity(db, f, "completed", "Marked completed", f.completed_at)
        created.append(f.id)
    db.commit()
    return {"created": len(created), "ids": created}

@app.post("/api/followups", response_model=FollowUpOut, status_code=201)
def create(body: FollowUpIn, db: Session = Depends(get_db)):
    data = body.model_dump()
    analyzed_at, mode = data.pop("analyzed_at"), data.pop("analysis_mode")
    if analyzed_at and analyzed_at.tzinfo:
        analyzed_at = analyzed_at.astimezone(timezone.utc).replace(tzinfo=None)
    data["status"] = "scheduled" if data["follow_up_date"] and data["follow_up_date"] > today_local() else "waiting"
    f = FollowUp(**data)
    f.embedding_json = _compute_embedding_for_followup(f)
    db.add(f); db.flush()
    if mode:
        label = "AI analyzed communication" if mode == "ai" else "Demo Mode analysis (rule-based, not a live AI model)"
        log_activity(db, f, "analyzed", label, analyzed_at)
    log_activity(db, f, "created", "Follow-up created")
    db.commit(); db.refresh(f)
    return out(f)

@app.get("/api/followups", response_model=list[FollowUpOut])
def list_(q: str = "", priority: str = "", status: str = "", semantic: bool = False,
          date_from: date | None = None, date_to: date | None = None, db: Session = Depends(get_db)):
    stmt = select(FollowUp).order_by(FollowUp.follow_up_date.is_(None), FollowUp.follow_up_date, FollowUp.id.desc())
    if q and not semantic:
        like = f"%{q}%"
        stmt = stmt.where(or_(FollowUp.title.ilike(like), FollowUp.person_or_organization.ilike(like),
                              FollowUp.summary.ilike(like), FollowUp.status.ilike(like)))
    if priority: stmt = stmt.where(FollowUp.priority == priority)
    if date_from: stmt = stmt.where(FollowUp.follow_up_date >= date_from)
    if date_to: stmt = stmt.where(FollowUp.follow_up_date <= date_to)
    rows = list(db.scalars(stmt))

    if q and semantic:
        ranked = semantic_rank_followups(q, [(r, r.embedding_json) for r in rows])
        rows = [r for r, score in ranked if score >= 0.15]

    items = [out(f) for f in rows]
    if status == "attention":
        return [i for i in items if i.bucket in ("overdue", "today")]
    return [i for i in items if i.bucket == status or i.status == status] if status else items

@app.get("/api/followups/{id}", response_model=FollowUpOut)
def get_one(id: int, db: Session = Depends(get_db)):
    return out(get_or_404(db, id))

@app.patch("/api/followups/{id}", response_model=FollowUpOut)
def patch(id: int, body: FollowUpPatch, db: Session = Depends(get_db)):
    f = get_or_404(db, id)
    changes = {k: v for k, v in body.model_dump(exclude_unset=True).items() if v is not None}

    # Capture structured human-in-the-loop preference pair when user edits an AI draft
    if "ai_generated_draft" in changes and changes["ai_generated_draft"] != f.ai_generated_draft:
        if (f.ai_generated_draft or "").strip() and (changes["ai_generated_draft"] or "").strip():
            db.add(
                FeedbackPair(
                    followup_id=f.id,
                    kind="draft_edit",
                    tone="professional",
                    intent=f.intent or "general",
                    original_text=f.original_text or f.summary or f.title,
                    ai_output=f.ai_generated_draft,
                    user_output=changes["ai_generated_draft"],
                    edit_distance_ratio=compute_edit_distance_ratio(f.ai_generated_draft, changes["ai_generated_draft"]),
                )
            )
        log_activity(db, f, "draft_edited", "Draft edited and saved")

    detail_changed = [k for k, v in changes.items() if k != "ai_generated_draft" and getattr(f, k) != v]
    if detail_changed:
        before_snap = {k: str(getattr(f, k)) for k in detail_changed}
        after_snap = {k: str(changes[k]) for k in detail_changed}
        db.add(
            FeedbackPair(
                followup_id=f.id,
                kind="field_edit",
                tone="",
                intent=f.intent or "general",
                original_text=f.original_text or f.title,
                ai_output=str(before_snap),
                user_output=str(after_snap),
                edit_distance_ratio=compute_edit_distance_ratio(str(before_snap), str(after_snap)),
            )
        )
        log_activity(db, f, "edited", "Follow-up details edited")

    if "title" in changes and not changes["title"].strip():
        raise HTTPException(422, "Title can't be empty.")
    for k, v in changes.items():
        setattr(f, k, v.strip() if isinstance(v, str) and k != "ai_generated_draft" else v)
    if detail_changed:
        f.embedding_json = _compute_embedding_for_followup(f)
    db.commit(); db.refresh(f)
    return out(f)

@app.delete("/api/followups/{id}", status_code=204)
def delete(id: int, db: Session = Depends(get_db)):
    f = get_or_404(db, id)
    db.query(Activity).filter(Activity.followup_id == id).delete()
    db.delete(f); db.commit()

@app.get("/api/followups/{id}/activity", response_model=list[ActivityOut])
def activity(id: int, db: Session = Depends(get_db)):
    get_or_404(db, id)
    return list(db.scalars(select(Activity).where(Activity.followup_id == id).order_by(Activity.created_at, Activity.id)))

@app.post("/api/followups/{id}/draft")
async def make_draft(id: int, body: DraftIn, db: Session = Depends(get_db)):
    f = get_or_404(db, id)
    st = ai_service.status()

    # Dynamic few-shot personalization from past user draft edits
    fb_rows = list(db.scalars(select(FeedbackPair).where(FeedbackPair.kind == "draft_edit").order_by(FeedbackPair.id.desc()).limit(30)))
    style_examples = retrieve_style_examples(
        f.original_text or f.summary or f.title,
        body.tone,
        [{"kind": r.kind, "tone": r.tone, "original_text": r.original_text, "user_output": r.user_output} for r in fb_rows],
        top_k=2,
    )
    few_shot_block = format_few_shot_block(style_examples)

    # Prior thread context from activity log
    acts = list(db.scalars(select(Activity).where(Activity.followup_id == id).order_by(Activity.created_at.desc()).limit(4)))
    thread_ctx = "; ".join(a.message for a in acts) if acts else ""

    payload = {c: getattr(f, c) for c in ("title", "summary", "original_text", "person_or_organization", "pending_action")}
    t0 = time.perf_counter()
    try:
        text, mode, pii_count = await asyncio.to_thread(
            ai_service.draft, payload, body.tone, body.user_name, few_shot_block, thread_ctx
        )
    except ai_service.AIUnavailable:
        record_telemetry(db, "draft", st["ai_provider"], st["ai_model"] or "", "llm_escalated", 0, estimate_tokens(f.original_text or f.title), 0, 0, False)
        raise

    latency_ms = int((time.perf_counter() - t0) * 1000)
    f.ai_generated_draft = text
    log_activity(db, f, "draft_generated", f"Follow-up draft generated ({body.tone} tone{', demo template' if mode == 'demo' else ''})")
    db.commit()

    record_telemetry(
        db,
        endpoint="draft",
        provider=st["ai_provider"],
        model=st["ai_model"] or "",
        routing_path="llm_escalated" if mode == "ai" else "local_template",
        latency_ms=latency_ms,
        input_tokens_est=estimate_tokens((f.original_text or f.title) + few_shot_block),
        output_tokens_est=estimate_tokens(text),
        pii_redacted_count=pii_count,
        success=True,
    )
    return {
        "draft": text,
        "mode": mode,
        "tone": body.tone,
        "latency_ms": latency_ms,
        "few_shot_used": len(style_examples),
        "pii_redacted_count": pii_count,
    }

@app.post("/api/followups/{id}/complete", response_model=FollowUpOut)
def complete(id: int, db: Session = Depends(get_db)):
    f = get_or_404(db, id)
    if f.status != "completed":
        f.previous_status, f.status, f.completed_at = (
            f.status,
            "completed",
            datetime.now(timezone.utc).replace(tzinfo=None),
        )
        log_activity(db, f, "completed", "Marked completed")
        db.commit(); db.refresh(f)
    return out(f)

@app.post("/api/followups/{id}/snooze", response_model=FollowUpOut)
def snooze(id: int, body: SnoozeIn, db: Session = Depends(get_db)):
    f = get_or_404(db, id); t = today_local()
    if body.custom_date: new = body.custom_date
    elif body.option:
        new = {"later_today": t, "tomorrow": t + timedelta(days=1), "in_3_days": t + timedelta(days=3),
               "next_week": t + timedelta(days=7 - t.weekday())}[body.option]
    else: raise HTTPException(422, "Choose a snooze option or a custom date.")
    if new < t: raise HTTPException(422, "Snooze date can't be in the past.")
    f.previous_status, f.follow_up_date = f.status, new
    f.status, f.completed_at = ("waiting" if new == t else "snoozed"), None
    log_activity(db, f, "snoozed", f"Follow-up snoozed until {new:%b} {new.day}")
    db.commit(); db.refresh(f)
    return out(f)

@app.post("/api/followups/{id}/undo", response_model=FollowUpOut)
def undo_action(id: int, body: UndoIn | None = None, db: Session = Depends(get_db)):
    """Restore a follow-up's previous status (and optional date) after Complete or Snooze."""
    f = get_or_404(db, id)
    restored_status = (body.previous_status if body and body.previous_status else None) or f.previous_status or "waiting"
    if restored_status not in ("waiting", "scheduled", "snoozed", "cancelled"):
        restored_status = "waiting"
    f.status = restored_status
    f.completed_at = None
    if body and body.previous_follow_up_date is not None:
        f.follow_up_date = body.previous_follow_up_date
    log_activity(db, f, "undone", f"Reverted status to {restored_status}")
    db.commit(); db.refresh(f)
    return out(f)

@app.get("/api/ml/metrics")
def ml_metrics(db: Session = Depends(get_db)):
    """Live AI telemetry, Stage-1 classifier validation metrics, feedback counts, and latest eval benchmark."""
    events = list(db.scalars(select(TelemetryEvent).order_by(TelemetryEvent.id.desc()).limit(500)))
    analyze_events = [e for e in events if e.endpoint == "analyze"]
    latencies = [e.latency_ms for e in events if e.success]
    fast_path = sum(1 for e in analyze_events if e.routing_path == "local_ml_fast_path")
    offload_pct = round(100.0 * fast_path / len(analyze_events), 1) if analyze_events else 0.0
    total_pii = sum(e.pii_redacted_count for e in events)
    total_tokens = sum(e.input_tokens_est + e.output_tokens_est for e in events)
    fb_count = db.query(FeedbackPair).count()
    draft_fb = db.query(FeedbackPair).filter(FeedbackPair.kind == "draft_edit").count()
    triage = load_triage_model()

    return {
        "telemetry": {
            "total_requests": len(events),
            "analyze_requests": len(analyze_events),
            "local_ml_offload_pct": offload_pct,
            "p50_latency_ms": percentile(latencies, 0.50),
            "p95_latency_ms": percentile(latencies, 0.95),
            "pii_redacted_total": total_pii,
            "estimated_tokens_total": total_tokens,
            "feedback_pairs_total": fb_count,
            "draft_preference_pairs": draft_fb,
        },
        "triage_model": {
            "version": triage.version if triage else None,
            "validation_metrics": triage.metrics if triage else {},
        },
        "embedding_backend": active_embedding_backend(),
        "eval_report": load_latest_eval_report(),
        "ablation_report": load_ablation_report(),
    }

@app.get("/api/ml/export-dpo")
def export_dpo_dataset(db: Session = Depends(get_db)):
    """Export captured user draft edits as HuggingFace TRL / DPO JSONL preference pairs."""
    rows = list(db.scalars(select(FeedbackPair).where(FeedbackPair.kind == "draft_edit").order_by(FeedbackPair.id.asc())))
    payload = build_dpo_jsonl(
        [
            {
                "kind": r.kind,
                "tone": r.tone,
                "intent": r.intent,
                "original_text": r.original_text,
                "ai_output": r.ai_output,
                "user_output": r.user_output,
                "edit_distance_ratio": r.edit_distance_ratio,
            }
            for r in rows
        ]
    )
    return PlainTextResponse(
        content=payload,
        media_type="application/x-ndjson",
        headers={"Content-Disposition": 'attachment; filename="followup_dpo_preferences.jsonl"'},
    )

@app.get("/api/dashboard")
def dashboard(db: Session = Depends(get_db)):
    items = [out(f) for f in db.scalars(select(FollowUp).order_by(FollowUp.follow_up_date, FollowUp.id))]
    g = lambda *b: [i for i in items if i.bucket in b]
    done = g("completed")
    times = [(i.completed_at - i.created_at).total_seconds() / 3600 for i in done if i.completed_at]
    return {"today": g("overdue", "today"), "waiting": g("waiting"), "upcoming": g("upcoming"),
            "completed": sorted(done, key=lambda i: i.completed_at or i.created_at, reverse=True),
            "stats": {"today": len(g("overdue", "today")), "overdue": len(g("overdue")), "waiting": len(g("waiting")),
                      "upcoming": len(g("upcoming")), "completed": len(done),
                      "avg_completion_hours": round(sum(times) / len(times), 1) if times else None},
            "ai_mode": "ai" if ai_service.ai_enabled() else "demo"}

@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")

app.mount("/static", StaticFiles(directory=STATIC), name="static")
