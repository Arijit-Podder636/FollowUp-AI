"""python -m app.seed [--reset]  -> realistic demo records relative to today."""
import sys
from datetime import datetime, timedelta
from .database import SessionLocal, FollowUp, Activity, init_db, Base, engine
from .dates import today_local

def run(reset: bool = False):
    if reset: Base.metadata.drop_all(engine)
    init_db()
    t, now = today_local(), datetime.utcnow()
    d = lambda n: t + timedelta(days=n)
    rows = [
        ("Internship Application", "Acme Labs Recruiter", "high", d(-2), "waiting", "Said I'd hear back within 5 working days; nothing yet.", "Follow up with recruiter"),
        ("Scholarship Office", "Merit Scholarship Office", "urgent", d(0), "waiting", "Documents were due for review; confirmation not received.", "Confirm documents were received"),
        ("Freelance Client", "Riya Sharma (Client)", "medium", d(0), "waiting", "Sent invoice and logo drafts; no reply for a week.", "Nudge client on feedback"),
        ("College Administration", "Registrar's Office", "medium", d(2), "waiting", "Requested a bonafide certificate; promised in 7 days.", "Check certificate status"),
        ("Recruiter", "Nova Systems HR", "high", d(1), "waiting", "Interview done; expecting decision this week.", "Ask for decision timeline"),
        ("Customer Support", "LaptopCare Support", "low", d(3), "waiting", "Ticket raised for warranty claim; auto-reply only.", "Ask for ticket update"),
        ("Job Application", "Orbit Analytics", "high", d(6), "scheduled", "Applied for Data Analyst role; follow up after a week.", "Send follow-up email"),
        ("Project Proposal", "Prof. Mehta", "medium", d(9), "scheduled", "Submitted capstone proposal; review expected in two weeks.", "Ask for proposal feedback"),
    ]
    with SessionLocal() as db:
        if db.query(FollowUp).count() and not reset:
            print("Database already has data; use --reset to recreate."); return
        for title, org, pr, fu, st, summ, act in rows:
            db.add(FollowUp(title=title, person_or_organization=org, priority=pr, follow_up_date=fu, status=st,
                summary=summ, pending_action=act, recommended_action=act, original_text=summ, confidence=0.9,
                reasoning="Expected response window and context suggest a follow-up is appropriate.",
                created_at=now - timedelta(days=5)))
        for title, org, summ, hrs in [("College Registration", "Registrar's Office", "Course registration confirmed.", 2),
                                      ("Internship Interview", "Helix Corp", "Interview scheduled and confirmed.", 26)]:
            db.add(FollowUp(title=title, person_or_organization=org, summary=summ, priority="medium", status="completed",
                previous_status="waiting", follow_up_date=d(-4), created_at=now - timedelta(days=6),
                completed_at=now - timedelta(hours=hrs), confidence=0.9))
        db.flush()
        for f in db.query(FollowUp).all():
            db.add(Activity(followup_id=f.id, kind="created", message="Follow-up created (seed data)", created_at=f.created_at))
            if f.completed_at: db.add(Activity(followup_id=f.id, kind="completed", message="Marked completed", created_at=f.completed_at))
        db.commit()
    print("Seeded demo data.")

if __name__ == "__main__":
    run("--reset" in sys.argv)
