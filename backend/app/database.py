from datetime import date, datetime, timezone
from sqlalchemy import create_engine, String, Text, Float, Integer, Boolean, Date, DateTime
from sqlalchemy.orm import sessionmaker, DeclarativeBase, Mapped, mapped_column
from .config import DATABASE_URL


def _normalize_db_url(url: str) -> str:
    """Normalize Render / Neon / Supabase Postgres URLs for SQLAlchemy + psycopg v3."""
    if url.startswith("postgres://"):
        return "postgresql+psycopg://" + url[len("postgres://"):]
    if url.startswith("postgresql://") and "+psycopg" not in url and "+psycopg2" not in url:
        return "postgresql+psycopg://" + url[len("postgresql://"):]
    return url


_DB_URL = _normalize_db_url(DATABASE_URL)
_IS_SQLITE = _DB_URL.startswith("sqlite")

engine = create_engine(
    _DB_URL,
    connect_args={"check_same_thread": False} if _IS_SQLITE else {},
    pool_pre_ping=not _IS_SQLITE,
)
SessionLocal = sessionmaker(bind=engine, autoflush=False)

class Base(DeclarativeBase):
    pass

class FollowUp(Base):
    __tablename__ = "followups"
    id: Mapped[int] = mapped_column(primary_key=True)
    title: Mapped[str] = mapped_column(String(200))
    original_text: Mapped[str] = mapped_column(Text, default="")
    summary: Mapped[str] = mapped_column(Text, default="")
    intent: Mapped[str] = mapped_column(String(60), default="general")
    status: Mapped[str] = mapped_column(String(30), default="waiting", index=True)
    person_or_organization: Mapped[str] = mapped_column(String(200), default="")
    pending_action: Mapped[str] = mapped_column(Text, default="")
    expected_response: Mapped[str] = mapped_column(Text, default="")
    their_commitment: Mapped[str] = mapped_column(Text, default="", server_default="")
    follow_up_condition: Mapped[str] = mapped_column(Text, default="", server_default="")
    deadline: Mapped[date | None] = mapped_column(Date, nullable=True)
    follow_up_date: Mapped[date | None] = mapped_column(Date, nullable=True, index=True)
    priority: Mapped[str] = mapped_column(String(10), default="medium", index=True)
    confidence: Mapped[float] = mapped_column(Float, default=0.5)
    recommended_action: Mapped[str] = mapped_column(Text, default="")
    reasoning: Mapped[str] = mapped_column(Text, default="")
    ai_generated_draft: Mapped[str] = mapped_column(Text, default="")
    embedding_json: Mapped[str] = mapped_column(Text, default="", server_default="")
    previous_status: Mapped[str | None] = mapped_column(String(30), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=lambda: datetime.now(timezone.utc).replace(tzinfo=None),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=lambda: datetime.now(timezone.utc).replace(tzinfo=None),
        onupdate=lambda: datetime.now(timezone.utc).replace(tzinfo=None),
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime,
        nullable=True,
    )

class Activity(Base):
    __tablename__ = "activities"
    id: Mapped[int] = mapped_column(primary_key=True)
    followup_id: Mapped[int] = mapped_column(index=True)
    kind: Mapped[str] = mapped_column(String(30))
    message: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=lambda: datetime.now(timezone.utc).replace(tzinfo=None),
    )

class FeedbackPair(Base):
    """Human-in-the-loop preference pairs captured when users edit AI drafts or fields."""
    __tablename__ = "feedback_pairs"
    id: Mapped[int] = mapped_column(primary_key=True)
    followup_id: Mapped[int] = mapped_column(index=True)
    kind: Mapped[str] = mapped_column(String(30), default="draft_edit")
    tone: Mapped[str] = mapped_column(String(30), default="professional")
    intent: Mapped[str] = mapped_column(String(60), default="general")
    original_text: Mapped[str] = mapped_column(Text, default="")
    ai_output: Mapped[str] = mapped_column(Text, default="")
    user_output: Mapped[str] = mapped_column(Text, default="")
    edit_distance_ratio: Mapped[float] = mapped_column(Float, default=0.0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=lambda: datetime.now(timezone.utc).replace(tzinfo=None),
    )

class TelemetryEvent(Base):
    """AI observability log per analyze/draft request."""
    __tablename__ = "telemetry_events"
    id: Mapped[int] = mapped_column(primary_key=True)
    endpoint: Mapped[str] = mapped_column(String(30), index=True)
    provider: Mapped[str] = mapped_column(String(30), default="demo")
    model: Mapped[str] = mapped_column(String(80), default="")
    routing_path: Mapped[str] = mapped_column(String(40), default="local_ml_hybrid")
    latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    input_tokens_est: Mapped[int] = mapped_column(Integer, default=0)
    output_tokens_est: Mapped[int] = mapped_column(Integer, default=0)
    pii_redacted_count: Mapped[int] = mapped_column(Integer, default=0)
    success: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=lambda: datetime.now(timezone.utc).replace(tzinfo=None),
    )

def init_db():
    Base.metadata.create_all(engine)
    _add_missing_columns()

def _add_missing_columns():
    """Dialect-safe forward-only migration for both SQLite and Postgres."""
    from sqlalchemy import inspect, text
    have = {c["name"] for c in inspect(engine).get_columns("followups")}
    with engine.begin() as conn:
        for col in ("their_commitment", "follow_up_condition", "embedding_json"):
            if col not in have:
                conn.execute(text(f"ALTER TABLE followups ADD COLUMN {col} TEXT NOT NULL DEFAULT ''"))

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
