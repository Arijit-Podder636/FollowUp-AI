from datetime import date, datetime
from typing import Literal, Optional
from pydantic import BaseModel, Field, field_validator

Priority = Literal["low", "medium", "high", "urgent"]
Tone = Literal["professional", "friendly", "concise", "formal"]

_EMPTY_WORDS = {"null", "none", "undefined", "n/a", "na", "nil", "unknown", "-", "—"}

def clean_text(v):
    """Never let None / 'null' / 'undefined' leak into stored or displayed text."""
    if v is None: return ""
    s = str(v).strip()
    return "" if s.lower() in _EMPTY_WORDS else s

class AIAnalysis(BaseModel):
    """What the model returns: phrases, not dates."""
    title: str
    summary: str
    intent: str = "general"
    status: str = "waiting_for_response"
    person_or_organization: str = ""
    pending_action: str = ""
    expected_response: str = ""
    their_commitment: str = ""
    follow_up_condition: str = ""
    follow_up_required: bool = True
    anchor_expression: Optional[str] = Field(None, description="When the communication event happened, e.g. 'last Monday'")
    response_window_expression: Optional[str] = Field(None, description="Promised response window, e.g. 'within 5 working days'")
    deadline_expression: Optional[str] = None
    follow_up_date_expression: Optional[str] = Field(None, description="ONLY an explicit date/time the user is told to follow up or check back, copied verbatim, e.g. 'October 15' or 'tomorrow'")
    priority: str = "medium"
    confidence: float = 0.5
    recommended_action: str = ""
    reasoning: str = ""

    @field_validator("title", "summary", "intent", "status", "person_or_organization", "pending_action", "expected_response",
                     "their_commitment", "follow_up_condition", "recommended_action", "reasoning", mode="before")
    @classmethod
    def _txt(cls, v): return clean_text(v)

    @field_validator("anchor_expression", "response_window_expression", "deadline_expression", "follow_up_date_expression", mode="before")
    @classmethod
    def _expr(cls, v): return clean_text(v) or None

    @field_validator("priority")
    @classmethod
    def _prio(cls, v):
        v = (v or "medium").lower()
        return v if v in ("low", "medium", "high", "urgent") else "medium"

    @field_validator("confidence")
    @classmethod
    def _conf(cls, v):
        return min(1.0, max(0.0, float(v)))

class ThreadMatchOut(BaseModel):
    followup_id: int
    title: str
    person_or_organization: str = ""
    status: str = "waiting"
    similarity: float
    transition: Literal["resolves", "updates", "related"] = "related"
    transition_reason: str = ""

class AnalysisResult(BaseModel):
    """Validated analysis with backend-computed dates, evidence phrases, ML routing, and RAG matches."""
    title: str; summary: str; intent: str; status: str
    person_or_organization: str; pending_action: str; expected_response: str
    their_commitment: str = ""; follow_up_condition: str = ""
    follow_up_required: bool
    deadline: Optional[date] = None
    follow_up_date: Optional[date] = None
    needs_date_confirmation: bool = False
    follow_up_source: Optional[Literal["explicit", "window"]] = None
    priority: Priority; confidence: float
    recommended_action: str; reasoning: str
    mode: Literal["ai", "demo"]
    anchor_expression: Optional[str] = None
    response_window_expression: Optional[str] = None
    deadline_expression: Optional[str] = None
    follow_up_date_expression: Optional[str] = None
    anchor_date: Optional[date] = None
    latency_ms: Optional[int] = None
    routing_path: Optional[str] = None
    calibrated_confidence: Optional[float] = None
    pii_redacted_count: int = 0
    prompt_injection_suspected: bool = False
    matched_threads: list[ThreadMatchOut] = Field(default_factory=list)

class AnalyzeIn(BaseModel):
    text: str = Field(min_length=1, max_length=8000)

class FollowUpIn(BaseModel):
    @field_validator("person_or_organization", "summary", "pending_action", "expected_response", "their_commitment",
                     "follow_up_condition", "recommended_action", mode="before")
    @classmethod
    def _txt(cls, v): return clean_text(v)

    title: str = Field(min_length=1, max_length=200)
    original_text: str = ""
    summary: str = ""
    intent: str = "general"
    status: str = "waiting"
    person_or_organization: str = ""
    pending_action: str = ""
    expected_response: str = ""
    their_commitment: str = ""
    follow_up_condition: str = ""
    deadline: Optional[date] = None
    follow_up_date: Optional[date] = None
    priority: Priority = "medium"
    confidence: float = 0.5
    recommended_action: str = ""
    reasoning: str = ""
    ai_generated_draft: str = ""
    analyzed_at: Optional[datetime] = None
    analysis_mode: Optional[Literal["ai", "demo"]] = None

class ActivityOut(BaseModel):
    model_config = {"from_attributes": True}
    id: int; kind: str; message: str; created_at: datetime

class FollowUpPatch(BaseModel):
    title: Optional[str] = None
    summary: Optional[str] = None
    person_or_organization: Optional[str] = None
    pending_action: Optional[str] = None
    expected_response: Optional[str] = None
    their_commitment: Optional[str] = None
    follow_up_condition: Optional[str] = None
    recommended_action: Optional[str] = None
    follow_up_date: Optional[date] = None
    priority: Optional[Priority] = None
    status: Optional[Literal["waiting", "scheduled", "snoozed", "cancelled"]] = None
    ai_generated_draft: Optional[str] = None

class DraftIn(BaseModel):
    tone: Tone = "professional"
    user_name: str = ""

class SnoozeIn(BaseModel):
    option: Optional[Literal["later_today", "tomorrow", "in_3_days", "next_week"]] = None
    custom_date: Optional[date] = None

class UndoIn(BaseModel):
    previous_follow_up_date: Optional[date] = None
    previous_status: Optional[str] = None

class FollowUpOut(BaseModel):
    model_config = {"from_attributes": True}
    id: int; title: str; original_text: str; summary: str; intent: str; status: str
    person_or_organization: str; pending_action: str; expected_response: str
    their_commitment: str = ""; follow_up_condition: str = ""
    deadline: Optional[date]; follow_up_date: Optional[date]; priority: str
    confidence: float; recommended_action: str; reasoning: str; ai_generated_draft: str
    previous_status: Optional[str]
    created_at: datetime; updated_at: datetime; completed_at: Optional[datetime]
    bucket: str = ""
    days_overdue: int = 0
