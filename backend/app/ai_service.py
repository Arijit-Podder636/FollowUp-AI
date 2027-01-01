"""Provider-independent AI facade with Stage-1 Local ML triage, confidence-based routing,
reversible PII redaction, and deterministic date computation."""
import time
from datetime import date
from typing import Literal
from .ai_providers import AIUnavailable, get_provider, Provider  # noqa: F401
from .dates import resolve_date, pick_follow_up_date, find_explicit_followup_phrase
from .schemas import AIAnalysis, AnalysisResult
from .ml.pii import redact_pii, rehydrate_pii
from .ml.rag import active_embedding_backend
from .ml.triage import load_triage_model

FAST_PATH_NO_FOLLOWUP_THRESHOLD = 0.85
RoutingMode = Literal["hybrid", "rules_only", "llm_only"]


def ai_enabled() -> bool:
    return get_provider().mode == "ai"


def status() -> dict:
    p = get_provider()
    triage = load_triage_model()
    return {
        "ai_mode": p.mode,
        "ai_provider": p.name,
        "ai_model": p.model,
        "ai_label": p.label,
        "triage_model": triage.version if triage else None,
        "embedding_backend": active_embedding_backend(),
    }


def _rehydrate_analysis(a: AIAnalysis, mapping: dict[str, str]) -> AIAnalysis:
    if not mapping:
        return a
    for field in (
        "title", "summary", "person_or_organization", "pending_action",
        "expected_response", "their_commitment", "follow_up_condition",
        "recommended_action", "reasoning",
    ):
        val = getattr(a, field, "")
        if val:
            setattr(a, field, rehydrate_pii(val, mapping))
    return a


def _finalize(
    a: AIAnalysis,
    today: date,
    mode: str,
    latency_ms: int | None = None,
    routing_path: str | None = None,
    calibrated_confidence: float | None = None,
    pii_redacted_count: int = 0,
    prompt_injection_suspected: bool = False,
) -> AnalysisResult:
    anchor = resolve_date(a.anchor_expression, today)
    follow, source = pick_follow_up_date(a.follow_up_date_expression, a.response_window_expression, today, anchor)
    deadline = resolve_date(a.deadline_expression, today)
    needs_confirm = False
    if a.follow_up_required:
        if follow is None:
            needs_confirm = True
        elif source == "explicit":
            if mode == "demo":
                a.reasoning = "The message names the date to follow up; that date is used instead of the response window."
        elif follow < today:
            follow = today  # window passed: follow up today
            a.reasoning = "The promised response window has passed without an update."
        elif mode == "demo":
            a.reasoning = f"The promised response window ends on {follow.isoformat()}; follow up then if nothing arrives."
    return AnalysisResult(
        **a.model_dump(),
        deadline=deadline,
        follow_up_date=follow,
        follow_up_source=source if follow else None,
        needs_date_confirmation=needs_confirm,
        mode=mode,
        anchor_date=anchor,
        latency_ms=latency_ms,
        routing_path=routing_path,
        calibrated_confidence=calibrated_confidence,
        pii_redacted_count=pii_redacted_count,
        prompt_injection_suspected=prompt_injection_suspected,
    )


def analyze(text: str, today: date, routing_mode: RoutingMode = "hybrid") -> AnalysisResult:
    p = get_provider()
    t0 = time.perf_counter()

    # 1. Privacy guardrail: scrub PII before external LLM calls
    redaction = redact_pii(text)
    pii_count = redaction.total_redacted
    input_for_provider = redaction.redacted_text if p.mode == "ai" else text

    # Baseline 1: Rules-Only mode (bypasses Stage-1 ML triage completely for ablation comparison)
    if routing_mode == "rules_only":
        res = p.analyze(text, today)
        latency_ms = int((time.perf_counter() - t0) * 1000)
        return _finalize(
            res, today, p.mode, latency_ms=latency_ms,
            routing_path="rules_only_baseline", calibrated_confidence=res.confidence,
            pii_redacted_count=pii_count, prompt_injection_suspected=False,
        )

    # 2. Stage-1 Local ML Triage (calibrated follow_up_required + priority)
    triage_model = load_triage_model()
    triage = triage_model.predict(text) if triage_model else None
    cal_conf = triage.calibrated_confidence if triage else None
    injection_flag = triage.prompt_injection_suspected if triage else False

    # 3. Confidence-based routing (skipped in `llm_only` ablation mode)
    explicit_phrase = find_explicit_followup_phrase(text)
    if (
        routing_mode == "hybrid"
        and triage is not None
        and not triage.follow_up_required
        and triage.calibrated_confidence >= FAST_PATH_NO_FOLLOWUP_THRESHOLD
        and not explicit_phrase
    ):
        fast = AIAnalysis(
            title="Informational Update",
            summary="No follow-up action is required based on Stage-1 local ML triage.",
            intent="informational",
            status="no_action_needed",
            person_or_organization="Sender",
            pending_action="",
            expected_response="",
            their_commitment="",
            follow_up_condition="",
            follow_up_required=False,
            priority="low",
            confidence=triage.calibrated_confidence,
            recommended_action="No follow-up needed.",
            reasoning="Classified locally as informational/closed with high calibrated confidence (0 LLM tokens used).",
        )
        latency_ms = int((time.perf_counter() - t0) * 1000)
        return _finalize(
            fast,
            today,
            p.mode,
            latency_ms=latency_ms,
            routing_path="local_ml_fast_path",
            calibrated_confidence=cal_conf,
            pii_redacted_count=pii_count,
            prompt_injection_suspected=injection_flag,
        )

    # 4. Stage-2 Provider execution (LLM escalated or Demo+ML hybrid)
    res = p.analyze(input_for_provider, today)
    if p.mode == "ai" and redaction.mapping:
        res = _rehydrate_analysis(res, redaction.mapping)

    if p.mode == "demo" and triage is not None:
        if res.priority == "medium" and triage.priority in ("urgent", "high", "low") and triage.calibrated_confidence >= 0.72:
            res.priority = triage.priority
        if not triage.follow_up_required and triage.calibrated_confidence >= 0.75 and not explicit_phrase:
            res.follow_up_required = False
            res.recommended_action = "No follow-up needed."
            res.reasoning = "Classified as informational/closed; no follow-up required."
        res.confidence = round(0.5 * res.confidence + 0.5 * triage.calibrated_confidence, 3)

    routing_path = "llm_only" if routing_mode == "llm_only" else ("llm_escalated" if p.mode == "ai" else "local_ml_hybrid")
    latency_ms = int((time.perf_counter() - t0) * 1000)
    return _finalize(
        res,
        today,
        p.mode,
        latency_ms=latency_ms,
        routing_path=routing_path,
        calibrated_confidence=cal_conf,
        pii_redacted_count=pii_count,
        prompt_injection_suspected=injection_flag,
    )


def draft(
    f: dict,
    tone: str,
    user_name: str,
    few_shot_block: str = "",
    thread_context: str = "",
) -> tuple[str, str, int]:
    """Generate a follow-up draft with PII redaction, optional few-shot personalization, and thread context."""
    p = get_provider()
    payload = dict(f)
    redaction_map: dict[str, str] = {}
    pii_count = 0

    if p.mode == "ai":
        red = redact_pii(payload.get("original_text", ""))
        payload["original_text"] = red.redacted_text
        redaction_map = red.mapping
        pii_count = red.total_redacted

    extra = ""
    if thread_context:
        extra += f"\n\nPrior thread context:\n{thread_context}"
    if few_shot_block:
        extra += f"\n{few_shot_block}"
    if extra and p.mode == "ai":
        payload["original_text"] = (payload.get("original_text") or "") + extra

    text = p.draft(payload, tone, user_name)
    if p.mode == "ai" and redaction_map:
        text = rehydrate_pii(text, redaction_map)
    return text, p.mode, pii_count
