"""Reversible PII redaction and local re-hydration before external LLM API calls.

Masks email addresses, phone numbers (India +91 and international), government/tax IDs
(PAN, Aadhaar-like 12-digit numbers, SSN), bank/account numbers, and UPI IDs with
deterministic reversible tokens ([EMAIL_1], [PHONE_1], etc.) so raw PII never leaves
the server to third-party LLM providers.
"""
from dataclasses import dataclass, field
import re

_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("UPI", re.compile(r"\b[a-zA-Z0-9.\-_]{3,}@(?:okaxis|okhdfcbank|okicici|oksbi|ybl|ibl|axl|paytm|upi)\b", re.I)),
    ("PAN", re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("AADHAAR", re.compile(r"\b\d{4}\s\d{4}\s\d{4}\b")),
    ("PHONE", re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s.-]?)?(?:\d{5}[\s.-]?\d{5}|\(?\d{3,4}\)?[\s.-]?\d{3,4}[\s.-]?\d{4})(?!\d)")),
    ("ACCOUNT", re.compile(r"\b(?:acct|account|a/c|iban)[\s#:.-]*([A-Z0-9-]{6,22})\b", re.I)),
]


@dataclass
class RedactionResult:
    redacted_text: str
    mapping: dict[str, str] = field(default_factory=dict)
    counts_by_type: dict[str, int] = field(default_factory=dict)

    @property
    def total_redacted(self) -> int:
        return len(self.mapping)


def redact_pii(text: str) -> RedactionResult:
    """Replace detected PII spans with reversible placeholders."""
    if not text:
        return RedactionResult(redacted_text="")

    mapping: dict[str, str] = {}
    counts: dict[str, int] = {}
    reverse: dict[str, str] = {}
    out = text

    for label, pattern in _PATTERNS:
        def _sub(match: re.Match) -> str:
            val = match.group(0)
            # Avoid redacting ISO dates like 2026-10-15 or short numbers
            if label == "PHONE" and re.fullmatch(r"\d{4}-\d{2}-\d{2}", val.strip()):
                return val
            if val in reverse:
                return reverse[val]
            idx = counts.get(label, 0) + 1
            counts[label] = idx
            token = f"[{label}_{idx}]"
            mapping[token] = val
            reverse[val] = token
            return token

        out = pattern.sub(_sub, out)

    return RedactionResult(redacted_text=out, mapping=mapping, counts_by_type=counts)


def rehydrate_pii(text: str, mapping: dict[str, str]) -> str:
    """Restore reversible placeholders back to original values locally."""
    if not text or not mapping:
        return text
    out = text
    for token, original in mapping.items():
        out = out.replace(token, original)
    return out
