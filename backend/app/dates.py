"""Deterministic date logic. The AI only extracts phrases; dates are computed here."""
import re
from datetime import date, timedelta
from zoneinfo import ZoneInfo
from datetime import datetime
from .config import TIMEZONE

MONTHS = {"january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6, "july": 7, "august": 8,
          "september": 9, "october": 10, "november": 11, "december": 12,
          "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8, "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12}
_MON = "|".join(sorted(MONTHS, key=len, reverse=True))
# "October 15", "Oct. 15th, 2026", "15 October", "15th of October". Not followed by a duration ("may 5 working days").
_NOT_DURATION = r"(?!\s*(?:working|business|days?|weeks?|hours?)\b)"
_MONTH_DAY = re.compile(rf"\b(?:({_MON})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?{_NOT_DURATION}|(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_MON})\b)(?:,?\s*(20\d\d))?")
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
NUMS = {"a": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "ten": 10}

def today_local() -> date:
    return datetime.now(ZoneInfo(TIMEZONE)).date()

def _n(tok: str) -> int:
    return int(tok) if tok.isdigit() else NUMS.get(tok, 0)

def add_working_days(start: date, n: int) -> date:
    d = start
    while n > 0:
        d += timedelta(days=1)
        if d.weekday() < 5:
            n -= 1
    return d

def resolve_date(expr: str | None, today: date, base: date | None = None) -> date | None:
    """Return a concrete date for a phrase, or None when unclear (never guess)."""
    if not expr:
        return None
    s, base = expr.lower().strip(), base or today
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        try: return date.fromisoformat(s)
        except ValueError: return None
    if m := _MONTH_DAY.search(s):
        mon, day = MONTHS[m[1] or m[4]], int(m[2] or m[3])
        year = int(m[5]) if m[5] else today.year
        try: return date(year, mon, day)
        except ValueError: return None
    w = r"(\d+|a|one|two|three|four|five|six|seven|ten)"
    if m := re.search(rf"(?:within|in)\s+{w}\s+(?:working|business)\s+days?", s):
        return add_working_days(base, _n(m[1]))
    if m := re.search(rf"{w}\s+(?:working|business)\s+days?", s):
        return add_working_days(base, _n(m[1]))
    if m := re.search(rf"{w}\s+(day|week)s?\s+ago", s):
        return today - timedelta(days=_n(m[1]) * (7 if m[2] == "week" else 1))
    if m := re.search(rf"(?:within|in)\s+{w}\s+(day|week)s?", s):
        return base + timedelta(days=_n(m[1]) * (7 if m[2] == "week" else 1))
    if "next week" in s:
        return today + timedelta(days=7 - today.weekday())
    if "yesterday" in s: return today - timedelta(days=1)
    if "tomorrow" in s: return today + timedelta(days=1)
    if "today" in s or "tonight" in s: return today
    for i, name in enumerate(WEEKDAYS):
        if name in s:
            diff = (i - today.weekday()) % 7
            if "last" in s or "past" in s:
                return today - timedelta(days=(today.weekday() - i) % 7 or 7)
            if "next" in s:
                return today + timedelta(days=diff or 7)
            return today + timedelta(days=diff)
    return None


# ---- follow-up date selection -------------------------------------------------------------------------------
# Three different things the text can say, kept apart on purpose:
#   * explicit follow-up date  ("follow up on October 15", "check back tomorrow")  -> wins when present
#   * expected response window ("you should hear back within 5 working days")      -> fallback
#   * follow-up condition      ("if you don't hear back")                         -> prose only, never a date
_FU_VERB = r"(?:follow(?:ing)?[ -]?up|check(?:ing)? back|get back to me|reach out|circle back|ping me|contact me|remind me)"
_WD = "monday|tuesday|wednesday|thursday|friday|saturday|sunday"
_EXPLICIT_WHEN = (rf"(?:(?:next\s+)?(?:{_WD})(?:,?\s*(?:{_MON})\.?\s+\d{{1,2}}(?:st|nd|rd|th)?)?"
                  rf"|(?:{_MON})\.?\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s*20\d\d)?"
                  rf"|\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:{_MON})(?:,?\s*20\d\d)?"
                  rf"|\d{{4}}-\d{{2}}-\d{{2}}|tomorrow|today|next week"
                  rf"|in\s+(?:\d+|a|one|two|three|four|five|six|seven|ten)\s+(?:days?|weeks?)(?!\s*\w*\s*(?:working|business)))")
_EXPLICIT_RE = re.compile(rf"{_FU_VERB}\b[^.!?\n]{{0,40}}?\b(?:on|by|until|at|for|this|in)?\s*({_EXPLICIT_WHEN})\b", re.I)

def find_explicit_followup_phrase(text: str) -> str | None:
    """Rule-based extraction (Demo Mode): the date phrase right after a 'follow up / check back' request."""
    m = _EXPLICIT_RE.search(text or "")
    return m[1].strip() if m else None

def pick_follow_up_date(explicit_expr, window_expr, today: date, anchor: date | None = None):
    """Return (date | None, source). An explicit follow-up date always beats the response window.
    source is 'explicit', 'window' or None. A past explicit date is never silently moved: it returns (None, None)."""
    if explicit_expr:
        d = resolve_date(explicit_expr, today)
        if d is not None:
            return (d, "explicit") if d >= today else (None, None)
    if window_expr:
        d = resolve_date(window_expr, today, base=anchor or today)
        if d is not None:
            return d, "window"
    return None, None
