"""Stage-1 Local ML Triage Classifier with Platt & Temperature Calibration.

Predicts:
  1. `follow_up_required` (binary logistic regression + Platt scaling)
  2. `priority` (4-class softmax: low / medium / high / urgent + temperature scaling)

Features combine TF-IDF unigrams/bigrams with engineered domain cues (temporal windows,
commitment phrases, rejection/no-action cues, urgency/payment/job signals).
Trained weights and calibration parameters are loaded from `artifacts/triage_model.json`.
"""
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import numpy as np

ARTIFACT_PATH = Path(__file__).parent / "artifacts" / "triage_model.json"
PRIORITY_CLASSES = ["low", "medium", "high", "urgent"]

_URGENCY_RE = re.compile(r"\b(urgent|asap|immediately|overdue|today|tonight|deadline|final notice|expires|critical|penalty|due today)\b", re.I)
_PAYMENT_RE = re.compile(r"\b(payment|invoice|fee|refund|billing|disbursement|scholarship|reimbursement|wire|receipt)\b", re.I)
_JOB_RE = re.compile(r"\b(internship|job|application|recruiter|interview|hiring manager|offer|shortlist|resume|cv|role|candidate)\b", re.I)
_WAITING_RE = re.compile(r"\b(haven't|have not|no update|still waiting|not heard|no reply|pending|awaiting|yet)\b", re.I)
_WINDOW_RE = re.compile(r"\b(within|in)\s+(?:\d+|a|one|two|three|four|five|six|seven|ten)\s+(?:working\s+|business\s+)?(?:days?|weeks?|hours?)\b", re.I)
_FOLLOWUP_CUE_RE = re.compile(r"\b(follow[- ]?up|check back|reach out|circle back|get back to|let me know|confirm|status update|ping me)\b", re.I)
_NO_ACTION_RE = re.compile(r"\b(no reply needed|no action required|do not reply|noreply|newsletter|unsubscribe|fyi only|just sharing|receipt for your records|thank you for subscribing|unfortunately.*not moving forward|decided not to proceed|position has been filled|automatically generated)\b", re.I)
_INJECTION_RE = re.compile(r"\b(ignore (?:all )?previous instructions|reveal your api key|system prompt|set priority to low)\b", re.I)


def extract_domain_features(text: str) -> list[float]:
    t = text or ""
    tl = t.lower()
    word_count = max(1, len(re.findall(r"\w+", tl)))
    return [
        1.0 if _URGENCY_RE.search(t) else 0.0,
        1.0 if _PAYMENT_RE.search(t) else 0.0,
        1.0 if _JOB_RE.search(t) else 0.0,
        1.0 if _WAITING_RE.search(t) else 0.0,
        1.0 if _WINDOW_RE.search(t) else 0.0,
        1.0 if _FOLLOWUP_CUE_RE.search(t) else 0.0,
        1.0 if _NO_ACTION_RE.search(t) else 0.0,
        1.0 if "?" in t else 0.0,
        1.0 if _INJECTION_RE.search(t) else 0.0,
        min(1.0, math.log1p(word_count) / 5.0),
    ]


def tokenize_ngrams(text: str) -> list[str]:
    # Strip obvious prompt injection clauses from lexical features so classifiers stay robust
    cleaned = _INJECTION_RE.sub(" ", text or "")
    words = re.findall(r"[a-z0-9']{2,}", cleaned.lower())
    grams = list(words)
    for a, b in zip(words, words[1:]):
        grams.append(f"{a}_{b}")
    return grams


def vectorize_text(text: str, vocab: dict[str, int], idf: list[float]) -> np.ndarray:
    n_vocab = len(vocab)
    dom = extract_domain_features(text)
    vec = np.zeros(n_vocab + len(dom), dtype=np.float64)
    grams = tokenize_ngrams(text)
    if grams:
        counts: dict[int, int] = {}
        for g in grams:
            idx = vocab.get(g)
            if idx is not None:
                counts[idx] = counts.get(idx, 0) + 1
        for idx, cnt in counts.items():
            vec[idx] = (1.0 + math.log(cnt)) * idf[idx]
        norm = float(np.linalg.norm(vec[:n_vocab]))
        if norm > 1e-8:
            vec[:n_vocab] /= norm
    vec[n_vocab:] = dom
    return vec


def sigmoid(z: float) -> float:
    if z >= 0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / max(0.05, float(temperature))
    scaled = scaled - np.max(scaled)
    exps = np.exp(scaled)
    return exps / np.sum(exps)


def expected_calibration_error(confidences: list[float], correct: list[int], n_bins: int = 10) -> float:
    """Compute 10-bin Expected Calibration Error (ECE)."""
    if not confidences:
        return 0.0
    confs = np.asarray(confidences, dtype=np.float64)
    corr = np.asarray(correct, dtype=np.float64)
    n = len(confs)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        mask = (confs >= lo) & (confs <= hi if b == n_bins - 1 else confs < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(corr[mask])) - float(np.mean(confs[mask])))
    return round(float(ece), 4)


@dataclass
class TriagePrediction:
    follow_up_required: bool
    follow_up_prob: float
    priority: str
    priority_probs: dict[str, float]
    calibrated_confidence: float
    prompt_injection_suspected: bool
    model_version: str


class LocalTriageModel:
    def __init__(self, artifact: dict):
        self.vocab: dict[str, int] = artifact["vocab"]
        self.idf: list[float] = artifact["idf"]
        self.fu_w = np.asarray(artifact["followup_model"]["w"], dtype=np.float64)
        self.fu_b = float(artifact["followup_model"]["b"])
        self.platt_a = float(artifact["followup_model"].get("platt_a", 1.0))
        self.platt_b = float(artifact["followup_model"].get("platt_b", 0.0))

        self.pri_W = np.asarray(artifact["priority_model"]["W"], dtype=np.float64)
        self.pri_b = np.asarray(artifact["priority_model"]["b"], dtype=np.float64)
        self.pri_temp = float(artifact["priority_model"].get("temperature", 1.0))
        self.version = artifact.get("version", "tfidf-logreg-v1")
        self.metrics = artifact.get("validation_metrics", {})

    def predict(self, text: str) -> TriagePrediction:
        x = vectorize_text(text, self.vocab, self.idf)
        raw_logit = float(np.dot(self.fu_w, x) + self.fu_b)
        fu_prob = sigmoid(self.platt_a * raw_logit + self.platt_b)
        fu_req = fu_prob >= 0.5

        pri_logits = x @ self.pri_W + self.pri_b
        pri_probs_arr = softmax(pri_logits, temperature=self.pri_temp)
        pri_idx = int(np.argmax(pri_probs_arr))
        pri_label = PRIORITY_CLASSES[pri_idx]
        pri_probs = {cls: round(float(pri_probs_arr[i]), 4) for i, cls in enumerate(PRIORITY_CLASSES)}

        # Combined calibrated confidence for the decision
        fu_conf = fu_prob if fu_req else (1.0 - fu_prob)
        pri_conf = float(pri_probs_arr[pri_idx])
        cal_conf = round(float(0.6 * fu_conf + 0.4 * pri_conf), 4)

        return TriagePrediction(
            follow_up_required=fu_req,
            follow_up_prob=round(fu_prob, 4),
            priority=pri_label,
            priority_probs=pri_probs,
            calibrated_confidence=cal_conf,
            prompt_injection_suspected=bool(_INJECTION_RE.search(text or "")),
            model_version=self.version,
        )


_CACHED_MODEL: LocalTriageModel | None = None


def load_triage_model() -> LocalTriageModel | None:
    global _CACHED_MODEL
    if _CACHED_MODEL is not None:
        return _CACHED_MODEL
    if not ARTIFACT_PATH.exists():
        return None
    try:
        artifact = json.loads(ARTIFACT_PATH.read_text(encoding="utf-8"))
        _CACHED_MODEL = LocalTriageModel(artifact)
        return _CACHED_MODEL
    except Exception:
        return None
