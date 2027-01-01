"""Thread-aware semantic retrieval (RAG) and state-transition / resolution detection.

Dual-backend embedding architecture:
  1. Neural backend (primary when GEMINI_API_KEY is configured): calls Google Gen AI SDK
     `embed_content` (`gemini-embedding-001` / `text-embedding-004`) to produce true dense
     semantic vectors capable of synonym matching (e.g., "joining letter" <-> "offer confirmation").
  2. Local fallback (offline / no API key / API error): deterministic 192-dim L2-normalized
     hashed word + bigram + char-3gram NumPy projection (<2ms CPU, zero extra RAM).

Stored embeddings include backend metadata (`{"backend": ..., "model": ..., "vec": [...]}`)
so mixed-dimension databases migrate seamlessly on read.
"""
from dataclasses import dataclass
import hashlib
import json
import logging
import re
import numpy as np
from .. import config

log = logging.getLogger("followup.rag")

LOCAL_EMBED_DIM = 192
_STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "you", "your", "have", "from",
    "will", "are", "was", "were", "been", "not", "but", "all", "can", "had",
    "her", "his", "our", "out", "about", "into", "just", "please", "thanks",
    "thank", "hello", "dear", "regards", "sincerely",
}

_RESOLVE_CUES = (
    "here is your", "here's your", "attached is", "confirmed", "confirmation",
    "calendar invite", "interview link", "meeting link", "zoom link", "meet link",
    "payment received", "refund processed", "invoice paid", "approved",
    "shortlisted", "offer letter", "joining letter", "welcome aboard", "resolved",
    "ticket closed", "certificate is ready", "ready for pickup", "completed your request",
    "happy to inform", "pleased to offer", "moved forward",
)

_REJECT_CUES = (
    "unfortunately", "not moving forward", "decided not to proceed",
    "position has been filled", "regret to inform", "cannot approve",
    "unable to offer", "not selected",
)

_UPDATE_CUES = (
    "reschedule", "pushed back", "delayed", "extended", "new deadline",
    "need a few more days", "update by", "revised date", "still reviewing",
    "checking in again", "following up again",
)


def _tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]{2,}", (text or "").lower())
    return [w for w in words if w not in _STOPWORDS]


def _hash_idx_sign(token: str, dim: int = LOCAL_EMBED_DIM) -> tuple[int, float]:
    h = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(h[:4], "little")
    sign = 1.0 if (h[4] & 1) else -1.0
    return val % dim, sign


def embed_text_local(text: str, dim: int = LOCAL_EMBED_DIM) -> list[float]:
    """Deterministic L2-normalized local vector using hashed word, bigram, and char-3gram projections."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = _tokenize(text)
    if not tokens:
        return vec.tolist()

    for tok in tokens:
        idx, sign = _hash_idx_sign(f"w:{tok}", dim)
        vec[idx] += sign * 1.0
        if len(tok) >= 4:
            padded = f"<{tok}>"
            for i in range(len(padded) - 2):
                cidx, csign = _hash_idx_sign(f"c:{padded[i:i+3]}", dim)
                vec[cidx] += csign * 0.35

    for a, b in zip(tokens, tokens[1:]):
        idx, sign = _hash_idx_sign(f"b:{a}_{b}", dim)
        vec[idx] += sign * 1.25

    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec /= norm
    return [round(float(x), 5) for x in vec]


def _embed_text_gemini(text: str) -> list[float] | None:
    """Call Gemini Embeddings API when GEMINI_API_KEY is configured and neural embeddings are enabled."""
    if not (config.USE_NEURAL_EMBEDDINGS and config.GEMINI_API_KEY and config.AI_PROVIDER != "demo"):
        return None
    if config.GEMINI_BASE_URL:
        # Local test doubles only mock generate_content, not embed_content
        return None
    try:
        from google import genai
        client = genai.Client(api_key=config.GEMINI_API_KEY)
        resp = client.models.embed_content(
            model=config.GEMINI_EMBED_MODEL,
            contents=(text or "")[:2000],
        )
        values = None
        if hasattr(resp, "embeddings") and resp.embeddings:
            values = resp.embeddings[0].values
        elif hasattr(resp, "embedding") and resp.embedding:
            values = resp.embedding.values
        if not values:
            return None
        arr = np.asarray(values, dtype=np.float32)
        norm = float(np.linalg.norm(arr))
        if norm > 1e-8:
            arr /= norm
        return [round(float(x), 5) for x in arr]
    except Exception as e:
        log.warning("Gemini embedding fallback to local vectorizer: %s", type(e).__name__)
        return None


def active_embedding_backend() -> str:
    if config.USE_NEURAL_EMBEDDINGS and config.GEMINI_API_KEY and config.AI_PROVIDER != "demo" and not config.GEMINI_BASE_URL:
        return f"gemini:{config.GEMINI_EMBED_MODEL}"
    return "local_hash_192d"


def embed_text_with_meta(text: str) -> tuple[list[float], str]:
    """Return (vector, backend_name), preferring Gemini neural embeddings with automatic local fallback."""
    neural = _embed_text_gemini(text)
    if neural is not None:
        return neural, f"gemini:{config.GEMINI_EMBED_MODEL}"
    return embed_text_local(text), "local_hash_192d"


def embed_text(text: str) -> list[float]:
    vec, _ = embed_text_with_meta(text)
    return vec


def serialize_embedding(vec: list[float], backend: str | None = None) -> str:
    payload = {"backend": backend or "local_hash_192d", "vec": vec}
    return json.dumps(payload, separators=(",", ":"))


def deserialize_embedding(raw: str | None) -> tuple[np.ndarray | None, str]:
    if not raw:
        return None, ""
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict) and "vec" in parsed:
            arr = np.asarray(parsed["vec"], dtype=np.float32)
            return (arr if arr.size > 0 else None), str(parsed.get("backend", "local_hash_192d"))
        if isinstance(parsed, list):
            arr = np.asarray(parsed, dtype=np.float32)
            return (arr if arr.size > 0 else None), "local_hash_192d"
    except Exception:
        pass
    return None, ""


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        return 0.0
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


@dataclass
class ThreadMatch:
    followup_id: int
    title: str
    person_or_organization: str
    status: str
    similarity: float
    transition: str  # "resolves" | "updates" | "related"
    transition_reason: str


def build_followup_document(title: str, org: str, summary: str, commitment: str, original_text: str) -> str:
    parts = [title or "", org or "", summary or "", commitment or "", (original_text or "")[:600]]
    return " ".join(p.strip() for p in parts if p and p.strip())


def detect_thread_transition(new_text: str, existing_commitment: str = "") -> tuple[str, str]:
    """Classify whether a new incoming message resolves, updates, or relates to an open thread."""
    t = (new_text or "").lower()
    for cue in _RESOLVE_CUES:
        if cue in t:
            return "resolves", f"Message contains resolution cue ('{cue}') that appears to fulfill the open commitment."
    for cue in _REJECT_CUES:
        if cue in t:
            return "resolves", f"Message indicates a final negative outcome ('{cue}'), closing the open thread."
    for cue in _UPDATE_CUES:
        if cue in t:
            return "updates", f"Message appears to update or reschedule the existing thread ('{cue}')."
    return "related", "Semantically similar to an existing open follow-up."


def retrieve_matching_threads(
    query_text: str,
    candidates: list[dict],
    top_k: int = 3,
    min_similarity: float = 0.28,
) -> list[ThreadMatch]:
    """Retrieve top-k semantically similar open follow-ups and classify thread state transitions."""
    if not query_text or not candidates:
        return []
    q_list, q_backend = embed_text_with_meta(query_text)
    q_vec = np.asarray(q_list, dtype=np.float32)
    q_local = np.asarray(embed_text_local(query_text), dtype=np.float32) if q_backend != "local_hash_192d" else q_vec
    q_tokens = set(_tokenize(query_text))
    scored: list[ThreadMatch] = []

    for c in candidates:
        c_vec, c_backend = deserialize_embedding(c.get("embedding_json"))
        doc = build_followup_document(
            c.get("title", ""),
            c.get("person_or_organization", ""),
            c.get("summary", ""),
            c.get("their_commitment", ""),
            c.get("original_text", ""),
        )
        if c_vec is None:
            c_vec = np.asarray(embed_text_local(doc), dtype=np.float32)
            c_backend = "local_hash_192d"

        if c_vec.shape == q_vec.shape:
            sim = cosine_similarity(q_vec, c_vec)
        else:
            # Seamless fallback when comparing neural query against legacy local-hash stored vectors
            c_local = np.asarray(embed_text_local(doc), dtype=np.float32)
            sim = cosine_similarity(q_local, c_local)

        org = (c.get("person_or_organization") or "").lower().strip()
        if org and len(org) >= 3 and org not in ("sender", "recruiter") and org in query_text.lower():
            sim = min(1.0, sim + 0.18)
        else:
            title_tokens = set(_tokenize(c.get("title", "")))
            if title_tokens and q_tokens:
                jaccard = len(title_tokens & q_tokens) / max(1, len(title_tokens | q_tokens))
                sim = min(1.0, sim + 0.15 * jaccard)

        if sim >= min_similarity:
            transition, reason = detect_thread_transition(query_text, c.get("their_commitment", ""))
            scored.append(
                ThreadMatch(
                    followup_id=int(c["id"]),
                    title=c.get("title", ""),
                    person_or_organization=c.get("person_or_organization", ""),
                    status=c.get("status", "waiting"),
                    similarity=round(sim, 3),
                    transition=transition,
                    transition_reason=reason,
                )
            )

    scored.sort(key=lambda m: m.similarity, reverse=True)
    return scored[:top_k]


def semantic_rank_followups(query: str, items: list[tuple[object, str | None]]) -> list[tuple[object, float]]:
    """Rank follow-up objects by hybrid cosine similarity (neural or local) + substring match."""
    q_list, q_backend = embed_text_with_meta(query)
    q_vec = np.asarray(q_list, dtype=np.float32)
    q_local = np.asarray(embed_text_local(query), dtype=np.float32) if q_backend != "local_hash_192d" else q_vec
    ql = query.lower().strip()
    results = []
    for obj, emb_json in items:
        c_vec, _ = deserialize_embedding(emb_json)
        doc = build_followup_document(
            getattr(obj, "title", ""),
            getattr(obj, "person_or_organization", ""),
            getattr(obj, "summary", ""),
            getattr(obj, "their_commitment", ""),
            getattr(obj, "original_text", ""),
        )
        if c_vec is None:
            c_vec = np.asarray(embed_text_local(doc), dtype=np.float32)
        if c_vec.shape == q_vec.shape:
            sim = cosine_similarity(q_vec, c_vec)
        else:
            sim = cosine_similarity(q_local, np.asarray(embed_text_local(doc), dtype=np.float32))
        hay = f"{getattr(obj, 'title', '')} {getattr(obj, 'person_or_organization', '')} {getattr(obj, 'summary', '')}".lower()
        if ql in hay:
            sim = min(1.0, sim + 0.35)
        results.append((obj, sim))
    results.sort(key=lambda x: x[1], reverse=True)
    return results
