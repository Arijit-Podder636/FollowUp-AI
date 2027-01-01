"""Human-in-the-loop feedback learning: captures structured edit diffs, retrieves
personalized few-shot style examples, and exports DPO / QLoRA preference JSONL."""
from difflib import SequenceMatcher
import json
import numpy as np
from .rag import cosine_similarity, embed_text


def compute_edit_distance_ratio(ai_text: str, user_text: str) -> float:
    """Return normalized edit distance in [0, 1] where 0 = identical, 1 = completely rewritten."""
    a = (ai_text or "").strip()
    b = (user_text or "").strip()
    if not a and not b:
        return 0.0
    sim = SequenceMatcher(None, a, b).ratio()
    return round(1.0 - sim, 4)


def retrieve_style_examples(
    query_text: str,
    tone: str,
    feedback_rows: list[dict],
    top_k: int = 2,
) -> list[dict]:
    """Retrieve the user's top-k most relevant past edited drafts as dynamic few-shot examples."""
    if not feedback_rows:
        return []
    q_vec = np.asarray(embed_text(query_text or ""), dtype=np.float32)
    scored = []
    for row in feedback_rows:
        if row.get("kind") != "draft_edit":
            continue
        user_out = (row.get("user_output") or "").strip()
        if len(user_out) < 15:
            continue
        r_vec = np.asarray(embed_text(row.get("original_text") or user_out), dtype=np.float32)
        sim = cosine_similarity(q_vec, r_vec)
        if row.get("tone") == tone:
            sim += 0.25
        scored.append((sim, row))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [r for _, r in scored[:top_k]]


def format_few_shot_block(examples: list[dict]) -> str:
    if not examples:
        return ""
    lines = ["\nMatch the user's preferred writing style shown in these past accepted follow-ups:"]
    for idx, ex in enumerate(examples, 1):
        lines.append(f"Example {idx} ({ex.get('tone', 'professional')} tone):\n{ex['user_output'].strip()}\n")
    return "\n".join(lines)


def build_dpo_jsonl(feedback_rows: list[dict]) -> str:
    """Export captured user edits as HuggingFace TRL / DPO preference pairs (prompt, chosen, rejected)."""
    lines = []
    for row in feedback_rows:
        ai_out = (row.get("ai_output") or "").strip()
        user_out = (row.get("user_output") or "").strip()
        if not ai_out or not user_out or ai_out == user_out:
            continue
        record = {
            "prompt": f"Draft a {row.get('tone', 'professional')} follow-up message for this communication:\n{(row.get('original_text') or '').strip()}",
            "chosen": user_out,
            "rejected": ai_out,
            "metadata": {
                "kind": row.get("kind", "draft_edit"),
                "tone": row.get("tone", ""),
                "intent": row.get("intent", ""),
                "edit_distance_ratio": row.get("edit_distance_ratio", 0.0),
            },
        }
        lines.append(json.dumps(record, ensure_ascii=False))
    return "\n".join(lines) + ("\n" if lines else "")
