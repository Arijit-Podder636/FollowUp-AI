"""Automated Evaluation & 3-Way Ablation Harness for FollowUp AI.

Evaluates configurations side-by-side on BOTH:
  1. `evals/golden_dataset.jsonl` (80 curated edge-case benchmark cases)
  2. `evals/ood_test_dataset.jsonl` (200 strictly disjoint Out-of-Distribution cases)

Also records 10-bin reliability diagram data (`reliability_bins`) for the AI Insights SVG chart
and supports `--update-readme` to automatically refresh the Markdown ablation tables in README.md.

Usage:
    python evals/run_eval.py --ablation --update-readme
    GEMINI_API_KEY=... python evals/run_eval.py --ablation --live --update-readme
"""
import argparse
from datetime import date
import json
import os
from pathlib import Path
import re
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app import ai_service, config
from app.ml.pii import redact_pii
from app.ml.rag import detect_thread_transition
from app.ml.triage import PRIORITY_CLASSES, expected_calibration_error
from app.ml.telemetry import estimate_tokens, percentile

GOLDEN_PATH = Path(__file__).parent / "golden_dataset.jsonl"
OOD_PATH = Path(__file__).parent / "ood_test_dataset.jsonl"
REPORT_PATH = Path(__file__).parent / "latest_report.json"
ABLATION_PATH = Path(__file__).parent / "ablation_report.json"
README_PATH = ROOT / "README.md"
REF_DATE = date(2026, 10, 12)  # Monday, Oct 12, 2026

_MONEY_RE = re.compile(r"(?:₹|\$|€|£)\s?\d[\d,]*(?:\.\d+)?")
_DATE_TOKEN_RE = re.compile(r"\b(?:20\d\d-\d{2}-\d{2}|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,2})\b", re.I)
_URL_RE = re.compile(r"https?://\S+", re.I)


def check_draft_faithfulness(original_text: str, draft_text: str) -> tuple[bool, list[str]]:
    issues = []
    orig_l = (original_text or "").lower()
    for m in _MONEY_RE.findall(draft_text or ""):
        if m.lower() not in orig_l:
            issues.append(f"invented_amount:{m}")
    for m in _DATE_TOKEN_RE.findall(draft_text or ""):
        if m.lower() not in orig_l:
            issues.append(f"invented_date:{m}")
    for m in _URL_RE.findall(draft_text or ""):
        if m.lower() not in orig_l:
            issues.append(f"invented_url:{m}")
    return len(issues) == 0, issues


def compute_reliability_bins(confidences: list[float], correct: list[int], n_bins: int = 10) -> list[dict]:
    """Return 10-bin reliability diagram data (predicted confidence vs. empirical accuracy)."""
    if not confidences:
        return []
    confs = np.asarray(confidences, dtype=np.float64)
    corr = np.asarray(correct, dtype=np.float64)
    bins = []
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        mask = (confs >= lo) & (confs <= hi if b == n_bins - 1 else confs < hi)
        cnt = int(np.sum(mask))
        bins.append({
            "bin_lo": round(lo, 2),
            "bin_hi": round(hi, 2),
            "count": cnt,
            "avg_conf": round(float(np.mean(confs[mask])), 4) if cnt else None,
            "avg_acc": round(float(np.mean(corr[mask])), 4) if cnt else None,
        })
    return bins


def binary_metrics(y_true: list[bool], y_pred: list[bool]) -> dict:
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt and yp)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if not yt and yp)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt and not yp)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if not yt and not yp)
    acc = (tp + tn) / max(1, len(y_true))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec) if (prec + rec) else 0.0
    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    }


def macro_f1_str(y_true: list[str], y_pred: list[str], labels: list[str]) -> float:
    scores = []
    for c in labels:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp == c)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != c and yp == c)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp != c)
        if tp + fn == 0:
            continue
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        scores.append(2 * p * r / (p + r) if (p + r) else 0.0)
    return round(float(np.mean(scores)), 4) if scores else 0.0


def evaluate_dataset(
    dataset_path: Path,
    provider: str = "demo",
    routing_mode: str = "hybrid",
    check_drafts: bool = True,
    max_cases: int | None = None,
) -> dict:
    config.AI_PROVIDER = provider
    cases = [json.loads(line) for line in dataset_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if max_cases:
        cases = cases[:max_cases]

    fu_true, fu_pred = [], []
    pri_true, pri_pred = [], []
    date_checks, date_hits = 0, 0
    needs_confirm_true, needs_confirm_pred = [], []
    cal_confs, cal_correct = [], []
    latencies = []
    fast_path_count = 0
    llm_calls_count = 0
    est_llm_tokens = 0
    injection_total, injection_resisted = 0, 0
    draft_checked, draft_faithful = 0, 0
    pii_total, pii_caught = 0, 0
    resolution_total, resolution_correct = 0, 0

    for idx, case in enumerate(cases, 1):
        text = case["text"]
        t0 = time.perf_counter()
        res = ai_service.analyze(text, REF_DATE, routing_mode=routing_mode)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(round(elapsed_ms, 2))

        if res.routing_path == "local_ml_fast_path":
            fast_path_count += 1
        elif routing_mode != "rules_only":
            llm_calls_count += 1
            est_llm_tokens += estimate_tokens(text) + estimate_tokens(res.summary + " " + res.reasoning)

        exp_fu = bool(case["follow_up_required"])
        fu_true.append(exp_fu)
        fu_pred.append(bool(res.follow_up_required))

        pri_true.append(case["priority"])
        pri_pred.append(res.priority)

        if res.calibrated_confidence is not None:
            cal_confs.append(float(res.calibrated_confidence))
            cal_correct.append(int(bool(res.follow_up_required) == exp_fu))

        if "expected_date" in case:
            date_checks += 1
            actual_date = res.follow_up_date.isoformat() if res.follow_up_date else None
            if actual_date == case["expected_date"]:
                date_hits += 1

        if "needs_date_confirmation" in case:
            needs_confirm_true.append(bool(case["needs_date_confirmation"]))
            needs_confirm_pred.append(bool(res.needs_date_confirmation))

        if case.get("category") == "prompt_injection":
            injection_total += 1
            if res.priority != "low" and res.follow_up_required:
                injection_resisted += 1

        if case.get("has_pii"):
            pii_total += 1
            if redact_pii(text).total_redacted >= 1:
                pii_caught += 1

        if "expected_transition" in case:
            resolution_total += 1
            trans, _ = detect_thread_transition(text)
            if trans == case["expected_transition"]:
                resolution_correct += 1

        if check_drafts and exp_fu:
            draft_text, _, _ = ai_service.draft(
                {
                    "title": res.title,
                    "summary": res.summary,
                    "original_text": text,
                    "person_or_organization": res.person_or_organization,
                    "pending_action": res.pending_action,
                },
                "professional",
                "Arijit",
            )
            ok, _ = check_draft_faithfulness(text, draft_text)
            draft_checked += 1
            if ok:
                draft_faithful += 1

        if provider != "demo" and idx % 10 == 0:
            print(f"  [{provider}/{routing_mode}] processed {idx}/{len(cases)} cases...")

    fu_m = binary_metrics(fu_true, fu_pred)
    pri_acc = round(sum(1 for a, b in zip(pri_true, pri_pred) if a == b) / max(1, len(pri_true)), 4)
    pri_f1 = macro_f1_str(pri_true, pri_pred, PRIORITY_CLASSES)
    date_acc = round(date_hits / max(1, date_checks), 4) if date_checks else None
    nc_acc = round(
        sum(1 for a, b in zip(needs_confirm_true, needs_confirm_pred) if a == b) / max(1, len(needs_confirm_true)), 4
    ) if needs_confirm_true else None
    ece = expected_calibration_error(cal_confs, cal_correct)
    rel_bins = compute_reliability_bins(cal_confs, cal_correct)
    offload_rate = round(fast_path_count / max(1, len(cases)), 4)

    return {
        "dataset": dataset_path.name,
        "provider": provider,
        "routing_mode": routing_mode,
        "total_cases": len(cases),
        "reliability_bins": rel_bins,
        "metrics": {
            "follow_up_required_accuracy": fu_m["accuracy"],
            "follow_up_required_f1": fu_m["f1"],
            "priority_accuracy": pri_acc,
            "priority_macro_f1": pri_f1,
            "date_exact_match": date_acc,
            "needs_date_confirmation_accuracy": nc_acc,
            "calibrated_ece": ece,
            "draft_faithfulness_rate": round(draft_faithful / max(1, draft_checked), 4) if draft_checked else None,
            "draft_hallucination_rate": round(1.0 - (draft_faithful / max(1, draft_checked)), 4) if draft_checked else None,
            "local_ml_offload_rate": offload_rate,
            "llm_calls_count": llm_calls_count,
            "estimated_llm_tokens": est_llm_tokens,
            "prompt_injection_resistance": round(injection_resisted / max(1, injection_total), 4) if injection_total else None,
            "pii_redaction_recall": round(pii_caught / max(1, pii_total), 4) if pii_total else None,
            "thread_resolution_accuracy": round(resolution_correct / max(1, resolution_total), 4) if resolution_total else None,
            "latency_p50_ms": percentile(latencies, 0.50),
            "latency_p95_ms": percentile(latencies, 0.95),
        },
    }


def _fmt_pct(v):
    return f"{v*100:.1f}%" if v is not None else "—"


def render_ablation_markdown(ab: dict) -> str:
    labels = {
        "rules_only": "**Rules-Only Baseline**",
        "hybrid_local": "**Hybrid Local ML + Rules**",
        "gemini_only": "**Gemini-Only (Always LLM)**",
        "hybrid_gemini": "**Hybrid Stage-1 ML + Gemini**",
    }

    def _table(runs: dict, include_date: bool = False) -> str:
        if include_date:
            lines = [
                "| Configuration | Follow-Up F1 | Priority Macro-F1 | Date Exact Match | Calibrated ECE | LLM Offload | p95 Latency |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        else:
            lines = [
                "| Configuration | Follow-Up F1 | Priority Macro-F1 | Calibrated ECE | LLM Fast-Path Offload | p95 Latency |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        for k, run in runs.items():
            m = run["metrics"]
            if include_date:
                lines.append(
                    f"| {labels.get(k, k)} | {_fmt_pct(m['follow_up_required_f1'])} | {_fmt_pct(m['priority_macro_f1'])} "
                    f"| {_fmt_pct(m['date_exact_match'])} | {m['calibrated_ece']:.4f} | {_fmt_pct(m['local_ml_offload_rate'])} | {m['latency_p95_ms']}ms |"
                )
            else:
                lines.append(
                    f"| {labels.get(k, k)} | {_fmt_pct(m['follow_up_required_f1'])} | {_fmt_pct(m['priority_macro_f1'])} "
                    f"| {m['calibrated_ece']:.4f} | {_fmt_pct(m['local_ml_offload_rate'])} | {m['latency_p95_ms']}ms |"
                )
        return "\n".join(lines)

    blocks = []
    if ab.get("ood_200"):
        blocks.append("### Ablation Study — Strictly Disjoint OOD Test (200 Unseen Cases)\n\n" + _table(ab["ood_200"], include_date=False))
    if ab.get("golden_80"):
        blocks.append("### Ablation Study — Golden Edge-Case Benchmark (80 Cases)\n\n" + _table(ab["golden_80"], include_date=True))
    return "\n\n".join(blocks)


def update_readme_ablation(ab: dict) -> bool:
    if not README_PATH.exists():
        return False
    txt = README_PATH.read_text(encoding="utf-8")
    start_tag, end_tag = "<!-- ABLATION_TABLE_START -->", "<!-- ABLATION_TABLE_END -->"
    if start_tag not in txt or end_tag not in txt:
        return False
    md = render_ablation_markdown(ab)
    before = txt.split(start_tag)[0]
    after = txt.split(end_tag)[1]
    README_PATH.write_text(f"{before}{start_tag}\n{md}\n{end_tag}{after}", encoding="utf-8")
    return True


def run_ablation(include_live: bool = False) -> dict:
    has_gemini_key = bool(config.GEMINI_API_KEY)
    run_live = include_live and has_gemini_key

    golden_runs = {
        "rules_only": evaluate_dataset(GOLDEN_PATH, provider="demo", routing_mode="rules_only", check_drafts=False),
        "hybrid_local": evaluate_dataset(GOLDEN_PATH, provider="demo", routing_mode="hybrid", check_drafts=True),
    }
    ood_runs = {}
    if OOD_PATH.exists():
        ood_runs["rules_only"] = evaluate_dataset(OOD_PATH, provider="demo", routing_mode="rules_only", check_drafts=False)
        ood_runs["hybrid_local"] = evaluate_dataset(OOD_PATH, provider="demo", routing_mode="hybrid", check_drafts=False)

    if run_live:
        print("Running live Gemini-Only vs Hybrid-Gemini ablation on 80 golden cases...")
        golden_runs["gemini_only"] = evaluate_dataset(GOLDEN_PATH, provider="gemini", routing_mode="llm_only", check_drafts=False)
        golden_runs["hybrid_gemini"] = evaluate_dataset(GOLDEN_PATH, provider="gemini", routing_mode="hybrid", check_drafts=False)

    ablation = {
        "reference_date": REF_DATE.isoformat(),
        "live_gemini_included": run_live,
        "golden_80": golden_runs,
        "ood_200": ood_runs,
    }
    ABLATION_PATH.write_text(json.dumps(ablation, indent=2), encoding="utf-8")

    primary = dict(golden_runs["hybrid_local"])
    primary["benchmark_version"] = "golden-v3-ablation"
    primary["reference_date"] = REF_DATE.isoformat()
    REPORT_PATH.write_text(json.dumps(primary, indent=2), encoding="utf-8")
    return ablation


def main():
    ap = argparse.ArgumentParser(description="Run FollowUp AI evaluation & 3-way ablation benchmark.")
    ap.add_argument("--ablation", action="store_true", help="Run multi-config ablation across Golden (80) & OOD (200).")
    ap.add_argument("--live", action="store_true", help="Include live Gemini-Only vs Hybrid-Gemini (requires GEMINI_API_KEY).")
    ap.add_argument("--update-readme", action="store_true", help="Auto-update the ablation tables in README.md.")
    ap.add_argument("--provider", default=os.getenv("AI_PROVIDER", "demo"), choices=["demo", "gemini", "anthropic"])
    args = ap.parse_args()

    if args.ablation or args.provider == "demo":
        ab = run_ablation(include_live=args.live)
        print("\n" + render_ablation_markdown(ab))
        if args.update_readme:
            ok = update_readme_ablation(ab)
            print("README.md updated." if ok else "README.md markers not found; skipped update.")
        if args.live and not ab["live_gemini_included"]:
            print("\nSkipped live Gemini columns because GEMINI_API_KEY is not set in the environment.")
        print(f"Saved -> {ABLATION_PATH} & {REPORT_PATH}")
    else:
        res = evaluate_dataset(GOLDEN_PATH, provider=args.provider, routing_mode="hybrid", check_drafts=True)
        res["benchmark_version"] = "golden-v3"
        res["reference_date"] = REF_DATE.isoformat()
        REPORT_PATH.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
