"""Train, calibrate, and evaluate the Stage-1 Local ML Triage Classifier on the 1,000-example
train/val corpus (`data/triage_train_val.jsonl`) with strict OOD held-out evaluation
(`evals/ood_test_dataset.jsonl`).

Run:
    cd backend && python -m app.ml.dataset_builder && python -m app.ml.train_triage
"""
from collections import Counter
import json
import math
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

from .triage import (
    ARTIFACT_PATH,
    PRIORITY_CLASSES,
    expected_calibration_error,
    sigmoid,
    softmax,
    tokenize_ngrams,
    vectorize_text,
)

ROOT = Path(__file__).resolve().parents[3]
TRAIN_VAL_PATH = ROOT / "data" / "triage_train_val.jsonl"
OOD_TEST_PATH = ROOT / "evals" / "ood_test_dataset.jsonl"


def load_jsonl(path: Path) -> list[tuple[str, int, str]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        rows.append((obj["text"], int(bool(obj["follow_up_required"])), obj["priority"]))
    return rows


def build_vocab_idf(texts: list[str], min_df: int = 2, max_features: int = 1800) -> tuple[dict[str, int], list[float]]:
    df: Counter[str] = Counter()
    for t in texts:
        for g in set(tokenize_ngrams(t)):
            df[g] += 1
    items = [(g, c) for g, c in df.items() if c >= min_df]
    items.sort(key=lambda x: (-x[1], x[0]))
    items = items[:max_features]
    n_docs = len(texts)
    vocab = {g: i for i, (g, _) in enumerate(items)}
    idf = [math.log((1.0 + n_docs) / (1.0 + c)) + 1.0 for _, c in items]
    return vocab, idf


def fit_binary_logreg(X: np.ndarray, y: np.ndarray, l2: float = 1.0) -> tuple[np.ndarray, float]:
    n, d = X.shape
    n_pos = max(1.0, float(np.sum(y == 1)))
    n_neg = max(1.0, float(np.sum(y == 0)))
    sw = np.where(y == 1, n / (2.0 * n_pos), n / (2.0 * n_neg))
    w0 = np.zeros(d + 1, dtype=np.float64)

    def loss_and_grad(params):
        w, b = params[:-1], params[-1]
        z = X @ w + b
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        eps = 1e-12
        nll = -np.mean(sw * (y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)))
        loss = nll + 0.5 * l2 * np.sum(w * w) / n
        diff = sw * (p - y) / n
        gw = X.T @ diff + (l2 / n) * w
        gb = float(np.sum(diff))
        return float(loss), np.append(gw, gb)

    res = minimize(loss_and_grad, w0, jac=True, method="L-BFGS-B", options={"maxiter": 350})
    return res.x[:-1], float(res.x[-1])


def fit_platt_scaling(logits: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    def loss_fn(params):
        a, b = params
        z = a * logits + b
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        eps = 1e-12
        return float(-np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)))

    res = minimize(loss_fn, np.array([1.0, 0.0]), method="Nelder-Mead", options={"maxiter": 500})
    a = float(np.clip(res.x[0], 0.2, 4.0))
    b = float(np.clip(res.x[1], -2.5, 2.5))
    return a, b


def fit_multinomial_softmax(X: np.ndarray, y: np.ndarray, n_classes: int = 4, l2: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    n, d = X.shape
    Y_oh = np.eye(n_classes)[y]
    w0 = np.zeros((d + 1) * n_classes, dtype=np.float64)

    def loss_and_grad(params):
        M = params.reshape(d + 1, n_classes)
        W, b = M[:-1], M[-1]
        logits = X @ W + b
        logits -= np.max(logits, axis=1, keepdims=True)
        exp_l = np.exp(logits)
        probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
        eps = 1e-12
        nll = -np.mean(np.sum(Y_oh * np.log(probs + eps), axis=1))
        loss = nll + 0.5 * l2 * np.sum(W * W) / n
        diff = (probs - Y_oh) / n
        gW = X.T @ diff + (l2 / n) * W
        gb = np.sum(diff, axis=0)
        return float(loss), np.vstack([gW, gb]).ravel()

    res = minimize(loss_and_grad, w0, jac=True, method="L-BFGS-B", options={"maxiter": 400})
    M = res.x.reshape(d + 1, n_classes)
    return M[:-1], M[-1]


def fit_temperature_scaling(logits: np.ndarray, y: np.ndarray) -> float:
    def loss_fn(t_arr):
        T = float(np.clip(t_arr[0], 0.15, 8.0))
        scaled = logits / T
        scaled -= np.max(scaled, axis=1, keepdims=True)
        probs = np.exp(scaled)
        probs /= np.sum(probs, axis=1, keepdims=True)
        eps = 1e-12
        return float(-np.mean(np.log(probs[np.arange(len(y)), y] + eps)))

    res = minimize(loss_fn, np.array([1.0]), method="Nelder-Mead", options={"maxiter": 300})
    return round(float(np.clip(res.x[0], 0.2, 5.0)), 4)


def macro_f1(y_true: list[int], y_pred: list[int], classes: list[int]) -> float:
    f1s = []
    for c in classes:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp == c)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != c and yp == c)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp != c)
        if tp + fn == 0:
            continue
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) else 0.0)
    return round(float(np.mean(f1s)), 4)


def _eval_split(X, y_fu, y_pri, fu_w, fu_b, platt_a, platt_b, pri_W, pri_b, temp):
    fu_logits = X @ fu_w + fu_b
    fu_probs = [sigmoid(platt_a * float(z) + platt_b) for z in fu_logits]
    fu_preds = [1 if p >= 0.5 else 0 for p in fu_probs]
    fu_ece = expected_calibration_error(
        [p if p >= 0.5 else 1.0 - p for p in fu_probs],
        [int(yp == yt) for yp, yt in zip(fu_preds, y_fu)],
    )

    pri_logits = X @ pri_W + pri_b
    pri_probs = [softmax(row, temp) for row in pri_logits]
    pri_preds = [int(np.argmax(p)) for p in pri_probs]
    pri_ece = expected_calibration_error(
        [float(np.max(p)) for p in pri_probs],
        [int(yp == yt) for yp, yt in zip(pri_preds, y_pri)],
    )
    return {
        "size": int(len(y_fu)),
        "followup_accuracy": round(float(np.mean(np.array(fu_preds) == y_fu)), 4),
        "followup_f1": macro_f1([int(x) for x in y_fu], fu_preds, [0, 1]),
        "followup_ece": fu_ece,
        "priority_accuracy": round(float(np.mean(np.array(pri_preds) == y_pri)), 4),
        "priority_macro_f1": macro_f1([int(x) for x in y_pri], pri_preds, [0, 1, 2, 3]),
        "priority_ece": pri_ece,
    }


def train_and_save() -> dict:
    if not TRAIN_VAL_PATH.exists() or not OOD_TEST_PATH.exists():
        from . import dataset_builder
        dataset_builder.main()

    samples = load_jsonl(TRAIN_VAL_PATH)
    ood_samples = load_jsonl(OOD_TEST_PATH)

    # Stratified 80/20 split on train/val corpus
    rng = np.random.default_rng(42)
    train_idx_list, val_idx_list = [], []
    by_bucket: dict[tuple[int, str], list[int]] = {}
    for idx, (_, fu, pri) in enumerate(samples):
        by_bucket.setdefault((fu, pri), []).append(idx)
    for _, idxs in sorted(by_bucket.items()):
        arr = np.array(idxs)
        rng.shuffle(arr)
        n_val = max(1, int(round(0.20 * len(arr))))
        val_idx_list.extend(arr[:n_val].tolist())
        train_idx_list.extend(arr[n_val:].tolist())
    train_idx = np.array(train_idx_list, dtype=np.int64)
    val_idx = np.array(val_idx_list, dtype=np.int64)

    train_texts = [samples[i][0] for i in train_idx]
    val_texts = [samples[i][0] for i in val_idx]
    ood_texts = [s[0] for s in ood_samples]

    # Fit vocab/IDF strictly on train split only (zero leakage into val or OOD test!)
    vocab, idf = build_vocab_idf(train_texts, min_df=2, max_features=1800)
    X_train = np.vstack([vectorize_text(t, vocab, idf) for t in train_texts])
    X_val = np.vstack([vectorize_text(t, vocab, idf) for t in val_texts])
    X_ood = np.vstack([vectorize_text(t, vocab, idf) for t in ood_texts])

    p2i = {c: idx for idx, c in enumerate(PRIORITY_CLASSES)}
    y_fu_train = np.array([samples[i][1] for i in train_idx], dtype=np.float64)
    y_fu_val = np.array([samples[i][1] for i in val_idx], dtype=np.float64)
    y_fu_ood = np.array([s[1] for s in ood_samples], dtype=np.float64)

    y_pri_train = np.array([p2i[samples[i][2]] for i in train_idx], dtype=np.int64)
    y_pri_val = np.array([p2i[samples[i][2]] for i in val_idx], dtype=np.int64)
    y_pri_ood = np.array([p2i[s[2]] for s in ood_samples], dtype=np.int64)

    # Fit models on train split
    fu_w, fu_b = fit_binary_logreg(X_train, y_fu_train, l2=1.2)
    pri_W, pri_b = fit_multinomial_softmax(X_train, y_pri_train, n_classes=4, l2=1.2)

    # Calibrate on held-out val split (keep calibration only if it improves val ECE)
    raw_val = _eval_split(X_val, y_fu_val, y_pri_val, fu_w, fu_b, 1.0, 0.0, pri_W, pri_b, 1.0)
    pa, pb = fit_platt_scaling(X_val @ fu_w + fu_b, y_fu_val)
    temp = fit_temperature_scaling(X_val @ pri_W + pri_b, y_pri_val)
    cal_val = _eval_split(X_val, y_fu_val, y_pri_val, fu_w, fu_b, pa, pb, pri_W, pri_b, temp)

    if cal_val["followup_ece"] > raw_val["followup_ece"]:
        pa, pb = 1.0, 0.0
    if cal_val["priority_ece"] > raw_val["priority_ece"]:
        temp = 1.0

    final_val = _eval_split(X_val, y_fu_val, y_pri_val, fu_w, fu_b, pa, pb, pri_W, pri_b, temp)
    final_ood = _eval_split(X_ood, y_fu_ood, y_pri_ood, fu_w, fu_b, pa, pb, pri_W, pri_b, temp)

    val_metrics = {
        "train_size": int(len(train_idx)),
        "val_size": int(len(val_idx)),
        "ood_test_size": int(len(ood_samples)),
        "vocab_size": len(vocab),
        "followup_val_accuracy": final_val["followup_accuracy"],
        "followup_val_f1": final_val["followup_f1"],
        "followup_ece_before": raw_val["followup_ece"],
        "followup_ece_after": final_val["followup_ece"],
        "priority_val_accuracy": final_val["priority_accuracy"],
        "priority_val_macro_f1": final_val["priority_macro_f1"],
        "priority_ece_before": raw_val["priority_ece"],
        "priority_ece_after": final_val["priority_ece"],
        "ood_followup_accuracy": final_ood["followup_accuracy"],
        "ood_followup_f1": final_ood["followup_f1"],
        "ood_followup_ece": final_ood["followup_ece"],
        "ood_priority_accuracy": final_ood["priority_accuracy"],
        "ood_priority_macro_f1": final_ood["priority_macro_f1"],
        "ood_priority_ece": final_ood["priority_ece"],
        "temperature": temp,
        "platt_a": round(pa, 4),
        "platt_b": round(pb, 4),
    }

    artifact = {
        "version": "tfidf-logreg-calibrated-v2-1k",
        "vocab": vocab,
        "idf": [round(x, 6) for x in idf],
        "followup_model": {
            "w": [round(float(x), 6) for x in fu_w],
            "b": round(float(fu_b), 6),
            "platt_a": round(pa, 4),
            "platt_b": round(pb, 4),
        },
        "priority_model": {
            "W": [[round(float(v), 6) for v in row] for row in pri_W],
            "b": [round(float(v), 6) for v in pri_b],
            "temperature": temp,
        },
        "validation_metrics": val_metrics,
    }

    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    ARTIFACT_PATH.write_text(json.dumps(artifact), encoding="utf-8")
    return val_metrics


if __name__ == "__main__":
    metrics = train_and_save()
    print("Trained & calibrated Stage-1 triage model (v2, 1k train/val + 200 OOD test) ->", ARTIFACT_PATH)
    print(json.dumps(metrics, indent=2))
