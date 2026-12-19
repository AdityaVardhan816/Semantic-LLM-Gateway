from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from gateway.routing.complexity import extract_structural_features
from gateway.schemas import ChatMessage
from training.dataset import build_training_dataset


def _expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(edges[:-1], edges[1:], strict=False):
        mask = (y_prob >= lo) & (y_prob <= hi if hi == 1.0 else y_prob < hi)
        if np.any(mask):
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(y_prob[mask]))
            ece += (np.sum(mask) / n) * abs(acc - conf)
    return round(float(ece), 5)


def _featurize(
    texts: list[str],
    tfidf: TfidfVectorizer,
    scaler: StandardScaler,
    fit: bool = False,
) -> np.ndarray:
    struct_rows = np.vstack(
        [extract_structural_features([ChatMessage(role="user", content=t)]) for t in texts]
    )
    if fit:
        tfidf_mat = tfidf.fit_transform(texts).toarray()
        struct_scaled = scaler.fit_transform(struct_rows)
    else:
        tfidf_mat = tfidf.transform(texts).toarray()
        struct_scaled = scaler.transform(struct_rows)
    return np.hstack([tfidf_mat, struct_scaled]).astype(np.float32)


def train_and_export() -> int:
    samples = build_training_dataset(seed=42)
    texts = [s.text for s in samples]
    y = np.array([s.label for s in samples], dtype=np.int32)
    groups = [s.category for s in samples]

    skf = StratifiedGroupKFold(n_splits=5)
    oof_probs_lr = np.zeros(len(y), dtype=np.float64)
    oof_probs_mlp = np.zeros(len(y), dtype=np.float64)

    for train_idx, val_idx in skf.split(texts, y, groups):
        tr_texts = [texts[i] for i in train_idx]
        va_texts = [texts[i] for i in val_idx]
        y_tr = y[train_idx]

        tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=350, sublinear_tf=True)
        scaler = StandardScaler()
        x_tr = _featurize(tr_texts, tfidf, scaler, fit=True)
        x_va = _featurize(va_texts, tfidf, scaler, fit=False)

        lr_cal = CalibratedClassifierCV(
            LogisticRegression(max_iter=1000, random_state=42),
            cv=3,
            method="sigmoid",
        )
        lr_cal.fit(x_tr, y_tr)
        oof_probs_lr[val_idx] = lr_cal.predict_proba(x_va)[:, 1]

        mlp_cal = CalibratedClassifierCV(
            MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42),
            cv=3,
            method="sigmoid",
        )
        mlp_cal.fit(x_tr, y_tr)
        oof_probs_mlp[val_idx] = mlp_cal.predict_proba(x_va)[:, 1]

    lr_metrics = {
        "roc_auc": round(float(roc_auc_score(y, oof_probs_lr)), 5),
        "f1_at_0_48": round(float(f1_score(y, (oof_probs_lr >= 0.48).astype(int))), 5),
        "brier": round(float(brier_score_loss(y, oof_probs_lr)), 5),
        "ece": _expected_calibration_error(y, oof_probs_lr),
    }
    mlp_metrics = {
        "roc_auc": round(float(roc_auc_score(y, oof_probs_mlp)), 5),
        "f1_at_0_48": round(float(f1_score(y, (oof_probs_mlp >= 0.48).astype(int))), 5),
        "brier": round(float(brier_score_loss(y, oof_probs_mlp)), 5),
        "ece": _expected_calibration_error(y, oof_probs_mlp),
    }

    # Cost-Quality Pareto sweep across thresholds
    # Simulated per-request costs: fast=$0.00015, frontier=$0.00250
    pareto_curve = []
    for thr in (0.25, 0.35, 0.48, 0.60, 0.75):
        preds = (oof_probs_lr >= thr).astype(int)
        frontier_pct = float(np.mean(preds))
        acc = float(np.mean(preds == y))
        avg_cost = frontier_pct * 0.0025 + (1.0 - frontier_pct) * 0.00015
        savings = (0.0025 - avg_cost) / 0.0025 * 100.0
        pareto_curve.append(
            {
                "threshold": thr,
                "accuracy": round(acc, 4),
                "frontier_escalation_pct": round(frontier_pct * 100.0, 2),
                "cost_savings_vs_frontier_pct": round(savings, 2),
            }
        )

    # Fit final calibrated model on full dataset and export portable artifact
    final_tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=350, sublinear_tf=True)
    final_scaler = StandardScaler()
    x_all = _featurize(texts, final_tfidf, final_scaler, fit=True)
    final_model = CalibratedClassifierCV(
        LogisticRegression(max_iter=1000, random_state=42),
        cv=5,
        method="sigmoid",
    )
    final_model.fit(x_all, y)

    artifact_dir = Path(__file__).resolve().parents[1] / "src" / "gateway" / "routing" / "artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = artifact_dir / "router_model.joblib"
    metrics_path = artifact_dir / "router_metrics.json"

    joblib.dump(
        {
            "tfidf": final_tfidf,
            "scaler": final_scaler,
            "model": final_model,
            "version": "v2.0-calibrated-lr",
        },
        bundle_path,
    )

    report = {
        "dataset_size": len(samples),
        "positive_rate": round(float(np.mean(y)), 3),
        "calibrated_logistic_cv": lr_metrics,
        "calibrated_mlp_cv": mlp_metrics,
        "pareto_sweep": pareto_curve,
    }
    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(train_and_export())
