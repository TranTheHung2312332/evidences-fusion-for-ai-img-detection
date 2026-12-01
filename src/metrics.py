from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.provenance import SCENARIOS


def metrics_for(rows: list[dict], scores, threshold: float = 0.5) -> dict:
    """Compute binary classification metrics at a given score threshold."""
    y = np.array([r["label"] for r in rows])
    scores_arr = np.asarray(scores)
    pred = (scores_arr >= threshold).astype(int)
    result: dict[str, object] = {
        "n": len(y),
        "accuracy": accuracy_score(y, pred),
        "precision_macro": precision_score(y, pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y, pred, average="macro", zero_division=0),
        "precision_weighted": precision_score(y, pred, average="weighted", zero_division=0),
        "recall_weighted": recall_score(y, pred, average="weighted", zero_division=0),
        "f1_macro": f1_score(y, pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y, pred, average="weighted", zero_division=0),
        "ai_precision": precision_score(y, pred, zero_division=0),
        "ai_recall": recall_score(y, pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    }
    if len(set(y)) == 2:
        result["roc_auc"] = roc_auc_score(y, scores_arr)
        result["average_precision"] = average_precision_score(y, scores_arr)
    return {k: v.item() if isinstance(v, np.generic) else v for k, v in result.items()}


def select_validation_threshold(rows: list[dict], scores) -> float:
    """Select the score threshold maximizing accuracy, breaking ties closest to 0.5."""
    y = np.array([row["label"] for row in rows])
    scores_arr = np.asarray(scores)
    order = np.argsort(scores_arr)
    sorted_scores, sorted_y = scores_arr[order], y[order]
    candidates = np.unique(np.r_[0.0, 0.5, 1.0, sorted_scores, np.nextafter(sorted_scores[-1], np.inf)])
    cut = np.searchsorted(sorted_scores, candidates, side="left")
    gain = np.r_[0, np.cumsum(1 - 2 * sorted_y)]
    correct = y.sum() + gain[cut]
    ties = np.flatnonzero(correct == correct.max())
    return float(candidates[ties[np.argmin(np.abs(candidates[ties] - 0.5))]])


def breakdown_report(
    rows: list[dict],
    scores,
    mode: str = "controlled",
    threshold: float = 0.5,
    scenarios: tuple[str, ...] = SCENARIOS,
) -> dict:
    """Build full evaluation breakdown by generator, real source, and scenario/availability."""
    scores_arr = np.asarray(scores)
    pred = scores_arr >= threshold
    result: dict[str, object] = {
        "overall": metrics_for(rows, scores_arr, threshold),
        "by_generator": {},
        "by_real_source": {},
    }
    for generator in sorted({r["generator"] for r in rows if r["label"] == 1}):
        ids = [i for i, r in enumerate(rows) if r["label"] == 1 and r["generator"] == generator]
        result["by_generator"][generator] = {"n": len(ids), "ai_recall": float(pred[ids].mean())}
    for source in sorted({r["source"] for r in rows if r["label"] == 0}):
        ids = [i for i, r in enumerate(rows) if r["label"] == 0 and r["source"] == source]
        result["by_real_source"][source] = {"n": len(ids), "false_positive_rate": float(pred[ids].mean())}

    group = "scenario" if mode == "controlled" else "available"
    groups = scenarios if mode == "controlled" else (False, True)
    detail = {}
    for value in groups:
        ids = [i for i, row in enumerate(rows) if row[group] == value]
        if ids:
            key = value if mode == "controlled" else ("available" if value else "unavailable")
            detail[key] = metrics_for([rows[i] for i in ids], scores_arr[ids], threshold)
    result["by_scenario" if mode == "controlled" else "by_availability"] = detail
    return result
