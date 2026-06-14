from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(y_true == y_pred))


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for true, pred in zip(y_true, y_pred):
        matrix[int(true), int(pred)] += 1
    return matrix


def per_class_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
) -> list[dict[str, float | int | str]]:
    matrix = confusion_matrix(y_true, y_pred, len(class_names))
    report: list[dict[str, float | int | str]] = []
    for idx, name in enumerate(class_names):
        tp = int(matrix[idx, idx])
        support = int(matrix[idx].sum())
        predicted = int(matrix[:, idx].sum())
        recall = tp / support if support else 0.0
        precision = tp / predicted if predicted else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        report.append({
            "class": name,
            "support": support,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        })
    return report


def top_confusions(
    matrix: np.ndarray,
    class_names: list[str],
    top_k: int = 8,
) -> list[dict[str, int | str]]:
    entries: list[dict[str, int | str]] = []
    for true_idx in range(matrix.shape[0]):
        for pred_idx in range(matrix.shape[1]):
            if true_idx == pred_idx:
                continue
            count = int(matrix[true_idx, pred_idx])
            if count > 0:
                entries.append({
                    "true": class_names[true_idx],
                    "predicted": class_names[pred_idx],
                    "count": count,
                })
    entries.sort(key=lambda item: int(item["count"]), reverse=True)
    return entries[:top_k]


def save_json(path: str | Path, payload: object) -> None:
    Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

