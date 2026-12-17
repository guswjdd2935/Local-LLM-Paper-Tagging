from typing import Dict, Iterable, Tuple

import numpy as np
from sklearn.metrics import f1_score

from .label_utils import LEVELS
from .time_utils import per_sample_ms


def _to_array(values: Iterable[int]) -> np.ndarray:
    return np.asarray(list(values), dtype=np.int64)


def _safe_f1(y_true: np.ndarray, y_pred: np.ndarray, average: str) -> float:
    mask = y_true != -100
    if mask.sum() == 0:
        return 0.0
    return float(f1_score(y_true[mask], y_pred[mask], average=average, zero_division=0))


def compute_hierarchical_metrics(
    true_labels: Dict[str, Iterable[int]],
    pred_labels: Dict[str, Iterable[int]],
    inference_time_total_sec: float,
    parameter_count: int,
    trainable_parameter_count: int,
) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    true_arrays = {level: _to_array(true_labels[level]) for level in LEVELS}
    pred_arrays = {level: _to_array(pred_labels[level]) for level in LEVELS}
    num_samples = len(next(iter(true_arrays.values()))) if true_arrays else 0

    metrics: Dict[str, float] = {
        "inference_time_total_sec": float(inference_time_total_sec),
        "inference_time_per_sample_ms": per_sample_ms(inference_time_total_sec, num_samples),
        "parameter_count": int(parameter_count),
        "parameter_count_billion": float(parameter_count / 1e9),
        "trainable_parameter_count": int(trainable_parameter_count),
    }
    correctness: Dict[str, np.ndarray] = {}

    for level in LEVELS:
        y_true = true_arrays[level]
        y_pred = pred_arrays[level]
        mask = y_true != -100
        correct = np.zeros(num_samples, dtype=bool)
        if mask.sum() > 0:
            correct[mask] = y_true[mask] == y_pred[mask]
            metrics[f"{level}_accuracy"] = float(correct[mask].mean())
        else:
            metrics[f"{level}_accuracy"] = 0.0
        metrics[f"{level}_macro_f1"] = _safe_f1(y_true, y_pred, "macro")
        metrics[f"{level}_weighted_f1"] = _safe_f1(y_true, y_pred, "weighted")
        correctness[level] = correct

    if num_samples == 0:
        metrics["full_path_accuracy"] = 0.0
        metrics["hierarchical_score"] = 0.0
        correctness["full_path"] = np.asarray([], dtype=bool)
        correctness["hierarchical_score"] = np.asarray([], dtype=float)
        return metrics, correctness

    full_label_mask = np.ones(num_samples, dtype=bool)
    full_correct = np.ones(num_samples, dtype=bool)
    score = np.zeros(num_samples, dtype=float)
    for level in LEVELS:
        full_label_mask &= true_arrays[level] != -100
        full_correct &= correctness[level]
        score += correctness[level].astype(float) * 0.25

    if full_label_mask.sum() > 0:
        metrics["full_path_accuracy"] = float(full_correct[full_label_mask].mean())
    else:
        metrics["full_path_accuracy"] = 0.0
    metrics["hierarchical_score"] = float(score.mean())
    correctness["full_path"] = full_correct & full_label_mask
    correctness["hierarchical_score"] = score
    return metrics, correctness
