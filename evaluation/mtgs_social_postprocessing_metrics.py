# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class BinaryOperatingPoint:
    """Binary operating point chosen from continuous scores."""

    precision: float
    recall: float
    f1: float
    threshold: float


def _ranked_binary_counts(
    labels: tuple[int, ...], scores: tuple[float, ...]
) -> tuple[FloatArray, FloatArray, FloatArray, float]:
    """Aggregate TP and predicted-positive counts per unique threshold, by descending score."""
    label_array = np.asarray(labels, dtype=np.int64)
    score_array = np.asarray(scores, dtype=np.float64)
    order = np.argsort(score_array, kind="mergesort")[::-1]
    sorted_labels = label_array[order]
    sorted_scores = score_array[order]
    threshold_ends = np.concatenate((np.flatnonzero(np.diff(sorted_scores)), np.asarray([len(scores) - 1])))
    thresholds = np.asarray(sorted_scores[threshold_ends], dtype=np.float64)
    true_positives = np.asarray(np.cumsum(sorted_labels)[threshold_ends], dtype=np.float64)
    predicted_positives = np.asarray(threshold_ends + 1, dtype=np.float64)
    return thresholds, true_positives, predicted_positives, float(np.sum(label_array))


def average_precision(labels: tuple[int, ...], scores: tuple[float, ...]) -> float:
    """Compute binary average precision with sklearn's non-interpolated definition."""
    positives = sum(labels)
    if not positives:
        return 0.0
    _, true_positives, predicted_positives, _ = _ranked_binary_counts(labels, scores)
    precision = true_positives / predicted_positives
    recall = true_positives / positives
    previous_recall = np.concatenate((np.asarray([0.0]), recall[:-1]))
    return float(np.sum((recall - previous_recall) * precision))


def best_f1_operating_point(labels: tuple[int, ...], scores: tuple[float, ...]) -> BinaryOperatingPoint:
    """Find the max F1 with score >= threshold; ties pick the lowest threshold."""
    thresholds, true_positives, predicted_positives, actual_positives = _ranked_binary_counts(labels, scores)
    precision = true_positives / predicted_positives
    recall = true_positives / actual_positives if actual_positives else np.zeros_like(true_positives, dtype=np.float64)
    denominator = precision + recall
    f1_scores = np.divide(
        2.0 * precision * recall,
        denominator,
        out=np.zeros_like(precision, dtype=np.float64),
        where=denominator != 0.0,
    )
    best_f1 = np.max(f1_scores)
    best_index = int(np.flatnonzero(f1_scores == best_f1)[-1])
    return BinaryOperatingPoint(
        precision=float(precision[best_index]),
        recall=float(recall[best_index]),
        f1=float(f1_scores[best_index]),
        threshold=float(thresholds[best_index]),
    )
