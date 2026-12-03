# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score


CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from config_utils import parse_args_with_optional_yaml


_SG_PAIR_MODULE = importlib.util.spec_from_file_location(
    "evaluation_sg_pair",
    CURRENT_DIR / "evaluation-SG-pair.py",
)
if _SG_PAIR_MODULE is None or _SG_PAIR_MODULE.loader is None:
    raise ImportError("Failed to load evaluation-SG-pair.py")
evaluation_sg_pair = importlib.util.module_from_spec(_SG_PAIR_MODULE)
_SG_PAIR_MODULE.loader.exec_module(evaluation_sg_pair)

DEFAULT_THRESHOLD = evaluation_sg_pair.DEFAULT_THRESHOLD
parse_prediction_score = evaluation_sg_pair.parse_prediction_score
to_json_serializable = evaluation_sg_pair.to_json_serializable


def evaluate_subset(
    pred_json: str,
    output: str,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict[str, Any]:
    """Evaluate the balanced subset using GT labels and probabilities from the prediction JSONL."""
    rows = _load_prediction_rows(Path(pred_json))
    y_true: list[int] = []
    y_scores: list[float] = []
    failed_parse_count = 0
    api_error_count = 0

    for row in rows:
        gt_label = _parse_row_gt_label(row)
        score = parse_prediction_score(str(row.get("predict", "")))
        if score is None:
            failed_parse_count += 1
            score = threshold
        if row.get("api_error"):
            api_error_count += 1
        y_true.append(gt_label)
        y_scores.append(score)

    y_true_array = np.asarray(y_true, dtype=np.int32)
    y_scores_array = np.asarray(y_scores, dtype=np.float32)
    y_pred_array = (y_scores_array > threshold).astype(np.int32)
    result = {
        "pred_json": pred_json,
        "num_samples": int(len(y_true_array)),
        "num_pos": int(np.sum(y_true_array == 1)),
        "num_neg": int(np.sum(y_true_array == 0)),
        "threshold": float(threshold),
        "precision": float(precision_score(y_true_array, y_pred_array, zero_division=0)),
        "recall": float(recall_score(y_true_array, y_pred_array, zero_division=0)),
        "f1": float(f1_score(y_true_array, y_pred_array, zero_division=0)),
        "ap": _compute_ap(y_true_array, y_scores_array),
        "failed_parse_count": int(failed_parse_count),
        "api_error_count": int(api_error_count),
        "source_indices": [
            (row.get("metadata") or {}).get("source_index") for row in rows if isinstance(row.get("metadata"), dict)
        ],
    }

    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(to_json_serializable(result), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(to_json_serializable(result), ensure_ascii=False, indent=2))
    print(f"Saved subset metrics to {output_path}.")
    return result


def _load_prediction_rows(pred_path: Path) -> list[dict[str, Any]]:
    """Read the prediction JSONL."""
    if not pred_path.is_file():
        raise FileNotFoundError(f"Prediction file not found: {pred_path}")
    rows: list[dict[str, Any]] = []
    with open(pred_path, encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            raw_line = line.strip()
            if not raw_line:
                continue
            try:
                row = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {pred_path}:{line_number}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected object row at {pred_path}:{line_number}.")
            rows.append(row)
    return rows


def _parse_row_gt_label(row: dict[str, Any]) -> int:
    """Take the label from gt_label, falling back to the label JSON text."""
    if row.get("gt_label") is not None:
        return int(round(float(row["gt_label"])))

    label_text = str(row.get("label", ""))
    try:
        data = json.loads(label_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Failed to parse row label: {label_text}") from exc
    first_item = data[0] if isinstance(data, list) and data else data
    if not isinstance(first_item, dict) or "label" not in first_item:
        raise ValueError(f"Missing label in row: {row}")
    return int(round(float(first_item["label"])))


def _compute_ap(y_true: np.ndarray, y_scores: np.ndarray) -> float:
    """Compute AP when both classes are present."""
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return -1.0
    return float(average_precision_score(y_true, y_scores))


def main() -> None:
    """Read CLI/YAML arguments and run the subset evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate social gaze subset predictions.")
    parser.add_argument("--pred_json", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    args = parse_args_with_optional_yaml(
        parser,
        valid_keys={"pred_json", "output", "threshold"},
    )
    evaluate_subset(**vars(args))


if __name__ == "__main__":
    main()
