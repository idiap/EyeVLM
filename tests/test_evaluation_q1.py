# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

MODULE_PATH = REPO_ROOT / "evaluation" / "evaluation-q1.py"
MODULE_SPEC = importlib.util.spec_from_file_location("evaluation_q1", MODULE_PATH)
assert MODULE_SPEC is not None and MODULE_SPEC.loader is not None
evaluation_q1 = importlib.util.module_from_spec(MODULE_SPEC)
MODULE_SPEC.loader.exec_module(evaluation_q1)


def _write_prediction_jsonl(path: Path, gaze_point: list[float], inout: float = 1.0) -> None:
    record = {"predict": json.dumps([{"inout": inout, "gaze_point": gaze_point}])}
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")


def test_load_predictions_auto_scales_qwen_coordinates_without_qwen_filename(tmp_path: Path) -> None:
    pred_path = tmp_path / "predictions.jsonl"
    _write_prediction_jsonl(pred_path, [250, 750])

    pred_gaze_points, pred_inouts, coord_scales, parse_success = evaluation_q1.load_predictions(str(pred_path))

    assert coord_scales == [1000.0]
    assert np.allclose(pred_gaze_points[0], np.array([0.25, 0.75], dtype=np.float32))
    assert pred_inouts == [1.0]


def test_load_predictions_keeps_normalized_coordinates(tmp_path: Path) -> None:
    pred_path = tmp_path / "predictions.jsonl"
    _write_prediction_jsonl(pred_path, [0.25, 0.75])

    pred_gaze_points, pred_inouts, coord_scales, parse_success = evaluation_q1.load_predictions(str(pred_path))

    assert coord_scales == [1.0]
    assert np.allclose(pred_gaze_points[0], np.array([0.25, 0.75], dtype=np.float32))
    assert pred_inouts == [1.0]


def test_load_predictions_infers_scale_per_sample(tmp_path: Path) -> None:
    pred_path = tmp_path / "predictions.jsonl"
    records = [
        {"predict": json.dumps([{"inout": 1.0, "gaze_point": [0.25, 0.75]}])},
        {"predict": json.dumps([{"inout": 0.0, "gaze_point": [250, 750]}])},
    ]
    pred_path.write_text("\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8")

    pred_gaze_points, pred_inouts, coord_scales, parse_success = evaluation_q1.load_predictions(str(pred_path))

    assert coord_scales == [1.0, 1000.0]
    assert np.allclose(pred_gaze_points[0], np.array([0.25, 0.75], dtype=np.float32))
    assert np.allclose(pred_gaze_points[1], np.array([0.25, 0.75], dtype=np.float32))
    assert pred_inouts == [1.0, 0.0]


def test_compute_vat_childplay_metrics_returns_f1_with_strict_threshold() -> None:
    pred_points = [
        np.array([0.2, 0.2], dtype=np.float32),
        np.array([0.4, 0.4], dtype=np.float32),
        np.array([0.6, 0.6], dtype=np.float32),
        np.array([0.8, 0.8], dtype=np.float32),
    ]
    gt_points = [
        np.array([0.2, 0.2], dtype=np.float32),
        np.array([0.4, 0.4], dtype=np.float32),
        np.array([0.6, 0.6], dtype=np.float32),
        np.array([0.8, 0.8], dtype=np.float32),
    ]
    head_centers = [
        np.array([0.0, 0.0], dtype=np.float32),
        np.array([0.0, 0.0], dtype=np.float32),
        np.array([0.0, 0.0], dtype=np.float32),
        np.array([0.0, 0.0], dtype=np.float32),
    ]

    metrics = evaluation_q1.compute_vat_childplay_metrics(
        pred_points,
        gt_points,
        gt_inouts=[1.0, 1.0, 0.0, 0.0],
        pred_inouts=[0.5, 0.9, 0.4, 0.7],
        head_centers=head_centers,
    )

    assert metrics["threshold"] == 0.5
    assert metrics["f1"] == 0.5
    assert metrics["dist"] == 0.0
    assert metrics["ang_err"] < 0.05
