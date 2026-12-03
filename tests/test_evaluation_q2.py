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
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

MODULE_PATH = REPO_ROOT / "evaluation" / "evaluation-q2.py"
MODULE_SPEC = importlib.util.spec_from_file_location("evaluation_q2", MODULE_PATH)
assert MODULE_SPEC is not None and MODULE_SPEC.loader is not None
evaluation_q2 = importlib.util.module_from_spec(MODULE_SPEC)
MODULE_SPEC.loader.exec_module(evaluation_q2)


def _write_prediction_jsonl(path: Path, gaze_point: list[float]) -> None:
    record = {"predict": json.dumps([{"gaze_point": gaze_point}])}
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")


def _write_gaze_gt_json(path: Path, gaze_point: list[float]) -> None:
    sample = {
        "images": ["/tmp/fake-image.jpg"],
        "metadata": {
            "head_bbox": [0.1, 0.2, 0.3, 0.4],
            "inout": 1.0,
        },
        "conversations": [
            {"from": "human", "value": "<image>\nHead bounding box: [100, 200, 300, 400]"},
            {"from": "gpt", "value": json.dumps([{"gaze_point": gaze_point}])},
        ],
    }
    path.write_text(json.dumps([sample]), encoding="utf-8")


def _build_gaze_sample(image_path: Path, gaze_point: list[float]) -> dict:
    return {
        "images": [str(image_path)],
        "metadata": {
            "head_bbox": [0.1, 0.2, 0.3, 0.4],
            "inout": 1.0,
        },
        "conversations": [
            {"from": "human", "value": "<image>\nHead bounding box: [100, 200, 300, 400]"},
            {"from": "gpt", "value": json.dumps([{"gaze_point": gaze_point}])},
        ],
    }


def test_load_gaze_predictions_auto_scales_qwen_coordinates_without_qwen_filename(tmp_path: Path) -> None:
    pred_path = tmp_path / "predictions.jsonl"
    _write_prediction_jsonl(pred_path, [250, 750])

    pred_gaze_points, coord_scales = evaluation_q2.load_gaze_predictions(str(pred_path))

    assert coord_scales == [1000.0]
    assert np.allclose(pred_gaze_points[0], np.array([0.25, 0.75], dtype=np.float32))


def test_load_gaze_predictions_keeps_normalized_coordinates(tmp_path: Path) -> None:
    pred_path = tmp_path / "predictions.jsonl"
    _write_prediction_jsonl(pred_path, [0.25, 0.75])

    pred_gaze_points, coord_scales = evaluation_q2.load_gaze_predictions(str(pred_path))

    assert coord_scales == [1.0]
    assert np.allclose(pred_gaze_points[0], np.array([0.25, 0.75], dtype=np.float32))


def test_load_gaze_predictions_infers_scale_per_sample(tmp_path: Path) -> None:
    pred_path = tmp_path / "predictions.jsonl"
    records = [
        {"predict": json.dumps([{"gaze_point": [0.25, 0.75]}])},
        {"predict": json.dumps([{"gaze_point": [250, 750]}])},
    ]
    pred_path.write_text("\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8")

    pred_gaze_points, coord_scales = evaluation_q2.load_gaze_predictions(str(pred_path))

    assert coord_scales == [1.0, 1000.0]
    assert np.allclose(pred_gaze_points[0], np.array([0.25, 0.75], dtype=np.float32))
    assert np.allclose(pred_gaze_points[1], np.array([0.25, 0.75], dtype=np.float32))


def test_evaluate_gaze_supports_gaze_only_inputs(tmp_path: Path) -> None:
    gt_path = tmp_path / "gazefollow_test_coord_qwen_gaze_sharegpt.json"
    pred_path = tmp_path / "predictions.jsonl"
    _write_gaze_gt_json(gt_path, [250, 750])
    _write_prediction_jsonl(pred_path, [250, 750])

    metrics = evaluation_q2.evaluate_gaze(str(gt_path), str(pred_path), dataset="gazefollow")

    assert set(metrics) == {"dist_to_avg", "avg_dist", "min_dist", "ang_err"}
    assert abs(metrics["dist_to_avg"]) < 1e-6
    assert abs(metrics["avg_dist"]) < 1e-6
    assert abs(metrics["min_dist"]) < 1e-6
    assert metrics["ang_err"] < 0.05


def test_parse_gaze_from_text_recovers_space_split_json() -> None:
    text = ' [ {" ga ze _ point ": [ 0 . 2 8 9 , 0 . 3 6 ] }]'

    parsed = evaluation_q2.parse_gaze_from_text(text)

    assert parsed == [0.289, 0.36]


def test_parse_inout_from_text_recovers_space_split_json() -> None:
    text = ' [ {" in out ": 1 . 0 }]'

    parsed = evaluation_q2.parse_inout_from_text(text)

    assert parsed == 1.0


def test_load_inout_predictions_recovers_space_split_json(tmp_path: Path) -> None:
    pred_path = tmp_path / "predictions.jsonl"
    pred_path.write_text(json.dumps({"predict": ' [ {" in out ": 1 . 0 }]'}) + "\n", encoding="utf-8")

    pred_inouts = evaluation_q2.load_inout_predictions(str(pred_path))

    assert pred_inouts == [1.0]


def test_compute_inout_metrics_returns_f1_with_strict_threshold() -> None:
    metrics = evaluation_q2.compute_inout_metrics(
        gt_inouts=[1.0, 1.0, 0.0, 0.0],
        pred_inouts=[0.5, 0.9, 0.4, 0.7],
    )

    assert metrics["threshold"] == 0.5
    assert metrics["f1"] == 0.5
    assert 0.0 <= metrics["ap"] <= 1.0


def test_save_gaze_only_visualizations_saves_evenly_spaced_samples(tmp_path: Path) -> None:
    gt_path = tmp_path / "gazefollow_test_coord_qwen_gaze_sharegpt.json"
    pred_path = tmp_path / "predictions.jsonl"
    vis_dir = tmp_path / "vis"

    gt_samples = []
    pred_lines = []
    for idx in range(5):
        image_path = tmp_path / f"image_{idx}.jpg"
        Image.new("RGB", (32, 24), color="white").save(image_path)
        gt_samples.append(_build_gaze_sample(image_path, [100 + idx, 200 + idx]))
        pred_lines.append(json.dumps({"predict": json.dumps([{"gaze_point": [100 + idx, 200 + idx]}])}))

    gt_path.write_text(json.dumps(gt_samples), encoding="utf-8")
    pred_path.write_text("\n".join(pred_lines) + "\n", encoding="utf-8")

    evaluation_q2.save_gaze_only_visualizations(
        str(gt_path),
        str(pred_path),
        output_path=None,
        vis_dir=str(vis_dir),
        num_vis=2,
    )

    saved_files = sorted(vis_dir.glob("*.png"))
    assert len(saved_files) == 2
    assert saved_files[0].name.startswith("000_idx_00001_image_1")
    assert saved_files[1].name.startswith("001_idx_00003_image_3")
