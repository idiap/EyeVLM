# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import TypeAdapter

from evaluation.gazefollow_grid import (
    GridCell,
    GridMetrics,
    GridSize,
    InvalidEvaluationInputError,
    ParsedGridPrediction,
    Point,
    axis_label,
    evaluate_grid_files,
    parse_grid_prediction,
    point_to_cell,
)


def test_axis_label_uses_excel_style_alphabetic_labels() -> None:
    # Given / When: zero-based axis positions spanning one- and two-letter labels.
    labels = [axis_label(index) for index in (0, 25, 26, 31)]

    # Then: labels remain alphabetic through the 32-by-32 experiment.
    assert labels == ["A", "Z", "AA", "AF"]


def test_point_to_cell_clamps_image_boundaries() -> None:
    # Given: normalized points at the image boundaries and a ten-by-ten grid.
    cases = [
        (Point(x=0.0, y=0.0), GridCell(row=0, column=0)),
        (Point(x=0.999, y=0.999), GridCell(row=9, column=9)),
        (Point(x=1.0, y=1.0), GridCell(row=9, column=9)),
    ]
    grid_size = GridSize(10)

    # When: every normalized point is mapped to a cell.
    cells = [point_to_cell(point, grid_size) for point, _ in cases]

    # Then: points on the bottom/right image boundary remain in the final cell.
    assert cells == [expected for _, expected in cases]


def test_parse_grid_prediction_accepts_fenced_json_and_normalizes_letters() -> None:
    # Given: a model response following the PrBase grid schema.
    response = """### Gaze Cell ###
```json
[
  {"inout": 0.9, "gaze_cell": {"row": "f", "column": "g"}}
]
```"""

    # When: the response is parsed for a ten-by-ten grid.
    parsed = parse_grid_prediction(response, GridSize(10))

    # Then: alphabetic labels resolve to the intended zero-based cell.
    assert parsed == ParsedGridPrediction(cell=GridCell(row=5, column=6))


def test_parse_grid_prediction_rejects_numerical_axis_indices() -> None:
    # Given: a response that violates the alphabetic-only output contract.
    response = '[{"inout": 1.0, "gaze_cell": {"row": "A", "column": "7"}}]'

    # When: the response is parsed.
    parsed = parse_grid_prediction(response, GridSize(10))

    # Then: it is counted as an invalid prediction rather than silently accepted.
    assert not isinstance(parsed, ParsedGridPrediction)


def test_parse_grid_prediction_accepts_two_letter_axis_labels() -> None:
    # Given: a valid response using two-letter row and column labels on a 32x32 grid.
    response = '[{"inout": 0.8, "gaze_cell": {"row": "AA", "column": "AF"}}]'

    # When: parse the response on a 32x32 grid.
    parsed = parse_grid_prediction(response, GridSize(32))

    # Then: AA and AF map to zero-based indices 26 and 31.
    assert parsed == ParsedGridPrediction(cell=GridCell(row=26, column=31))


@pytest.mark.parametrize(
    "response",
    [
        '[{"gaze_cell": {"row": "A", "column": "B"}}]',
        '[{"inout": "not-a-score", "gaze_cell": {"row": "A", "column": "B"}}]',
    ],
)
def test_parse_grid_prediction_ignores_unscored_inout(response: str) -> None:
    # Given: a valid grid cell, but the unscored inout field is missing or malformed.

    # When: parse the response with the grid localization protocol only.
    parsed = parse_grid_prediction(response, GridSize(4))

    # Then: inout does not invalidate a correct grid prediction.
    assert parsed == ParsedGridPrediction(cell=GridCell(row=0, column=1))


def test_evaluate_grid_files_computes_cell_and_distance_metrics(tmp_path: Path) -> None:
    # Given: two aligned GazeFollow samples and two valid grid predictions.
    gt_path = tmp_path / "gt.json"
    pred_path = tmp_path / "pred.jsonl"
    _ = gt_path.write_text(
        json.dumps(
            [
                {
                    "metadata": {
                        "head_bbox": [0.0, 0.0, 0.2, 0.2],
                        "multi_gaze_points": [[0.2, 0.2], [0.3, 0.3]],
                    }
                },
                {
                    "metadata": {
                        "head_bbox": [0.4, 0.4, 0.6, 0.6],
                        "multi_gaze_points": [[0.75, 0.75]],
                    }
                },
            ]
        ),
        encoding="utf-8",
    )
    _ = pred_path.write_text(
        "\n".join(
            [
                json.dumps({"predict": '[{"inout": 1.0, "gaze_cell": {"row": "B", "column": "B"}}]'}),
                json.dumps({"predict": '[{"inout": 1.0, "gaze_cell": {"row": "A", "column": "B"}}]'}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # When: the files are evaluated on a four-by-four grid.
    metrics = evaluate_grid_files(gt_path, pred_path, GridSize(4))

    # Then: exact/annotation hits and output validity reflect both samples.
    assert metrics.num_samples == 2
    assert metrics.valid_predictions == 2
    assert math.isclose(metrics.valid_rate, 1.0)
    assert math.isclose(metrics.mean_point_cell_accuracy, 0.5)
    assert math.isclose(metrics.modal_annotation_cell_accuracy, 0.5)
    assert math.isclose(metrics.any_annotation_cell_accuracy, 0.5)
    assert math.isclose(metrics.adjacent_mean_cell_accuracy, 0.5)
    assert metrics.dist_to_avg is not None and metrics.dist_to_avg > 0.0


def test_evaluate_grid_files_separates_mean_and_modal_targets(tmp_path: Path) -> None:
    # Given: one sample whose mode cell is A1 but whose annotation mean falls in B2.
    gt_path = tmp_path / "gt.json"
    pred_path = tmp_path / "pred.jsonl"
    _ = gt_path.write_text(
        json.dumps(
            [
                {
                    "metadata": {
                        "head_bbox": [0.0, 0.0, 0.2, 0.2],
                        "multi_gaze_points": [[0.1, 0.1], [0.1, 0.1], [0.9, 0.9]],
                    }
                }
            ]
        ),
        encoding="utf-8",
    )
    _ = pred_path.write_text(
        json.dumps({"predict": '[{"gaze_cell": {"row": "A", "column": "A"}}]'}) + "\n",
        encoding="utf-8",
    )

    # When: evaluate an A1 prediction on a 4x4 grid.
    metrics = evaluate_grid_files(gt_path, pred_path, GridSize(4))

    # Then: mode and any-annotation hit, the mean cell misses; each random baseline is independent.
    assert math.isclose(metrics.mean_point_cell_accuracy, 0.0)
    assert math.isclose(metrics.modal_annotation_cell_accuracy, 1.0)
    assert math.isclose(metrics.any_annotation_cell_accuracy, 1.0)
    assert math.isclose(metrics.adjacent_mean_cell_accuracy, 1.0)
    assert math.isclose(metrics.random_mean_point_cell_accuracy, 1.0 / 16.0)
    assert math.isclose(metrics.random_modal_annotation_cell_accuracy, 1.0 / 16.0)
    assert math.isclose(metrics.random_any_annotation_cell_accuracy, 2.0 / 16.0)
    assert math.isclose(metrics.random_adjacent_mean_cell_accuracy, 9.0 / 16.0)


def test_evaluate_grid_files_excludes_invalid_outputs_from_continuous_metrics(tmp_path: Path) -> None:
    # Given: one complete GT and one unparsable grid prediction.
    gt_path = tmp_path / "gt.json"
    pred_path = tmp_path / "pred.jsonl"
    _ = gt_path.write_text(
        json.dumps(
            [
                {
                    "metadata": {
                        "head_bbox": [0.0, 0.0, 0.2, 0.2],
                        "multi_gaze_points": [[0.5, 0.5]],
                    }
                }
            ]
        ),
        encoding="utf-8",
    )
    _ = pred_path.write_text(json.dumps({"predict": "not-json"}) + "\n", encoding="utf-8")

    # When: the evaluator aggregates the prediction.
    metrics = evaluate_grid_files(gt_path, pred_path, GridSize(8))

    # Then: valid_rate reflects the failure and continuous metrics get no arbitrary center fallback.
    assert metrics.valid_rate == 0.0
    assert metrics.continuous_metric_samples == 0
    assert metrics.dist_to_avg is None
    assert metrics.avg_dist is None
    assert metrics.min_dist is None
    assert metrics.ang_err is None


def test_evaluate_grid_files_rejects_short_prediction_file(tmp_path: Path) -> None:
    # Given: two complete GT samples but only one prediction record.
    gt_path = tmp_path / "gt.json"
    pred_path = tmp_path / "pred.jsonl"
    _ = gt_path.write_text(
        json.dumps(
            [
                {
                    "metadata": {
                        "head_bbox": [0.0, 0.0, 0.2, 0.2],
                        "multi_gaze_points": [[0.25, 0.25]],
                    }
                },
                {
                    "metadata": {
                        "head_bbox": [0.4, 0.4, 0.6, 0.6],
                        "multi_gaze_points": [[0.75, 0.75]],
                    }
                },
            ]
        ),
        encoding="utf-8",
    )
    _ = pred_path.write_text(
        json.dumps({"predict": '[{"inout": 1.0, "gaze_cell": {"row": "A", "column": "A"}}]'}) + "\n",
        encoding="utf-8",
    )

    # When: the evaluator reads the incomplete prediction file.
    did_reject = False
    try:
        _ = evaluate_grid_files(gt_path, pred_path, GridSize(2))
    except InvalidEvaluationInputError:
        did_reject = True

    # Then: evaluation fails closed instead of silently scoring a prefix.
    assert did_reject


@pytest.mark.parametrize("grid_size", [2, 4, 8, 10, 16, 32])
def test_evaluate_grid_files_supports_every_configured_resolution(tmp_path: Path, grid_size: int) -> None:
    # Given: one top-left GT and letter-grid prediction shared by every official resolution.
    gt_path = tmp_path / "gt.json"
    pred_path = tmp_path / "pred.jsonl"
    _ = gt_path.write_text(
        json.dumps(
            [
                {
                    "metadata": {
                        "head_bbox": [0.0, 0.0, 0.2, 0.2],
                        "multi_gaze_points": [[0.01, 0.01]],
                    }
                }
            ]
        ),
        encoding="utf-8",
    )
    _ = pred_path.write_text(
        json.dumps({"predict": '[{"gaze_cell": {"row": "A", "column": "A"}}]'}) + "\n",
        encoding="utf-8",
    )

    # When: run the full evaluation entry point with the matching NxN grid.
    metrics = evaluate_grid_files(gt_path, pred_path, GridSize(grid_size))

    # Then: all six official resolutions are accepted and hit the same target.
    assert metrics.grid_size == grid_size
    assert metrics.mean_point_cell_accuracy == 1.0
    assert metrics.modal_annotation_cell_accuracy == 1.0


def test_point_to_cell_rejects_unconfigured_grid_size() -> None:
    # Given: a 3x3 grid that is not part of the official sweep.

    # When / Then: the public API also fails closed, not only the CLI choices.
    with pytest.raises(InvalidEvaluationInputError):
        _ = point_to_cell(Point(x=0.5, y=0.5), GridSize(3))


def test_grid_evaluation_cli_writes_json_summary(tmp_path: Path) -> None:
    # Given: a single complete sample and prediction.
    gt_path = tmp_path / "gt.json"
    pred_path = tmp_path / "pred.jsonl"
    output_path = tmp_path / "metrics.json"
    _ = gt_path.write_text(
        json.dumps(
            [
                {
                    "metadata": {
                        "head_bbox": [0.0, 0.0, 0.2, 0.2],
                        "multi_gaze_points": [[0.25, 0.25]],
                    }
                }
            ]
        ),
        encoding="utf-8",
    )
    _ = pred_path.write_text(
        json.dumps({"predict": '[{"inout": 1.0, "gaze_cell": {"row": "A", "column": "A"}}]'}) + "\n",
        encoding="utf-8",
    )

    # When: the real CLI entry point evaluates the files.
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "evaluation.gazefollow_grid",
            "--gt-json",
            str(gt_path),
            "--pred-json",
            str(pred_path),
            "--grid-size",
            "2",
            "--max-samples",
            "1",
            "--output",
            str(output_path),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    # Then: the process succeeds and produces a machine-readable summary.
    assert completed.returncode == 0, completed.stderr
    assert output_path.stat().st_size > 0
    metrics = TypeAdapter(dict[str, int | float | None]).validate_json(output_path.read_bytes())
    assert set(metrics) == {
        "adjacent_mean_cell_accuracy",
        "ang_err",
        "any_annotation_cell_accuracy",
        "avg_dist",
        "continuous_metric_samples",
        "dist_to_avg",
        "grid_size",
        "invalid_predictions",
        "mean_cell_quantization_ang_err",
        "mean_cell_quantization_avg_dist",
        "mean_cell_quantization_dist_to_avg",
        "mean_cell_quantization_min_dist",
        "mean_point_cell_accuracy",
        "min_dist",
        "modal_annotation_cell_accuracy",
        "num_cells",
        "num_samples",
        "random_adjacent_mean_cell_accuracy",
        "random_any_annotation_cell_accuracy",
        "random_mean_point_cell_accuracy",
        "random_modal_annotation_cell_accuracy",
        "valid_predictions",
        "valid_rate",
    }
    assert len(metrics) == len(GridMetrics.__dataclass_fields__)


def test_grid_evaluation_cli_rejects_unsupported_grid_size(tmp_path: Path) -> None:
    # Given: full CLI arguments but an unsupported grid size.
    output_path = tmp_path / "metrics.json"

    # When: request a 3x3 grid through the real module entry point.
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "evaluation.gazefollow_grid",
            "--gt-json",
            str(tmp_path / "gt.json"),
            "--pred-json",
            str(tmp_path / "pred.jsonl"),
            "--grid-size",
            "3",
            "--output",
            str(output_path),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    # Then: argparse rejects the value before reading any input and writes no metrics file.
    assert completed.returncode == 2
    assert not output_path.exists()
