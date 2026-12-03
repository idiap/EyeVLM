# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import assert_never

from pydantic import ValidationError

from .gazefollow_grid_metrics import adjacent_cell_count, mean_errors, modal_cells, sample_errors
from .gazefollow_grid_models import (
    GRID_OUTPUTS_ADAPTER as GRID_OUTPUTS_ADAPTER,
)
from .gazefollow_grid_models import (
    GROUND_TRUTH_ADAPTER as GROUND_TRUTH_ADAPTER,
)
from .gazefollow_grid_models import (
    SUPPORTED_GRID_SIZES as SUPPORTED_GRID_SIZES,
)
from .gazefollow_grid_models import (
    CliArgs as CliArgs,
)
from .gazefollow_grid_models import (
    EvaluationRequest as EvaluationRequest,
)
from .gazefollow_grid_models import (
    GridCell as GridCell,
)
from .gazefollow_grid_models import (
    GridMetrics as GridMetrics,
)
from .gazefollow_grid_models import (
    GridSize as GridSize,
)
from .gazefollow_grid_models import (
    GroundTruthSample as GroundTruthSample,
)
from .gazefollow_grid_models import (
    InvalidAxisIndexError as InvalidAxisIndexError,
)
from .gazefollow_grid_models import (
    InvalidEvaluationInputError as InvalidEvaluationInputError,
)
from .gazefollow_grid_models import (
    ParsedGridPrediction as ParsedGridPrediction,
)
from .gazefollow_grid_models import (
    ParseFailure as ParseFailure,
)
from .gazefollow_grid_models import (
    ParseResult as ParseResult,
)
from .gazefollow_grid_models import (
    Point as Point,
)
from .gazefollow_grid_models import (
    PredictionRowInput as PredictionRowInput,
)
from .gazefollow_grid_models import (
    SampleErrors as SampleErrors,
)


def axis_label(index: int) -> str:
    if index < 0:
        raise InvalidAxisIndexError(index=index)
    value = index + 1
    characters: list[str] = []
    while value > 0:
        value, remainder = divmod(value - 1, 26)
        characters.append(chr(ord("A") + remainder))
    return "".join(reversed(characters))


def _grid_size_value(grid_size: GridSize) -> int:
    size = int(grid_size)
    if size not in SUPPORTED_GRID_SIZES:
        raise InvalidEvaluationInputError(detail=f"unsupported grid size: {size}")
    return size


def axis_index(label: str, grid_size: GridSize) -> int | None:
    normalized = label.strip().upper()
    if not normalized or not normalized.isascii() or not normalized.isalpha():
        return None
    value = 0
    for character in normalized:
        value = value * 26 + ord(character) - ord("A") + 1
    index = value - 1
    return index if index < _grid_size_value(grid_size) else None


def point_to_cell(point: Point, grid_size: GridSize) -> GridCell:
    size = _grid_size_value(grid_size)
    column = min(size - 1, max(0, math.floor(point.x * size)))
    row = min(size - 1, max(0, math.floor(point.y * size)))
    return GridCell(row=row, column=column)


def cell_center(cell: GridCell, grid_size: GridSize) -> Point:
    size = _grid_size_value(grid_size)
    return Point(x=(cell.column + 0.5) / size, y=(cell.row + 0.5) / size)


def parse_grid_prediction(text: str, grid_size: GridSize) -> ParseResult:
    start = text.find("[")
    end = text.rfind("]")
    if start < 0 or end < start:
        return ParseFailure(reason="missing JSON array")
    try:
        outputs = GRID_OUTPUTS_ADAPTER.validate_json(text[start : end + 1])
    except ValidationError as error:
        return ParseFailure(reason=str(error))
    if len(outputs) != 1:
        return ParseFailure(reason=f"expected one output item, got {len(outputs)}")
    output = outputs[0]
    row = axis_index(output.gaze_cell.row, grid_size)
    column = axis_index(output.gaze_cell.column, grid_size)
    if row is None or column is None:
        return ParseFailure(reason="row and column must be valid alphabetic labels")
    return ParsedGridPrediction(cell=GridCell(row=row, column=column))


def _load_ground_truth(path: Path) -> list[GroundTruthSample]:
    items = GROUND_TRUTH_ADAPTER.validate_json(path.read_bytes())
    samples: list[GroundTruthSample] = []
    for item in items:
        points = tuple(Point(x=x, y=y) for x, y in item.metadata.multi_gaze_points if (x, y) != (-1.0, -1.0))
        if not points:
            raise InvalidEvaluationInputError(detail="ground-truth sample has no valid gaze points")
        mean_point = Point(
            x=sum(point.x for point in points) / len(points),
            y=sum(point.y for point in points) / len(points),
        )
        x1, y1, x2, y2 = item.metadata.head_bbox
        samples.append(
            GroundTruthSample(
                points=points,
                mean_point=mean_point,
                head_center=Point(x=(x1 + x2) / 2.0, y=(y1 + y2) / 2.0),
            )
        )
    return samples


def _load_predictions(path: Path, grid_size: GridSize) -> list[ParseResult]:
    predictions: list[ParseResult] = []
    with path.open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            try:
                row = PredictionRowInput.model_validate_json(line)
            except ValidationError as error:
                predictions.append(ParseFailure(reason=str(error)))
                continue
            predictions.append(parse_grid_prediction(row.predict, grid_size))
    return predictions


def evaluate_grid_files(gt_path: Path, pred_path: Path, grid_size: GridSize) -> GridMetrics:
    return _evaluate_grid_files(
        EvaluationRequest(gt_path=gt_path, pred_path=pred_path, grid_size=grid_size, max_samples=None)
    )


def _evaluate_grid_files(request: EvaluationRequest) -> GridMetrics:
    size = _grid_size_value(request.grid_size)
    samples = _load_ground_truth(request.gt_path)
    if request.max_samples is not None:
        samples = samples[: request.max_samples]
    predictions = _load_predictions(request.pred_path, request.grid_size)
    if not predictions:
        raise InvalidEvaluationInputError(detail="prediction file contains no samples")
    if len(predictions) != len(samples):
        raise InvalidEvaluationInputError(
            detail=f"prediction count {len(predictions)} does not match expected sample count {len(samples)}"
        )
    mean_hits = modal_hits = any_hits = adjacent_hits = valid = 0
    errors: list[SampleErrors] = []
    quantization_errors: list[SampleErrors] = []
    random_modal_total = random_any_total = random_adjacent_total = 0.0
    num_cells = size**2
    for sample, prediction in zip(samples, predictions, strict=True):
        mean_cell = point_to_cell(sample.mean_point, request.grid_size)
        annotation_cells = tuple(point_to_cell(point, request.grid_size) for point in sample.points)
        unique_annotation_cells = frozenset(annotation_cells)
        modal_annotation_cells = modal_cells(annotation_cells)
        quantization_errors.append(sample_errors(cell_center(mean_cell, request.grid_size), sample))
        random_modal_total += len(modal_annotation_cells) / num_cells
        random_any_total += len(unique_annotation_cells) / num_cells
        random_adjacent_total += adjacent_cell_count(mean_cell, request.grid_size) / num_cells
        match prediction:
            case ParsedGridPrediction(cell=cell):
                valid += 1
                mean_hits += cell == mean_cell
                modal_hits += cell in modal_annotation_cells
                any_hits += cell in unique_annotation_cells
                adjacent_hits += max(abs(cell.row - mean_cell.row), abs(cell.column - mean_cell.column)) <= 1
                errors.append(sample_errors(cell_center(cell, request.grid_size), sample))
            case ParseFailure():
                pass
            case _:
                assert_never(prediction)
    count = len(samples)
    averaged_errors = mean_errors(errors)
    quantization_average = mean_errors(quantization_errors)
    if quantization_average is None:
        raise InvalidEvaluationInputError(detail="ground-truth file contains no samples")
    return GridMetrics(
        grid_size=size,
        num_cells=num_cells,
        num_samples=count,
        valid_predictions=valid,
        invalid_predictions=count - valid,
        valid_rate=valid / count,
        mean_point_cell_accuracy=mean_hits / count,
        modal_annotation_cell_accuracy=modal_hits / count,
        any_annotation_cell_accuracy=any_hits / count,
        adjacent_mean_cell_accuracy=adjacent_hits / count,
        continuous_metric_samples=valid,
        dist_to_avg=None if averaged_errors is None else averaged_errors.dist_to_avg,
        avg_dist=None if averaged_errors is None else averaged_errors.avg_dist,
        min_dist=None if averaged_errors is None else averaged_errors.min_dist,
        ang_err=None if averaged_errors is None else averaged_errors.ang_err,
        random_mean_point_cell_accuracy=1.0 / num_cells,
        random_modal_annotation_cell_accuracy=random_modal_total / count,
        random_any_annotation_cell_accuracy=random_any_total / count,
        random_adjacent_mean_cell_accuracy=random_adjacent_total / count,
        mean_cell_quantization_dist_to_avg=quantization_average.dist_to_avg,
        mean_cell_quantization_avg_dist=quantization_average.avg_dist,
        mean_cell_quantization_min_dist=quantization_average.min_dist,
        mean_cell_quantization_ang_err=quantization_average.ang_err,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    _ = parser.add_argument("--gt-json", type=Path, required=True)
    _ = parser.add_argument("--pred-json", type=Path, required=True)
    _ = parser.add_argument("--grid-size", type=int, choices=SUPPORTED_GRID_SIZES, required=True)
    _ = parser.add_argument("--max-samples", type=int)
    _ = parser.add_argument("--output", type=Path, required=True)
    args = CliArgs.model_validate(vars(parser.parse_args()))
    config = {
        "gt_json": str(args.gt_json),
        "pred_json": str(args.pred_json),
        "grid_size": args.grid_size,
        "max_samples": args.max_samples,
        "output": str(args.output),
    }
    print(json.dumps({"effective_config": config}, indent=2))
    metrics = _evaluate_grid_files(
        EvaluationRequest(
            gt_path=args.gt_json,
            pred_path=args.pred_json,
            grid_size=GridSize(args.grid_size),
            max_samples=args.max_samples,
        )
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _ = args.output.write_text(json.dumps(asdict(metrics), indent=2) + "\n", encoding="utf-8")
    print(json.dumps(asdict(metrics), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
