# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Final, NewType, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter
from typing_extensions import override


GridSize = NewType("GridSize", int)
SUPPORTED_GRID_SIZES: Final = (2, 4, 8, 10, 16, 32)


@dataclass(frozen=True, slots=True)
class InvalidAxisIndexError(Exception):
    index: int

    @override
    def __str__(self) -> str:
        return f"axis index must be non-negative, got {self.index}"


@dataclass(frozen=True, slots=True)
class InvalidEvaluationInputError(Exception):
    detail: str

    @override
    def __str__(self) -> str:
        return self.detail


@dataclass(frozen=True, slots=True)
class Point:
    x: float
    y: float


@dataclass(frozen=True, slots=True)
class GridCell:
    row: int
    column: int


@dataclass(frozen=True, slots=True)
class ParsedGridPrediction:
    cell: GridCell


@dataclass(frozen=True, slots=True)
class ParseFailure:
    reason: str


ParseResult: TypeAlias = ParsedGridPrediction | ParseFailure


@dataclass(frozen=True, slots=True)
class GroundTruthSample:
    points: tuple[Point, ...]
    mean_point: Point
    head_center: Point


@dataclass(frozen=True, slots=True)
class SampleErrors:
    dist_to_avg: float
    avg_dist: float
    min_dist: float
    ang_err: float


@dataclass(frozen=True, slots=True)
class GridMetrics:
    grid_size: int
    num_cells: int
    num_samples: int
    valid_predictions: int
    invalid_predictions: int
    valid_rate: float
    mean_point_cell_accuracy: float
    modal_annotation_cell_accuracy: float
    any_annotation_cell_accuracy: float
    adjacent_mean_cell_accuracy: float
    continuous_metric_samples: int
    dist_to_avg: float | None
    avg_dist: float | None
    min_dist: float | None
    ang_err: float | None
    random_mean_point_cell_accuracy: float
    random_modal_annotation_cell_accuracy: float
    random_any_annotation_cell_accuracy: float
    random_adjacent_mean_cell_accuracy: float
    mean_cell_quantization_dist_to_avg: float
    mean_cell_quantization_avg_dist: float
    mean_cell_quantization_min_dist: float
    mean_cell_quantization_ang_err: float


@dataclass(frozen=True, slots=True)
class EvaluationRequest:
    gt_path: Path
    pred_path: Path
    grid_size: GridSize
    max_samples: int | None


class CellLabelsInput(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    row: str
    column: str


class GridOutputInput(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="ignore")

    gaze_cell: CellLabelsInput


class PredictionRowInput(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)

    predict: str


class GroundTruthMetadataInput(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)

    head_bbox: tuple[float, float, float, float]
    multi_gaze_points: list[tuple[float, float]]


class GroundTruthItemInput(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)

    metadata: GroundTruthMetadataInput


class CliArgs(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)

    gt_json: Path
    pred_json: Path
    grid_size: int
    max_samples: int | None = Field(default=None, gt=0)
    output: Path


GRID_OUTPUTS_ADAPTER: Final = TypeAdapter(list[GridOutputInput])
GROUND_TRUTH_ADAPTER: Final = TypeAdapter(list[GroundTruthItemInput])
