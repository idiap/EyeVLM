# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

from __future__ import annotations

import importlib
import math
import re
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from itertools import permutations
from pathlib import Path, PurePosixPath
from typing import Final, Protocol, assert_never

import numpy as np
from numpy.typing import NDArray


Array = NDArray[np.generic]
TEMPORAL_PREFIX_REASON: Final = "temporal_prefix_before_first_prediction"
_FRAME_NUMBER_PATTERN: Final = re.compile(r"(\d+)$")


class _BinaryOperatingPointView(Protocol):
    """Read-only interface of the best-F1 operating point."""

    precision: float
    recall: float
    f1: float
    threshold: float


_metrics = importlib.import_module("evaluation.mtgs_social_postprocessing_metrics")
average_precision: Callable[[tuple[int, ...], tuple[float, ...]], float] = _metrics.average_precision
best_f1_operating_point: Callable[[tuple[int, ...], tuple[float, ...]], _BinaryOperatingPointView] = (
    _metrics.best_f1_operating_point
)


class Task(StrEnum):
    """The three tasks evaluated for the MTGS temporal baseline."""

    LAH = "lah"
    LAEO = "laeo"
    COATT = "coatt"


class PostprocessingDataError(Exception):
    """Raised when input format, selection uniqueness or temporal boundary violates the contract."""

    code: str
    detail: str

    def __init__(self, code: str, detail: str) -> None:
        """Store a machine-readable error code and user-facing details."""
        super().__init__(code, detail)
        self.code = code
        self.detail = detail

    def __str__(self) -> str:
        """Return a structured error message for CLI logs."""
        return f"{self.code}: {self.detail}"


@dataclass(frozen=True, slots=True)
class PredictionFrame:
    """Fields of one pickle record used by postprocessing."""

    record_index: int
    dataset: str
    path: str
    head_bbox: Array
    gp_pred: Array
    inout_gt: Array
    lah_gt: Array
    laeo_gt: Array
    coatt_gt: Array


@dataclass(frozen=True, slots=True)
class PairOutputs:
    """Per-person or per-pair labels and prediction scores."""

    labels: tuple[int, ...]
    scores: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class TaskMetrics:
    """Postprocessing metrics and optional operating point for one dataset/task."""

    sample_count: int
    average_precision: float
    precision: float | None
    recall: float | None
    f1: float | None
    optimal_threshold: float | None


@dataclass(frozen=True, slots=True)
class MatchedFrame:
    """Matched raw records, shared by evaluation and the manifest."""

    frame: PredictionFrame


@dataclass(frozen=True, slots=True)
class MissingFrame:
    """A verified clip temporal-prefix gap."""

    path: str
    frame_offset: int
    reason: str = TEMPORAL_PREFIX_REASON


@dataclass(frozen=True, slots=True)
class SelectionRequest:
    """A strict dataset + path selection request."""

    dataset: str
    target_paths: tuple[str, ...]
    allowed_prefix_offsets: frozenset[int]


@dataclass(frozen=True, slots=True)
class SelectionResult:
    """Selection matches and valid missing frames (not filled in)."""

    target_count: int
    matched: tuple[MatchedFrame, ...]
    missing: tuple[MissingFrame, ...]

    @property
    def coverage(self) -> float:
        """Return the fraction of HDF5 target frames that were matched."""
        return len(self.matched) / self.target_count if self.target_count else 0.0


def read_hdf5_paths(path: Path) -> tuple[str, ...]:
    """Read only the path column from a fixed-format HDF5."""
    import tables

    paths: tuple[str, ...] = ()
    with tables.open_file(str(path), mode="r") as handle:
        columns = tuple(
            item.decode() if isinstance(item, bytes) else str(item) for item in handle.root.data.axis0.read()
        )
        if "path" not in columns:
            raise PostprocessingDataError("missing_hdf5_path_column", str(path))
        values = handle.root.data.block0_values[0]
        path_index = columns.index("path")
        paths = tuple(
            value.decode() if isinstance(value, bytes) else str(value) for value in values[:, path_index].tolist()
        )
    if len(paths) != len(set(paths)):
        raise PostprocessingDataError("duplicate_hdf5_path", str(path))
    return paths


def read_parquet_paths(path: Path) -> tuple[str, ...]:
    """Read only the path column from a Balanced-Subset Parquet table (EyeVLM-Data)."""
    import pyarrow.parquet as pq

    if "path" not in pq.read_schema(str(path)).names:
        raise PostprocessingDataError("missing_hdf5_path_column", str(path))
    paths = tuple(str(value) for value in pq.read_table(str(path), columns=["path"]).column("path").to_pylist())
    if len(paths) != len(set(paths)):
        raise PostprocessingDataError("duplicate_hdf5_path", str(path))
    return paths


def read_annotation_paths(path: Path) -> tuple[str, ...]:
    """Read the frame paths of a balanced-subset file: ``.parquet`` (released) or the sampled ``.h5``."""
    return read_parquet_paths(path) if Path(path).suffix == ".parquet" else read_hdf5_paths(path)


def select_frames(frames: Sequence[PredictionFrame], request: SelectionRequest) -> SelectionResult:
    """Select by the unique dataset + path key and check every gap is a valid temporal prefix."""
    by_path: defaultdict[str, list[PredictionFrame]] = defaultdict(list)
    for frame in frames:
        if frame.dataset == request.dataset:
            by_path[frame.path].append(frame)
    if len(request.target_paths) != len(set(request.target_paths)):
        raise PostprocessingDataError("duplicate_target_path", request.dataset)

    matched: list[MatchedFrame] = []
    missing: list[MissingFrame] = []
    for target_path in request.target_paths:
        candidates = by_path.get(target_path, [])
        if len(candidates) > 1:
            raise PostprocessingDataError("duplicate_prediction_key", f"duplicate {request.dataset} + {target_path}")
        if candidates:
            matched.append(MatchedFrame(candidates[0]))
            continue
        missing.append(_classify_missing(target_path, tuple(by_path), request.allowed_prefix_offsets))
    return SelectionResult(len(request.target_paths), tuple(matched), tuple(missing))


def _classify_missing(path: str, available_paths: tuple[str, ...], allowed_offsets: frozenset[int]) -> MissingFrame:
    """Resolve a missing path to its frame offset before the clip's first prediction."""
    clip = PurePosixPath(path).parent
    clip_paths = tuple(candidate for candidate in available_paths if PurePosixPath(candidate).parent == clip)
    if not clip_paths:
        raise PostprocessingDataError("missing_clip_predictions", path)
    first_path = min(clip_paths, key=_frame_number)
    offset = _frame_number(first_path) - _frame_number(path)
    if offset not in allowed_offsets:
        raise PostprocessingDataError("invalid_temporal_prefix_offset", f"{path}: offset={offset}")
    return MissingFrame(path=path, frame_offset=offset)


def _frame_number(path: str) -> int:
    """Extract the frame number from the end of a VAT or ChildPlay file name."""
    matched = _FRAME_NUMBER_PATTERN.search(PurePosixPath(path).stem)
    if matched is None:
        raise PostprocessingDataError("unparseable_frame_number", path)
    return int(matched.group(1))


def _squeeze_batch(array: Array) -> Array:
    """Apply MTGS's squeeze(0) on arrays whose first dim is 1."""
    return np.squeeze(array, axis=0) if array.ndim > 0 and array.shape[0] == 1 else array


def _is_inside(head_bbox: Array, gaze_point: Array) -> bool:
    """Check whether gaze falls in a bbox using four strict inequalities, as in MTGS."""
    return bool(
        gaze_point[0] > head_bbox[0]
        and gaze_point[0] < head_bbox[2]
        and gaze_point[1] > head_bbox[1]
        and gaze_point[1] < head_bbox[3]
    )


def process_laeo(frame: PredictionFrame) -> PairOutputs:
    """MTGS LAEO handling of ordered pairs, dummies and gt=-1."""
    boxes, gazes, labels = map(_squeeze_batch, (frame.head_bbox, frame.gp_pred, frame.laeo_gt))
    output_labels: list[int] = []
    predictions: list[float] = []
    for pair_index, (first, second) in enumerate(permutations(range(boxes.shape[0]), 2)):
        label = int(labels[pair_index])
        if first == 0 or second == 0 or label == -1:
            continue
        prediction = _is_inside(boxes[first], gazes[second]) and _is_inside(boxes[second], gazes[first])
        output_labels.append(label)
        predictions.append(float(prediction))
    return PairOutputs(tuple(output_labels), tuple(predictions))


def process_lah(frame: PredictionFrame) -> PairOutputs:
    """MTGS LAH per-person and first-positive-target logic."""
    boxes, gazes, inout, labels = map(_squeeze_batch, (frame.head_bbox, frame.gp_pred, frame.inout_gt, frame.lah_gt))
    pairs = tuple(permutations(range(boxes.shape[0]), 2))
    output_labels: list[int] = []
    predictions: list[float] = []
    for person in range(1, boxes.shape[0]):
        if inout[person] != 1:
            continue
        valid = tuple(index for index, pair in enumerate(pairs) if pair[1] == person and pair[0] != 0)
        positives = tuple(index for index in valid if labels[index] == 1)
        label = -1
        prediction = False
        if valid:
            label = int(bool(positives))
            if positives:
                prediction = _is_inside(boxes[pairs[positives[0]][0]], gazes[person])
            else:
                prediction = any(_is_inside(box, gazes[person]) for index, box in enumerate(boxes) if index != person)
        output_labels.append(label)
        predictions.append(float(prediction))
    return PairOutputs(tuple(output_labels), tuple(predictions))


def process_coatt(frame: PredictionFrame) -> PairOutputs:
    """MTGS CoAtt normalized gaze-point distance score."""
    boxes, gazes, labels = map(_squeeze_batch, (frame.head_bbox, frame.gp_pred, frame.coatt_gt))
    output_labels: list[int] = []
    predictions: list[float] = []
    normalization = math.sqrt(2.0)
    for pair_index, (first, second) in enumerate(permutations(range(boxes.shape[0]), 2)):
        label = int(labels[pair_index])
        if first == 0 or second == 0 or label == -1:
            continue
        distance = float(np.linalg.norm(gazes[first] - gazes[second]))
        output_labels.append(label)
        predictions.append((normalization - distance) / normalization)
    return PairOutputs(tuple(output_labels), tuple(predictions))


def evaluate_task(task: Task, frames: Sequence[PredictionFrame]) -> TaskMetrics:
    """Aggregate frame-level outputs and compute task metrics, with a stable result for empty input."""
    processor: Callable[[PredictionFrame], PairOutputs]
    match task:
        case Task.LAH:
            processor = process_lah
        case Task.LAEO:
            processor = process_laeo
        case Task.COATT:
            processor = process_coatt
        case unreachable:
            assert_never(unreachable)
    outputs = tuple(processor(frame) for frame in frames)
    labels = tuple(label for output in outputs for label in output.labels if label != -1)
    scores = tuple(
        score for output in outputs for label, score in zip(output.labels, output.scores, strict=True) if label != -1
    )
    if not labels:
        binary = None if task is Task.COATT else 0.0
        return TaskMetrics(0, 0.0, binary, binary, binary, None)
    ap = average_precision(labels, scores)
    if task is Task.COATT:
        operating_point = best_f1_operating_point(labels, scores)
        return TaskMetrics(
            len(labels),
            ap,
            operating_point.precision,
            operating_point.recall,
            operating_point.f1,
            operating_point.threshold,
        )
    true_positives = sum(label == 1 and score == 1.0 for label, score in zip(labels, scores, strict=True))
    predicted_positives = sum(score == 1.0 for score in scores)
    actual_positives = sum(labels)
    precision = true_positives / predicted_positives if predicted_positives else 0.0
    recall = true_positives / actual_positives if actual_positives else 0.0
    f1 = 0.0 if precision + recall == 0.0 else 2.0 * precision * recall / (precision + recall)
    return TaskMetrics(len(labels), ap, precision, recall, f1, None)
