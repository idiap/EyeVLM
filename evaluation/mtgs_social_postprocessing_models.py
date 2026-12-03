# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

from __future__ import annotations

from pathlib import Path
from typing import Literal, assert_never

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict


TaskName = Literal["lah", "laeo", "coatt"]


class FrozenModel(BaseModel):
    """Immutable base model that rejects extra fields, for configs and JSON outputs."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)


class ExperimentConfig(FrozenModel):
    """Experiment identity and determinism constraints."""

    name: str
    split: Literal["test"]
    deterministic: Literal[True]


class TaskFiles(FrozenModel):
    """HDF5 files for the three tasks of one dataset."""

    lah: Path
    laeo: Path
    coatt: Path

    def for_task(self, task: TaskName) -> Path:
        """Return the HDF5 file name for a task."""
        match task:
            case "lah":
                return self.lah
            case "laeo":
                return self.laeo
            case "coatt":
                return self.coatt
            case unreachable:
                assert_never(unreachable)


class DatasetInput(FrozenModel):
    """Report name, pickle label and task-to-annotation-file mapping (.parquet or .h5)."""

    name: str
    pickle_label: str
    annotation_files: TaskFiles


class InputConfig(FrozenModel):
    """The single pickle and the balanced-subset test files (annotation_root: their directory)."""

    prediction_pickle: Path
    expected_prediction_sha256: str
    annotation_root: Path
    datasets: tuple[DatasetInput, ...]
    tasks: tuple[TaskName, ...]


class SelectionConfig(FrozenModel):
    """Fixed dataset + path unique key and allowed prefix gaps."""

    strict_key: tuple[Literal["dataset"], Literal["path"]]
    missing_policy: Literal["temporal_prefix_only"]
    allowed_temporal_prefix_offsets: tuple[Literal[3], Literal[6]]


class PostprocessingConfig(FrozenModel):
    """Fixed MTGS post-processing semantics and CoAtt operating point rule."""

    labels_source: Literal["prediction_pickle"]
    dummy_person_index: Literal[0]
    bbox_boundary: Literal["strict"]
    coatt_score: Literal["(sqrt(2)-distance)/sqrt(2)"]
    coatt_threshold_selection: Literal["maximize_f1_on_evaluation_split"]
    coatt_threshold_comparison: Literal["score_greater_than_or_equal"]
    coatt_threshold_tie_break: Literal["lowest_threshold"]


class OutputConfig(FrozenModel):
    """Paths of the two JSON outputs."""

    metrics_json: Path
    selection_manifest_json: Path


class EvaluationConfig(FrozenModel):
    """Full experiment config after CLI merging."""

    experiment: ExperimentConfig
    input: InputConfig
    selection: SelectionConfig
    postprocessing: PostprocessingConfig
    output: OutputConfig


class RawPrediction(FrozenModel):
    """Parse the fields needed for evaluation from an untrusted pickle record."""

    model_config = ConfigDict(frozen=True, extra="ignore", arbitrary_types_allowed=True)
    dataset: list[str]
    path: list[str]
    head_bbox: NDArray[np.generic]
    gp_pred: NDArray[np.generic]
    inout_gt: NDArray[np.generic]
    lah_gt: NDArray[np.generic]
    laeo_gt: NDArray[np.generic]
    coatt_gt: NDArray[np.generic]


class MetricResult(FrozenModel):
    """Coverage, sample counts and metrics for one dataset/task."""

    target_frames: int
    selected_frames: int
    missing_frames: int
    coverage: float
    effective_samples: int
    precision: float | None
    recall: float | None
    f1: float | None
    optimal_threshold: float | None
    ap: float


class ManifestMatch(FrozenModel):
    """Pickle record index of a matched path."""

    path: str
    pickle_record_index: int


class ManifestMissing(FrozenModel):
    """Temporal-prefix attribution of a missing (not filled) path."""

    path: str
    offset: int
    reason: str


class ManifestTask(FrozenModel):
    """Full selection list for one dataset/task."""

    dataset_label: str
    annotation_path: str
    target_frames: int
    matched: tuple[ManifestMatch, ...]
    missing: tuple[ManifestMissing, ...]


class Provenance(FrozenModel):
    """All input locations and their SHA-256."""

    prediction_pickle: str
    prediction_pickle_sha256: str
    hdf5_sha256: dict[str, dict[str, str]]


class DependencyVersions(FrozenModel):
    """Dependency versions needed to reproduce this run."""

    python: str
    numpy: str
    scikit_learn: str
    tables: str
    pyyaml: str


class Reproducibility(FrozenModel):
    """Records the no-randomness, selection and label-source contract."""

    deterministic: bool
    random_process: bool
    seed_required: bool
    selection_key: tuple[str, str]
    allowed_temporal_prefix_offsets: tuple[int, int]
    labels_source: str
    coatt_threshold_selection: str
    coatt_threshold_comparison: str
    coatt_threshold_tie_break: str


class MetricsArtifact(FrozenModel):
    """Top-level schema of metrics.json."""

    experiment: str
    split: str
    provenance: Provenance
    dependencies: DependencyVersions
    reproducibility: Reproducibility
    results: dict[str, dict[str, MetricResult]]


class ManifestArtifact(FrozenModel):
    """Top-level schema of selection_manifest.json."""

    experiment: str
    selection_key: tuple[str, str]
    allowed_temporal_prefix_offsets: tuple[int, int]
    datasets: dict[str, dict[str, ManifestTask]]
