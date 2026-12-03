# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import json
import pickle  # nosec B403
import platform
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Literal, Protocol, Self, TypeAlias

import typer
import yaml
from pydantic import BaseModel, TypeAdapter


REPO_ROOT = Path(__file__).resolve().parents[1]
if __package__ in {None, ""}:
    # Allow running directly as `python evaluation/<script>.py`.
    sys.path.insert(0, str(REPO_ROOT))

core = importlib.import_module("evaluation.mtgs_social_postprocessing")
models = importlib.import_module("evaluation.mtgs_social_postprocessing_models")

TaskName = Literal["lah", "laeo", "coatt"]
JsonScalar = str | int | float | bool | None
JsonValue: TypeAlias = JsonScalar | list["JsonValue"] | dict[str, "JsonValue"]


class TaskFilesView(Protocol):
    """Read-only interface mapping task names to HDF5 paths."""

    def for_task(self, task: TaskName) -> Path:
        """Return the HDF5 file name for a task."""
        ...


class DatasetView(Protocol):
    """Read-only fields of one dataset config."""

    name: str
    pickle_label: str
    annotation_files: TaskFilesView


class InputConfigView(Protocol):
    """Input config fields still needed after path resolution."""

    prediction_pickle: Path
    expected_prediction_sha256: str
    annotation_root: Path
    datasets: tuple[DatasetView, ...]
    tasks: tuple[TaskName, ...]

    def model_copy(self, *, update: Mapping[str, Path]) -> Self:
        """Return an immutable copy with path overrides."""
        ...


class OutputConfigView(Protocol):
    """The two output path fields."""

    metrics_json: Path
    selection_manifest_json: Path

    def model_copy(self, *, update: Mapping[str, Path]) -> Self:
        """Return an immutable copy with path overrides."""
        ...


class ExperimentView(Protocol):
    """Experiment identity and determinism fields."""

    name: str
    split: str
    deterministic: bool


class SelectionView(Protocol):
    """Selection key and temporal-prefix offset fields."""

    strict_key: tuple[str, str]
    allowed_temporal_prefix_offsets: tuple[int, int]


class PostprocessingView(Protocol):
    """Label source fields."""

    labels_source: str
    coatt_threshold_selection: str
    coatt_threshold_comparison: str
    coatt_threshold_tie_break: str


class EvaluationConfigView(Protocol):
    """Full config interface needed by the CLI."""

    experiment: ExperimentView
    input: InputConfigView
    selection: SelectionView
    postprocessing: PostprocessingView
    output: OutputConfigView

    def model_copy(self, *, update: Mapping[str, InputConfigView | OutputConfigView]) -> Self:
        """Return an immutable copy with nested config overrides."""
        ...

    def model_dump(self, *, mode: Literal["json"]) -> Mapping[str, JsonValue]:
        """Return a printable JSON-compatible config."""
        ...


class PredictionFrameView(Protocol):
    """Prediction frame fields needed for the manifest."""

    record_index: int
    dataset: str
    path: str


def _resolve(path: Path) -> Path:
    """Resolve a repo-relative path to an absolute path."""
    return path if path.is_absolute() else REPO_ROOT / path


def _load_config(path: Path) -> EvaluationConfigView:
    """Load the YAML, rejecting unknown or invalid fields."""
    return models.EvaluationConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def _effective_config(config: EvaluationConfigView) -> EvaluationConfigView:
    """Apply path defaults and build the final config printed at startup."""
    input_config = config.input.model_copy(
        update={
            "prediction_pickle": _resolve(config.input.prediction_pickle),
            "annotation_root": _resolve(config.input.annotation_root),
        }
    )
    output_config = config.output.model_copy(
        update={
            "metrics_json": _resolve(config.output.metrics_json),
            "selection_manifest_json": _resolve(config.output.selection_manifest_json),
        }
    )
    return config.model_copy(update={"input": input_config, "output": output_config})


def _uniform(values: list[str], record_index: int, field: str) -> str:
    """Check that dataset/path metadata inside a temporal record is consistent."""
    if not values or len(set(values)) != 1:
        raise core.PostprocessingDataError("non_uniform_record_metadata", f"record={record_index}, field={field}")
    return values[0]


def _load_frames(path: Path) -> tuple[PredictionFrameView, ...]:
    """Parse the pickle, keeping the original record index."""
    with path.open("rb") as handle:
        # Local MTGS prediction file.
        rows = TypeAdapter(tuple[models.RawPrediction, ...]).validate_python(pickle.load(handle))  # nosec B301
    return tuple(
        core.PredictionFrame(
            record_index=index,
            dataset=_uniform(row.dataset, index, "dataset"),
            path=_uniform(row.path, index, "path"),
            head_bbox=row.head_bbox,
            gp_pred=row.gp_pred,
            inout_gt=row.inout_gt,
            lah_gt=row.lah_gt,
            laeo_gt=row.laeo_gt,
            coatt_gt=row.coatt_gt,
        )
        for index, row in enumerate(rows)
    )


def _sha256(path: Path) -> str:
    """Compute the input file SHA-256 by streaming, without copying large pickles."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run(config_path: Path) -> None:
    """Run config-driven selection and postprocessing, and write the two JSON outputs."""
    config = _effective_config(_load_config(config_path))
    print("=== Effective configuration ===")
    print(yaml.safe_dump(config.model_dump(mode="json"), allow_unicode=True, sort_keys=False).rstrip())
    prediction_hash = _sha256(config.input.prediction_pickle)
    if prediction_hash != config.input.expected_prediction_sha256:
        raise core.PostprocessingDataError(
            "prediction_sha256_mismatch",
            f"expected={config.input.expected_prediction_sha256}, actual={prediction_hash}",
        )
    frames = _load_frames(config.input.prediction_pickle)
    results: dict[str, dict[str, BaseModel]] = {}
    manifest_datasets: dict[str, dict[str, BaseModel]] = {}
    hdf5_hashes: dict[str, dict[str, str]] = {}
    offsets = frozenset(config.selection.allowed_temporal_prefix_offsets)
    for dataset in config.input.datasets:
        dataset_results: dict[str, BaseModel] = {}
        dataset_manifest: dict[str, BaseModel] = {}
        dataset_hashes: dict[str, str] = {}
        for task_name in config.input.tasks:
            task = core.Task(task_name)
            annotation_path = config.input.annotation_root / dataset.annotation_files.for_task(task_name)
            target_paths = core.read_annotation_paths(annotation_path)
            selection = core.select_frames(frames, core.SelectionRequest(dataset.pickle_label, target_paths, offsets))
            metrics = core.evaluate_task(task, tuple(item.frame for item in selection.matched))
            dataset_results[task.value] = models.MetricResult(
                target_frames=selection.target_count,
                selected_frames=len(selection.matched),
                missing_frames=len(selection.missing),
                coverage=selection.coverage,
                effective_samples=metrics.sample_count,
                precision=metrics.precision,
                recall=metrics.recall,
                f1=metrics.f1,
                optimal_threshold=metrics.optimal_threshold,
                ap=metrics.average_precision,
            )
            dataset_manifest[task.value] = models.ManifestTask(
                dataset_label=dataset.pickle_label,
                annotation_path=str(annotation_path),
                target_frames=selection.target_count,
                matched=tuple(
                    models.ManifestMatch(path=item.frame.path, pickle_record_index=item.frame.record_index)
                    for item in selection.matched
                ),
                missing=tuple(
                    models.ManifestMissing(path=item.path, offset=item.frame_offset, reason=item.reason)
                    for item in selection.missing
                ),
            )
            dataset_hashes[task.value] = _sha256(annotation_path)
            print(
                f"{dataset.name}/{task.value}: selected={len(selection.matched)}/{selection.target_count}, "
                f"samples={metrics.sample_count}, P={metrics.precision}, R={metrics.recall}, F1={metrics.f1}, "
                f"threshold={metrics.optimal_threshold}, AP={metrics.average_precision:.12f}"
            )
        results[dataset.name] = dataset_results
        manifest_datasets[dataset.name] = dataset_manifest
        hdf5_hashes[dataset.name] = dataset_hashes
    metrics_artifact = models.MetricsArtifact(
        experiment=config.experiment.name,
        split=config.experiment.split,
        provenance=models.Provenance(
            prediction_pickle=str(config.input.prediction_pickle),
            prediction_pickle_sha256=prediction_hash,
            hdf5_sha256=hdf5_hashes,
        ),
        dependencies=models.DependencyVersions(
            python=platform.python_version(),
            numpy=importlib.metadata.version("numpy"),
            scikit_learn=importlib.metadata.version("scikit-learn"),
            tables=importlib.metadata.version("tables"),
            pyyaml=importlib.metadata.version("PyYAML"),
        ),
        reproducibility=models.Reproducibility(
            deterministic=config.experiment.deterministic,
            random_process=False,
            seed_required=False,
            selection_key=config.selection.strict_key,
            allowed_temporal_prefix_offsets=config.selection.allowed_temporal_prefix_offsets,
            labels_source=config.postprocessing.labels_source,
            coatt_threshold_selection=config.postprocessing.coatt_threshold_selection,
            coatt_threshold_comparison=config.postprocessing.coatt_threshold_comparison,
            coatt_threshold_tie_break=config.postprocessing.coatt_threshold_tie_break,
        ),
        results=results,
    )
    manifest_artifact = models.ManifestArtifact(
        experiment=config.experiment.name,
        selection_key=config.selection.strict_key,
        allowed_temporal_prefix_offsets=config.selection.allowed_temporal_prefix_offsets,
        datasets=manifest_datasets,
    )
    for path, artifact in (
        (config.output.metrics_json, metrics_artifact),
        (config.output.selection_manifest_json, manifest_artifact),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(artifact.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )


app = typer.Typer(add_completion=False, pretty_exceptions_show_locals=False)


@app.command()
def main(config_path: Annotated[Path, typer.Argument(help="Path to the full evaluation YAML config")]) -> None:
    """Run VAT / ChildPlay temporal baseline postprocessing."""
    run(config_path)


if __name__ == "__main__":
    app()
