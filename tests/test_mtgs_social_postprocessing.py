# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

from __future__ import annotations

import importlib
import math
from pathlib import Path
from typing import Protocol

import numpy as np
import pytest
import tables


postprocessing = importlib.import_module("evaluation.mtgs_social_postprocessing")


class FrameView(Protocol):
    """Prediction frame fields needed by test assertions."""

    record_index: int
    dataset: str
    path: str


def _frame(
    path: str,
    *,
    dataset: str = "childplay",
    record_index: int = 0,
    head_bbox: np.ndarray | None = None,
    gp_pred: np.ndarray | None = None,
    inout_gt: np.ndarray | None = None,
    lah_gt: np.ndarray | None = None,
    laeo_gt: np.ndarray | None = None,
    coatt_gt: np.ndarray | None = None,
) -> FrameView:
    """Build a test prediction frame with only the fields postprocessing needs."""
    boxes = np.asarray([[0.0, 0.0, 0.1, 0.1]]) if head_bbox is None else head_bbox
    people = boxes.shape[-2]
    pair_count = people * (people - 1)
    return postprocessing.PredictionFrame(
        record_index=record_index,
        dataset=dataset,
        path=path,
        head_bbox=boxes,
        gp_pred=np.zeros((people, 2)) if gp_pred is None else gp_pred,
        inout_gt=np.zeros(people) if inout_gt is None else inout_gt,
        lah_gt=np.full(pair_count, -1) if lah_gt is None else lah_gt,
        laeo_gt=np.full(pair_count, -1) if laeo_gt is None else laeo_gt,
        coatt_gt=np.full(pair_count, -1) if coatt_gt is None else coatt_gt,
    )


def _write_fixed_hdf(path: Path, frame_paths: tuple[str, ...]) -> None:
    """Write a minimal fixed-format HDF5 with the key layout of the sampled subset files."""
    values = np.asarray([[[frame_path.encode(), b"unused"] for frame_path in frame_paths]], dtype="S128")
    with tables.open_file(str(path), mode="w") as handle:
        group = handle.create_group("/", "data")
        handle.create_array(group, "axis0", np.asarray([b"path", b"head_bboxes"]))
        handle.create_array(group, "block0_values", values)


def test_read_hdf5_paths_reads_path_column_without_pandas(tmp_path: Path) -> None:
    # Given: a minimal sampled-subset fixed-format HDF5.
    hdf_path = tmp_path / "childplay_test_lah_sampled.h5"
    expected = ("clip/000000.jpg", "clip/000003.jpg")
    _write_fixed_hdf(hdf_path, expected)

    # When / Then: the reader extracts only the path column, in order.
    assert postprocessing.read_hdf5_paths(hdf_path) == expected


def test_read_annotation_paths_reads_parquet_and_hdf5(tmp_path: Path) -> None:
    # Given: the same frames as a Balanced-Subset Parquet table and as a sampled HDF5 file.
    import pyarrow as pa
    import pyarrow.parquet as pq

    expected = ("clip/000000.jpg", "clip/000003.jpg")
    parquet_path = tmp_path / "childplay_test_lah_sampled.parquet"
    pq.write_table(pa.table({"path": list(expected), "person_ids": [[0, 1], [0, 1]]}), parquet_path)
    hdf_path = tmp_path / "childplay_test_lah_sampled.h5"
    _write_fixed_hdf(hdf_path, expected)

    # When / Then: both readers return the path column, in order.
    assert postprocessing.read_annotation_paths(parquet_path) == expected
    assert postprocessing.read_annotation_paths(hdf_path) == expected


def test_select_frames_accepts_only_three_or_six_frame_temporal_prefix() -> None:
    # Given: clip predictions start at frame 6 while the test set also has the two earlier frames.
    frames = (
        _frame("clip/000006.jpg", record_index=11),
        _frame("clip/000009.jpg", record_index=12),
    )
    request = postprocessing.SelectionRequest(
        dataset="childplay",
        target_paths=("clip/000000.jpg", "clip/000003.jpg", "clip/000006.jpg", "clip/000009.jpg"),
        allowed_prefix_offsets=frozenset({3, 6}),
    )

    # When: strictly select by dataset + path.
    result = postprocessing.select_frames(frames, request)

    # Then: only the first two frames are recorded as valid temporal-prefix gaps; no predictions are filled in.
    assert [(item.frame.path, item.frame.record_index) for item in result.matched] == [
        ("clip/000006.jpg", 11),
        ("clip/000009.jpg", 12),
    ]
    assert [(item.path, item.frame_offset) for item in result.missing] == [
        ("clip/000000.jpg", 6),
        ("clip/000003.jpg", 3),
    ]


def test_select_frames_rejects_unverified_missing_offset() -> None:
    # Given: a missing frame 4 frames before the first prediction, outside the verified boundary pattern.
    frames = (_frame("clip/000006.jpg"),)
    request = postprocessing.SelectionRequest(
        dataset="childplay",
        target_paths=("clip/000002.jpg", "clip/000006.jpg"),
        allowed_prefix_offsets=frozenset({3, 6}),
    )

    # When / Then: an invalid gap raises at once instead of silently changing the eval set.
    with pytest.raises(postprocessing.PostprocessingDataError, match="offset"):
        postprocessing.select_frames(frames, request)


def test_select_frames_rejects_duplicate_selected_key() -> None:
    # Given: the same dataset + path appears twice in the pickle.
    frames = (_frame("clip/000006.jpg", record_index=1), _frame("clip/000006.jpg", record_index=2))
    request = postprocessing.SelectionRequest(
        dataset="childplay",
        target_paths=("clip/000006.jpg",),
        allowed_prefix_offsets=frozenset({3, 6}),
    )

    # When / Then: a non-unique key is rejected instead of picking a record arbitrarily.
    with pytest.raises(postprocessing.PostprocessingDataError, match="duplicate"):
        postprocessing.select_frames(frames, request)


def test_process_laeo_skips_dummy_and_mask_and_uses_strict_boundaries() -> None:
    # Given: in the only valid pair, one gaze lands exactly on the other's bbox left edge.
    boxes = np.asarray([[[0.0, 0.0, 0.1, 0.1], [0.2, 0.2, 0.4, 0.4], [0.6, 0.6, 0.8, 0.8]]])
    gazes = np.asarray([[[0.0, 0.0], [0.7, 0.7], [0.2, 0.3]]])
    gt = np.asarray([[1, 1, 1, 1, 1, -1]])
    frame = _frame("clip/000006.jpg", head_bbox=boxes, gp_pred=gazes, laeo_gt=gt)

    # When: run the MTGS LAEO pair logic.
    output = postprocessing.process_laeo(frame)

    # Then: dummy pairs and gt=-1 are skipped; a boundary point is not inside.
    assert output.labels == (1,)
    assert output.scores == (0.0,)


def test_process_lah_uses_first_positive_target_and_mtgs_negative_logic() -> None:
    # Given: p1 has two positive targets but gaze hits only the first; p2 has none and gaze hits the dummy box.
    boxes = np.asarray([[[0.8, 0.0, 1.0, 0.2], [0.2, 0.2, 0.3, 0.3], [0.4, 0.4, 0.6, 0.6], [0.0, 0.7, 0.2, 0.9]]])
    gazes = np.asarray([[[0.0, 0.0], [0.5, 0.5], [0.9, 0.1], [0.0, 0.0]]])
    lah_gt = np.zeros((1, 12), dtype=np.int64)
    lah_gt[0, 7] = 1
    lah_gt[0, 10] = 1
    frame = _frame(
        "clip/000006.jpg",
        head_bbox=boxes,
        gp_pred=gazes,
        inout_gt=np.asarray([[0, 1, 1, 0]]),
        lah_gt=lah_gt,
    )

    # When / Then: output follows the MTGS per-person order and negative box lookup.
    output = postprocessing.process_lah(frame)
    assert output.labels == (1, 0)
    assert output.scores == (1.0, 1.0)


def test_process_coatt_uses_normalized_pairwise_gaze_distance() -> None:
    # Given: two valid people with gaze points 1 apart; the reverse pair is masked by gt=-1.
    boxes = np.zeros((1, 3, 4))
    gazes = np.asarray([[[0.0, 0.0], [0.0, 0.0], [1.0, 0.0]]])
    gt = np.asarray([[1, 1, 1, 1, 1, -1]])
    frame = _frame("clip/000006.jpg", head_bbox=boxes, gp_pred=gazes, coatt_gt=gt)

    # When / Then: score equals (sqrt(2) - distance) / sqrt(2).
    output = postprocessing.process_coatt(frame)
    assert output.labels == (1,)
    assert math.isclose(output.scores[0], (math.sqrt(2.0) - 1.0) / math.sqrt(2.0))


def test_evaluate_coatt_selects_lowest_threshold_when_best_f1_is_tied() -> None:
    # Given: thresholds 0.9 and 0.6 both give F1 2/3; the lower one has higher recall.
    labels_and_scores = ((1, 0.9), (0, 0.8), (0, 0.7), (1, 0.6))
    frames = tuple(
        _frame(
            f"clip/{index:06d}.jpg",
            head_bbox=np.zeros((1, 3, 4)),
            gp_pred=np.asarray([[[0.0, 0.0], [0.0, 0.0], [math.sqrt(2.0) * (1.0 - score), 0.0]]]),
            coatt_gt=np.asarray([[-1, -1, -1, label, -1, -1]]),
        )
        for index, (label, score) in enumerate(labels_and_scores)
    )

    # When: find the max-F1 operating point over all valid CoAtt pair scores.
    metrics = postprocessing.evaluate_task(postprocessing.Task.COATT, frames)

    # Then: ties pick the lowest threshold, with P/R/F1 from score >= threshold.
    assert metrics.precision == pytest.approx(0.5)
    assert metrics.recall == pytest.approx(1.0)
    assert metrics.f1 == pytest.approx(2.0 / 3.0)
    assert metrics.optimal_threshold == pytest.approx(0.6)


@pytest.mark.parametrize("task", list(postprocessing.Task))
def test_evaluate_task_returns_zero_metrics_for_empty_effective_predictions(task: str) -> None:
    # Given: only a dummy and a person without valid pairs; LAH -1 labels must be masked too.
    frame = _frame(
        "clip/000006.jpg",
        head_bbox=np.zeros((2, 4)),
        inout_gt=np.asarray([0, 1]),
        lah_gt=np.asarray([-1, -1]),
        laeo_gt=np.asarray([-1, -1]),
        coatt_gt=np.asarray([-1, -1]),
    )

    # When / Then: empty valid predictions give a stable 0 AP and 0 binary metrics.
    metrics = postprocessing.evaluate_task(task, (frame,))
    assert metrics.sample_count == 0
    assert metrics.average_precision == 0.0
    if task is not postprocessing.Task.COATT:
        assert metrics.precision == metrics.recall == metrics.f1 == 0.0
