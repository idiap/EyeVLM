# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

from __future__ import annotations

import hashlib
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import tables
import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
CLI_PATH = REPO_ROOT / "evaluation" / "evaluate_mtgs_social_postprocessing.py"


def _write_fixed_hdf(path: Path, frame_path: str) -> None:
    """Write a sampled-subset fixed-format HDF5 fixture with a single path."""
    values = np.asarray([[[frame_path.encode(), b"unused"]]], dtype="S128")
    with tables.open_file(str(path), mode="w") as handle:
        group = handle.create_group("/", "data")
        handle.create_array(group, "axis0", np.asarray([b"path", b"head_bboxes"]))
        handle.create_array(group, "block0_values", values)


def _write_prediction_pickle(path: Path, frame_path: str) -> None:
    """Write a minimal pickle that can be scored for LAH, LAEO and CoAtt."""
    boxes = np.asarray([[0.0, 0.0, 0.1, 0.1], [0.2, 0.2, 0.4, 0.4], [0.6, 0.6, 0.8, 0.8]])
    gazes = np.asarray([[0.0, 0.0], [0.7, 0.7], [0.3, 0.3]])
    pair_labels = np.asarray([[-1, -1, -1, 1, -1, 1]])
    rows = [
        {
            "dataset": ["childplay"] * 3,
            "path": [frame_path] * 3,
            "head_bbox": boxes,
            "gp_pred": gazes,
            "gp_gt": np.zeros_like(gazes),
            "inout_gt": np.asarray([0, 1, 1]),
            "lah_gt": pair_labels,
            "laeo_gt": pair_labels,
            "coatt_gt": pair_labels,
        }
    ]
    with path.open("wb") as handle:
        pickle.dump(rows, handle)


def test_cli_prints_effective_config_and_writes_metrics_and_manifest(tmp_path: Path) -> None:
    # Given: a minimal real pickle for one dataset, three task HDF5 files and a full YAML config.
    prediction_path = tmp_path / "predictions.pkl"
    frame_path = "clip/000006.jpg"
    _write_prediction_pickle(prediction_path, frame_path)
    hdf_files: dict[str, str] = {}
    for task in ("lah", "laeo", "coatt"):
        hdf_name = f"childplay_test_{task}_sampled.h5"
        _write_fixed_hdf(tmp_path / hdf_name, frame_path)
        hdf_files[task] = hdf_name
    metrics_path = tmp_path / "metrics.json"
    manifest_path = tmp_path / "selection_manifest.json"
    config_path = tmp_path / "eval.yaml"
    config = {
        "experiment": {"name": "cli_test", "split": "test", "deterministic": True},
        "input": {
            "prediction_pickle": str(prediction_path),
            "expected_prediction_sha256": hashlib.sha256(prediction_path.read_bytes()).hexdigest(),
            "annotation_root": str(tmp_path),
            "datasets": [
                {"name": "ChildPlay", "pickle_label": "childplay", "annotation_files": hdf_files},
            ],
            "tasks": ["lah", "laeo", "coatt"],
        },
        "selection": {
            "strict_key": ["dataset", "path"],
            "missing_policy": "temporal_prefix_only",
            "allowed_temporal_prefix_offsets": [3, 6],
        },
        "postprocessing": {
            "labels_source": "prediction_pickle",
            "dummy_person_index": 0,
            "bbox_boundary": "strict",
            "coatt_score": "(sqrt(2)-distance)/sqrt(2)",
            "coatt_threshold_selection": "maximize_f1_on_evaluation_split",
            "coatt_threshold_comparison": "score_greater_than_or_equal",
            "coatt_threshold_tie_break": "lowest_threshold",
        },
        "output": {"metrics_json": str(metrics_path), "selection_manifest_json": str(manifest_path)},
    }
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    # When: run the evaluation through the real CLI.
    environment = os.environ.copy()
    environment["PYTHONPATH"] = f"{REPO_ROOT / 'src'}:{REPO_ROOT}"
    completed = subprocess.run(
        [sys.executable, str(CLI_PATH), str(config_path)],
        cwd=REPO_ROOT,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )

    # Then: the full config is printed and both JSON outputs hold counts, metrics, hashes and record indices.
    assert completed.returncode == 0, completed.stderr
    assert "Effective configuration" in completed.stdout
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert metrics["results"]["ChildPlay"]["lah"]["selected_frames"] == 1
    assert metrics["results"]["ChildPlay"]["lah"]["effective_samples"] == 2
    assert metrics["results"]["ChildPlay"]["coatt"]["f1"] == 1.0
    assert metrics["results"]["ChildPlay"]["coatt"]["optimal_threshold"] is not None
    assert len(metrics["provenance"]["prediction_pickle_sha256"]) == 64
    assert metrics["reproducibility"]["deterministic"] is True
    assert manifest["datasets"]["ChildPlay"]["laeo"]["matched"] == [{"path": frame_path, "pickle_record_index": 0}]
