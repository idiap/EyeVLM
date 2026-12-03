# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for per-script YAML config support in evaluation entrypoints."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
EVALUATION_DIR = REPO_ROOT / "evaluation"


def load_module(module_name: str, module_path: Path):
    """Load a module from disk."""
    if "sklearn" not in sys.modules:
        sklearn_module = types.ModuleType("sklearn")
        sklearn_metrics_module = types.ModuleType("sklearn.metrics")

        def _stub_metric(*args, **kwargs):
            return 0.0

        sklearn_metrics_module.average_precision_score = _stub_metric
        sklearn_metrics_module.f1_score = _stub_metric
        sklearn_metrics_module.precision_score = _stub_metric
        sklearn_metrics_module.recall_score = _stub_metric
        sklearn_module.metrics = sklearn_metrics_module
        sys.modules["sklearn"] = sklearn_module
        sys.modules["sklearn.metrics"] = sklearn_metrics_module

    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_sg_pair_yaml_supports_gt_suffix(tmp_path: Path):
    """SG pair evaluation YAML should support gt_suffix."""
    module = load_module("evaluation_sg_pair_yaml_gt_suffix", EVALUATION_DIR / "evaluation-SG-pair.py")
    config_path = tmp_path / "sg_pair_meta.yaml"
    config_path.write_text(
        "pred_dir: outputs/evaluation/sg_pair_predictions\n"
        "gt_dir: data\n"
        "gt_suffix: _meta\n"
        "output_dir: metrics/evaluation/sg_pair\n",
        encoding="utf-8",
    )

    args = module.parse_args([str(config_path)])

    assert args.gt_suffix == "_meta"


def test_sg_pair_yaml_supports_gt_split(tmp_path: Path):
    """SG pair evaluation YAML should support gt_split."""
    module = load_module("evaluation_sg_pair_yaml_gt_split", EVALUATION_DIR / "evaluation-SG-pair.py")
    config_path = tmp_path / "sg_pair_val.yaml"
    config_path.write_text(
        "pred_dir: outputs/evaluation/sg_pair_predictions\n"
        "gt_dir: data\n"
        "gt_split: val\n"
        "gt_suffix: _meta\n"
        "output_dir: metrics/evaluation/sg_pair\n",
        encoding="utf-8",
    )

    args = module.parse_args([str(config_path)])

    assert args.gt_split == "val"
    assert args.gt_suffix == "_meta"


def test_yaml_config_rejects_unknown_keys(tmp_path: Path):
    """Unsupported YAML fields should fail fast."""
    module = load_module("evaluation_q1_yaml_validation", EVALUATION_DIR / "evaluation-q1.py")
    config_path = tmp_path / "invalid_q1.yaml"
    config_path.write_text(
        "gt_json: data/gt.json\npred_json: outputs/pred.jsonl\nunknown_field: bad\n",
        encoding="utf-8",
    )

    with pytest.raises(module.ConfigError, match="unknown_field"):
        module.parse_args([str(config_path)])
