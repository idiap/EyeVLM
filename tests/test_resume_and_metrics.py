# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Regression tests for inference resume, evaluation counts and automatic in-context examples."""

from __future__ import annotations

import ast
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))


def _load(name: str, relative: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / relative)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


VLLM_SCRIPTS = [
    "inference/vllm_infer_without_system_prompt.py",
    "inference/vllm_infer_with_system_prompt.py",
    "inference/vllm_infer_social_gaze_with_system_prompt.py",
    "inference/vllm_infer_sg_pair.py",
]


@pytest.mark.parametrize("relative", VLLM_SCRIPTS)
def test_complete_prediction_file_is_not_overwritten(relative: str) -> None:
    """With a complete file there is no open prediction file; results must only be written if inference ran."""
    tree = ast.parse((REPO_ROOT / relative).read_text(encoding="utf-8"))
    guards = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.Compare)
        and ast.unparse(node.test) == "prediction_file is not None"
        and node.orelse
    ]
    assert len(guards) == 1, "expected exactly one end-of-run resume guard"
    branch = guards[0].orelse
    assert len(branch) == 1 and isinstance(branch[0], ast.If)
    assert ast.unparse(branch[0].test) == "resume_from < total_samples"
    assert "write_prediction_results" in ast.unparse(branch[0].body[0])
    assert "Existing complete prediction file kept" in ast.unparse(branch[0].orelse[0])


def test_inout_metrics_report_confusion_counts() -> None:
    q2 = _load("evaluation_q2_module", "evaluation/evaluation-q2.py")
    metrics = q2.compute_inout_metrics([1, 1, 0, 0, -1], [0.9, 0.5, 0.7, 0.1, 0.9])
    # 0.5 counts as outside (strict > 0.5), and the -1 label is ignored.
    assert (metrics["tp"], metrics["fn"], metrics["fp"], metrics["tn"]) == (1, 1, 1, 1)
    assert metrics["precision"] == pytest.approx(0.5)
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["f1"] == pytest.approx(0.5)
    assert metrics["num_samples"] == 4


def test_explicit_prediction_coord_scale(tmp_path: Path) -> None:
    q1 = _load("evaluation_q1_module", "evaluation/evaluation-q1.py")
    pred = tmp_path / "pred.jsonl"
    pred.write_text(json.dumps({"predict": '[{"inout": 1.0, "gaze_point": [0.5, 0.5]}]'}) + "\n", encoding="utf-8")
    auto_points, *_ = q1.load_predictions(str(pred))
    forced_points, *_ = q1.load_predictions(str(pred), prediction_coord_scale=1000.0)
    np.testing.assert_allclose(auto_points[0], [0.5, 0.5])
    np.testing.assert_allclose(forced_points[0], [0.0005, 0.0005])
    with pytest.raises(ValueError):
        q1.load_predictions(str(pred), prediction_coord_scale=10.0)


def test_preprocessing_workers_env(monkeypatch: pytest.MonkeyPatch) -> None:
    common = pytest.importorskip("inference.common")
    monkeypatch.delenv("EYEVLM_VLLM_PREPROCESSING_NUM_WORKERS", raising=False)
    assert common.resolve_vllm_preprocessing_num_workers() == 16
    monkeypatch.setenv("EYEVLM_VLLM_PREPROCESSING_NUM_WORKERS", "4")
    assert common.resolve_vllm_preprocessing_num_workers() == 4
    for bad in ("0", "x"):
        monkeypatch.setenv("EYEVLM_VLLM_PREPROCESSING_NUM_WORKERS", bad)
        assert common.resolve_vllm_preprocessing_num_workers() == 16


def test_auto_incontext_is_off_by_default() -> None:
    """Automatic in-context examples are opt-in and every fine-tuned evaluation turns them off."""
    tree = ast.parse((REPO_ROOT / "inference/vllm_infer_without_system_prompt.py").read_text(encoding="utf-8"))
    func = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "vllm_infer_without_system_prompt"
    )
    names = [a.arg for a in func.args.args]
    defaults = dict(zip(names[len(names) - len(func.args.defaults) :], func.args.defaults))
    assert ast.literal_eval(defaults["enable_auto_incontext"]) is False
    first_check = next(
        n for n in ast.walk(func) if isinstance(n, ast.If) and "enable_auto_incontext" in ast.unparse(n.test)
    )
    assert ast.unparse(first_check.test) == "not enable_auto_incontext"
    finetuned = yaml.safe_load((REPO_ROOT / "configs/experiments/finetuned.yaml").read_text(encoding="utf-8"))
    assert finetuned["templates"]["gf"]["steps"]["infer"]["args"]["enable_auto_incontext"] is False
