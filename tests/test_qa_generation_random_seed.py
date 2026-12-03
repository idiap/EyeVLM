# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for reproducible QA generation random seed helpers."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
Q1_MODULE_PATH = REPO_ROOT / "qa_generation" / "QA_pairs_q1.py"


def load_module(module_name: str, module_path: Path):
    """Load a QA generation module from disk."""
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_q1_resolves_sampling_seeds_and_reproduces_jitter():
    """Resetting the same seed should reproduce the same jittered bbox."""
    module = load_module("qa_pairs_q1", Q1_MODULE_PATH)

    assert module.resolve_generation_seeds(2, [11, 22, 33]) == [11, 22]

    module.set_random_seed(123)
    first = np.asarray(module.apply_bbox_jitter([0.1, 0.2, 0.3, 0.4]))
    module.set_random_seed(123)
    second = np.asarray(module.apply_bbox_jitter([0.1, 0.2, 0.3, 0.4]))

    assert np.allclose(first, second)


def test_q1_rejects_too_few_sampling_seeds():
    """The helper should reject missing seeds for multi-sampling."""
    module = load_module("qa_pairs_q1_again", Q1_MODULE_PATH)

    with pytest.raises(ValueError, match="random_seeds"):
        module.resolve_generation_seeds(3, [1, 2])
