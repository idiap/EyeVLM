# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

"""The Table 4 subset CLI builds evaluation inputs that point at the EyeVLM-Data subset files."""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "evaluate_1k_subset", REPO_ROOT / "evaluation" / "evaluate_1k_subset.py"
)
assert _spec is not None and _spec.loader is not None
subset = importlib.util.module_from_spec(_spec)
sys.modules["evaluate_1k_subset"] = subset
_spec.loader.exec_module(subset)


def _args(**kwargs) -> argparse.Namespace:
    base = {
        "type": "q1",
        "gt": "gt.json",
        "pred": "pred.jsonl",
        "dataset": "gazefollow",
        "task": None,
        "first": 1000,
        "indices": None,
    }
    return argparse.Namespace(**{**base, **kwargs})


def test_gaze_following_uses_first_n_rows() -> None:
    spec = subset.build_spec(_args())
    assert spec == {
        "type": "q1",
        "dataset": "gazefollow",
        "gt": "gt.json",
        "pred": "pred.jsonl",
        "max_samples": 1000,
    }


@pytest.mark.parametrize("task", ["lah", "laeo", "sa"])
def test_social_gaze_defaults_to_paper_split(task: str) -> None:
    spec = subset.build_spec(_args(type="sg_pair", dataset="vat", task=task))
    index_file = Path(spec["indices"])
    assert index_file == subset.SUBSETS_DIR / f"vat_sg_random_pos500_neg500_seed42_{task}.json"
    assert "max_samples" not in spec


def test_social_gaze_requires_task() -> None:
    with pytest.raises(SystemExit):
        subset.build_spec(_args(type="sg_pair", dataset="vat"))
