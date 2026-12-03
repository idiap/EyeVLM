# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

from __future__ import annotations

import importlib.util
import random
from pathlib import Path

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLING_MODULE_PATH = REPO_ROOT / "qa_generation" / "sample_social_gaze.py"
QA_MODULE_PATH = REPO_ROOT / "qa_generation" / "generate_social_gaze_qa.py"


def load_module(module_name: str, module_path: Path):
    """Load a script module from a path."""
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_social_gaze_sampling_balances_positive_and_negative_pairs() -> None:
    """The sampling script downsamples negatives to the number of positives per task."""
    module = load_module("sample_social_gaze", SAMPLING_MODULE_PATH)
    df = _make_sampling_frame()

    df_base = module.prepare_base_sample(df, frame_stride=1, max_rows=None, threshold=0.05)
    df_lah = module.sample_task(df_base, task="lah", seed=7)

    positive, negative = module.get_pos_neg_stats(df_lah, "lah")
    assert positive == 1
    assert negative == 1
    assert sum(len(module.normalize_pairs(row["pairs"])) for _, row in df_lah.iterrows()) == 2


def test_social_gaze_sampling_reassigns_invalid_lah_pair() -> None:
    """LAH pairs with invalid pids are removed."""
    module = load_module("sample_social_gaze_invalid", SAMPLING_MODULE_PATH)
    df = _make_sampling_frame()

    df_base = module.prepare_base_sample(df, frame_stride=1, max_rows=None, threshold=0.05)
    df_lah = module.sample_task(df_base, task="lah", seed=7)
    all_pairs = [pair.tolist() for _, row in df_lah.iterrows() for pair in module.normalize_pairs(row["pairs"])]

    assert [-1, 2] not in all_pairs


def test_social_gaze_qa_generates_sharegpt_and_accepts_coatt_alias() -> None:
    """The QA script builds ShareGPT samples and maps coatt to the sa name."""
    module = load_module("generate_social_gaze_qa", QA_MODULE_PATH)
    df = pd.DataFrame(
        [
            {
                "path": "frames/sample.jpg",
                "person_ids": np.array([1, 2]),
                "head_bboxes": np.array([[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]]),
                "pairs": np.array([[1, 2]]),
                "coatt_pairs": np.array([1]),
            }
        ]
    )

    samples = module.generate_samples_for_table(
        df,
        dataset="vat",
        split="train",
        task="sa",
        image_roots={"vat": "/data/vat", "childplay": ""},
        rng=random.Random(42),
        max_rows=None,
        max_samples=None,
    )

    assert module.expand_tasks(["coatt"], coatt_output_name="sa") == ["sa"]
    assert module.annotation_task_name("sa") == "coatt"
    assert len(samples) == 1
    assert samples[0]["images"] == ["/data/vat/frames/sample.jpg"]
    assert samples[0]["conversations"][0]["value"].startswith("<image>")
    assert samples[0]["conversations"][1]["value"] == '[{"label": 1}]'
    assert samples[0]["metadata"]["task"] == "sa"
    assert samples[0]["metadata"]["pair_boxes_qwen"] == [[100, 200, 300, 400], [500, 600, 700, 800]]


def _make_sampling_frame() -> pd.DataFrame:
    """Build image-level social gaze test annotations."""
    return pd.DataFrame(
        [
            {
                "path": "frame0.jpg",
                "person_ids": np.array([1, 2, 3]),
                "head_bboxes": np.array(
                    [
                        [0.1, 0.1, 0.3, 0.3],
                        [0.4, 0.1, 0.6, 0.3],
                        [0.7, 0.1, 0.9, 0.3],
                    ]
                ),
                "pairs": np.array([[1, 2], [2, 3], [1, 3], [-1, 2]]),
                "lah_pairs": np.array([1, 0, 0, 1]),
                "laeo_pairs": np.array([1, 0, 0, 0]),
                "coatt_pairs": np.array([0, 1, 0, 0]),
            }
        ]
    )
