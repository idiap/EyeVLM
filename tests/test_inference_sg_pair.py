# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for the SG pair vLLM inference entrypoint helpers."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

MODULE_PATH = REPO_ROOT / "inference" / "vllm_infer_sg_pair.py"
MODULE_SPEC = importlib.util.spec_from_file_location("vllm_infer_sg_pair_module", MODULE_PATH)
assert MODULE_SPEC is not None and MODULE_SPEC.loader is not None
vllm_infer_sg_pair = importlib.util.module_from_spec(MODULE_SPEC)
MODULE_SPEC.loader.exec_module(vllm_infer_sg_pair)


def test_append_sg_pair_label_format_note_is_idempotent() -> None:
    """The SG pair output note should only be appended once."""
    prompt = "Question?"
    updated = vllm_infer_sg_pair.append_sg_pair_label_format_note(prompt)
    assert updated == f"{prompt}\n{vllm_infer_sg_pair.SG_PAIR_LABEL_FORMAT_NOTE}"
    assert vllm_infer_sg_pair.append_sg_pair_label_format_note(updated) == updated


def test_normalize_sg_pair_user_text_normalizes_all_bboxes_for_non_qwen() -> None:
    """Non-Qwen templates should normalize every bbox list in the prompt."""
    prompt = "<image>Are the people at [100, 200, 300, 400] and [0.1, 0.2, 0.3, 0.4] looking at each other?"

    normalized = vllm_infer_sg_pair.normalize_sg_pair_user_text(prompt, "llava_next")

    assert "[0.1, 0.2, 0.3, 0.4]" in normalized
    assert normalized.count("[0.1, 0.2, 0.3, 0.4]") == 2


def test_normalize_sg_pair_user_text_keeps_qwen_coords() -> None:
    """Qwen templates should keep the original 0..1000 bbox coordinates."""
    prompt = "<image>Are the people at [100, 200, 300, 400] and [500, 600, 700, 800] looking at each other?"

    normalized = vllm_infer_sg_pair.normalize_sg_pair_user_text(prompt, "qwen3_vl_nothink")

    assert "[100, 200, 300, 400]" in normalized
    assert "[500, 600, 700, 800]" in normalized


def test_normalize_sg_pair_user_text_supports_text_only_examples() -> None:
    """Text-only in-context examples should drop the image placeholder and normalize bboxs."""
    prompt = "<image>Does the person at [100, 200, 300, 400] look at the person at [500, 600, 700, 800]?"

    normalized = vllm_infer_sg_pair.normalize_sg_pair_user_text(prompt, "llava_next", text_only=True)

    assert "<image>" not in normalized
    assert "[0.1, 0.2, 0.3, 0.4]" in normalized
    assert "[0.5, 0.6, 0.7, 0.8]" in normalized


def test_canonicalize_sg_pair_label_text_accepts_valid_json() -> None:
    """Valid SG pair label JSON should be preserved in canonical form."""
    assert vllm_infer_sg_pair.canonicalize_sg_pair_label_text('[{"label": 1}]') == '[{"label": 1}]'
    assert vllm_infer_sg_pair.canonicalize_sg_pair_label_text('{"label": 0.25}') == '[{"label": 0.25}]'


def test_prepare_sg_pair_records_rejects_non_label_payload() -> None:
    """SG pair datasets should reject assistant payloads without `label`."""
    items = [
        {
            "conversations": [
                {"from": "human", "value": "<image>Question"},
                {"from": "gpt", "value": '[{"gaze_point": [0.1, 0.2]}]'},
            ],
            "images": ["dummy.png"],
        }
    ]

    with pytest.raises(ValueError, match="missing `label`"):
        vllm_infer_sg_pair.prepare_sg_pair_records(items, "dummy_dataset")


def test_load_sg_pair_auto_incontext_examples_works_without_metadata(tmp_path: Path) -> None:
    """Auto in-context loading should work on SG pair datasets that have no metadata."""
    dataset_info = {
        "toy_test_laeo_qwen_sharegpt": {"file_name": "toy_test_laeo_qwen_sharegpt.json"},
        "toy_train_laeo_qwen_sharegpt": {"file_name": "toy_train_laeo_qwen_sharegpt.json"},
    }
    (tmp_path / "dataset_info.json").write_text(json.dumps(dataset_info), encoding="utf-8")

    train_records = [
        {
            "conversations": [
                {"from": "human", "value": "<image>Are the people at [100, 200, 300, 400] looking at each other?"},
                {"from": "gpt", "value": '[{"label": 1}]'},
            ],
            "images": ["train_1.png"],
        },
        {
            "conversations": [
                {"from": "human", "value": "<image>Are the people at [500, 600, 700, 800] sharing attention?"},
                {"from": "gpt", "value": '[{"label": 0}]'},
            ],
            "images": ["train_2.png"],
        },
    ]
    (tmp_path / "toy_train_laeo_qwen_sharegpt.json").write_text(json.dumps(train_records), encoding="utf-8")
    (tmp_path / "toy_test_laeo_qwen_sharegpt.json").write_text("[]", encoding="utf-8")

    examples = vllm_infer_sg_pair.load_sg_pair_auto_incontext_examples(
        "toy_test_laeo_qwen_sharegpt",
        str(tmp_path),
        num_examples=2,
    )

    assert len(examples) == 2
    assert examples[0]["assistant_text"] == '[{"label": 1}]'
    assert examples[1]["assistant_text"] == '[{"label": 0}]'
