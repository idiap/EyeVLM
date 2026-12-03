# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

# ruff: noqa: D415

import pytest

from inference import social_gaze_prompts
from inference.social_gaze_prompts import (
    build_social_user_prompt_from_metadata,
    format_box_coordinates,
    get_social_gaze_system_prompt,
    load_social_incontext_examples,
)


def test_social_system_prompt_uses_label_key() -> None:
    """The social gaze system prompt uses the label field expected by the evaluation."""
    prompt = get_social_gaze_system_prompt("lah", prompt_name="PrBase", bbox="coordinates")

    assert '"label": <0.0-1.0>' in prompt
    assert "gaze_label" not in prompt


def test_context_prompt_does_not_duplicate_the_before_probability() -> None:
    """The PrCoTStruct probability text does not produce "the the probability"."""
    prompt = get_social_gaze_system_prompt("lah", prompt_name="PrCoTStruct", bbox="coordinates")

    assert "the the probability" not in prompt
    assert "estimate the probability of person A looking at person B" in prompt


def test_lah_user_prompt_preserves_source_to_target_order() -> None:
    """The LAH user prompt goes from pair_boxes[0] to pair_boxes[1]."""
    metadata = {
        "mode": "social_pair",
        "task": "lah",
        "pair_boxes": [[0.14, 0.18, 0.32, 0.46], [0.61, 0.22, 0.82, 0.54]],
        "pair_boxes_qwen": [[140, 180, 320, 460], [610, 220, 820, 540]],
    }

    prompt, task, coordinate_format = build_social_user_prompt_from_metadata(
        metadata,
        template="qwen3_vl_nothink",
        bbox_type="coordinates",
    )

    source_box = str(metadata["pair_boxes_qwen"][0])
    target_box = str(metadata["pair_boxes_qwen"][1])
    assert task == "lah"
    assert coordinate_format == "qwen_1000"
    assert prompt is not None
    assert prompt.index(source_box) < prompt.index(target_box)
    assert "person A" in prompt
    assert "person B" in prompt


def test_non_qwen_social_prompt_uses_normalized_boxes() -> None:
    """Non-Qwen templates use normalized coordinates with 3 decimals by default."""
    metadata = {
        "mode": "social_pair",
        "task": "sa",
        "pair_boxes": [[0.14, 0.18, 0.32, 0.46], [0.61, 0.22, 0.82, 0.54]],
        "pair_boxes_qwen": [[140, 180, 320, 460], [610, 220, 820, 540]],
    }

    prompt, task, coordinate_format = build_social_user_prompt_from_metadata(
        metadata,
        template="intern_vl",
        bbox_type="coordinates",
    )

    assert task == "sa"
    assert coordinate_format == "normalized"
    assert prompt is not None
    assert "[0.140, 0.180, 0.320, 0.460]" in prompt
    assert "[0.610, 0.220, 0.820, 0.540]" in prompt
    assert "[140, 180, 320, 460]" not in prompt


def test_qwen_box_format_clips_slightly_out_of_range_normalized_values() -> None:
    """Normalized boxes slightly above 1.0 are not mistaken for 0-1000 coordinates."""
    assert format_box_coordinates([0.66015625, 0.15555556, 1.00312495, 0.7652778], "qwen_1000") == [
        660,
        156,
        1000,
        765,
    ]


def test_load_social_incontext_examples_uses_label_key_and_lah_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """LAH in-context examples give the boxes in person A -> person B order."""
    # The example frames come from the raw datasets, which are not needed for this check.
    monkeypatch.setattr(social_gaze_prompts, "resolve_incontext_image", lambda path, source_file: path)
    examples = load_social_incontext_examples(
        dataset_name="vat",
        task="lah",
        bbox_type="coordinates",
        coordinate_format="qwen_1000",
        output_mode="probability",
    )

    assert [example["label_name"] for example in examples] == ["positive", "negative"]
    assert '"label": 1.0' in examples[0]["assistant_text"]
    assert '"label": 0.0' in examples[1]["assistant_text"]
    assert "gaze_label" not in examples[0]["assistant_text"]
    assert "gaze_label" not in examples[1]["assistant_text"]
    assert "[1, 0, 1, 1]" not in examples[1]["user_prompt"]

    positive_metadata = examples[0]["metadata"]
    source_box = str(format_box_coordinates(positive_metadata["head_bboxes"][1], "qwen_1000"))
    target_box = str(format_box_coordinates(positive_metadata["head_bboxes"][0], "qwen_1000"))
    assert examples[0]["prompt_head_bboxes"] == [
        positive_metadata["head_bboxes"][1],
        positive_metadata["head_bboxes"][0],
    ]
    assert examples[0]["user_prompt"].index(source_box) < examples[0]["user_prompt"].index(target_box)
