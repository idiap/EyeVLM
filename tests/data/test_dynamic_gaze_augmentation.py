# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import torch
from datasets import Dataset
from PIL import Image

from llamafactory.data.collator import MultiModalDataCollatorForSeq2Seq
from llamafactory.data.gaze_augmentation import (
    COORD_PERSON_TEMPLATES,
    FIXED_COORD_PERSON_TEMPLATE,
    FIXED_GAZE_QUESTION_TEMPLATE,
    GAZE_QUESTIONS,
    INOUT_QUESTIONS,
    PERSON,
    DynamicGazeAugmentedSupervisedDataset,
    apply_bbox_jitter,
    apply_gaze_aug_spec_to_image,
    apply_horizontal_flip,
    sample_safe_crop,
    use_dynamic_gaze_augmentation,
    validate_gaze_augmentation_args,
)
from llamafactory.data.social_gaze_prompts import format_box_1000
from llamafactory.extras.constants import IGNORE_INDEX
from llamafactory.hparams import DataArguments
from qa_generation.QA_pairs_q2 import (
    COORD_PERSON_TEMPLATES as Q2_COORD_PERSON_TEMPLATES,
)
from qa_generation.QA_pairs_q2 import (
    GAZE_QUESTIONS as Q2_GAZE_QUESTIONS,
)
from qa_generation.QA_pairs_q2 import (
    INOUT_QUESTIONS as Q2_INOUT_QUESTIONS,
)
from qa_generation.QA_pairs_q2 import (
    PERSON as Q2_PERSON,
)


class _StubProcessor:
    def preprocess_single_example(self, prompt, response, system, tools, images, videos, audios, metadata=None):
        return {
            "input_ids": [len(prompt[0]["content"]), len(response[0]["content"])],
            "attention_mask": [1, 1],
            "labels": [len(prompt[0]["content"]), len(response[0]["content"])],
            "images": images,
            "videos": videos,
            "audios": audios,
            "metadata": metadata,
        }

    def print_data_example(self, example):
        return None


class _DummyTokenizer:
    pad_token_id = 0
    padding_side = "right"
    deprecation_warnings = {}

    def pad(self, features, padding=True, max_length=None, pad_to_multiple_of=None, return_tensors=None, **kwargs):
        max_len = max(len(feature["input_ids"]) for feature in features)
        if pad_to_multiple_of is not None and max_len % pad_to_multiple_of != 0:
            max_len = ((max_len + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of

        batch = {}
        for key, pad_value in [
            ("input_ids", self.pad_token_id),
            ("attention_mask", 0),
        ]:
            values = []
            for feature in features:
                item = feature[key]
                values.append(item + [pad_value] * (max_len - len(item)))
            batch[key] = torch.tensor(values)

        return batch


class _DummyMMPlugin:
    image_token = None
    audio_token = None

    def __init__(self):
        self.captured_images = []

    def get_mm_inputs(
        self,
        batch_images,
        batch_videos,
        batch_audios,
        batch_imglens,
        batch_vidlens,
        batch_audlens,
        batch_input_ids,
        processor,
    ):
        self.captured_images = batch_images
        return {}


class _DummyTemplate:
    def __init__(self):
        self.mm_plugin = _DummyMMPlugin()


def _build_aligned_dataset(
    tmp_path: Path,
    *,
    prompt: str = "<image>Where is the person looking?",
    response_payload: list[dict[str, object]] | None = None,
) -> tuple[Dataset, Path]:
    image_path = tmp_path / "sample.png"
    Image.new("RGB", (12, 8), color=(255, 255, 255)).save(image_path)
    dataset = Dataset.from_list(
        [
            {
                "_prompt": [{"role": "user", "content": prompt}],
                "_response": [
                    {
                        "role": "assistant",
                        "content": json.dumps(response_payload or [{"gaze_point": [750, 500]}]),
                    }
                ],
                "_system": "",
                "_tools": "",
                "_images": [str(image_path)],
                "_videos": None,
                "_audios": None,
                "_metadata": {
                    "mode": "coord",
                    "head_bbox": [0.2, 0.25, 0.45, 0.6],
                    "head_bbox_jittered": [0.2, 0.25, 0.45, 0.6],
                    "dataset": "gazefollow",
                },
            }
        ]
    )
    return dataset, image_path


def _build_social_pair_dataset(
    tmp_path: Path,
    *,
    task: str,
    label: int = 1,
    include_metadata: bool = True,
    pair_boxes: list[list[float]] | None = None,
) -> tuple[Dataset, Path]:
    image_path = tmp_path / f"{task}.png"
    Image.new("RGB", (12, 8), color=(255, 255, 255)).save(image_path)
    pair_boxes = pair_boxes or [[0.1, 0.2, 0.3, 0.45], [0.62, 0.15, 0.84, 0.5]]
    metadata = None
    if include_metadata:
        metadata = {
            "mode": "social_pair",
            "dataset": "vat",
            "split": "train",
            "task": task,
            "label": label,
            "pair_index": 0,
            "pair_person_ids": [11, 17],
            "pair_boxes": pair_boxes,
            "pair_boxes_qwen": [format_box_1000(pair_boxes[0]), format_box_1000(pair_boxes[1])],
            "question_metadata": {
                "question_template_index": 0,
                "people_template_index": 0,
                "person1_template_index": 0,
                "person2_template_index": 0,
                "persons_word": "people",
                "person1_word": "person",
                "person2_word": "person",
                "pair_direction": "source->target" if task == "lah" else "bidirectional",
            },
        }

    dataset = Dataset.from_list(
        [
            {
                "_prompt": [{"role": "user", "content": f"<image>Placeholder prompt for {task}."}],
                "_response": [{"role": "assistant", "content": json.dumps([{"label": label}])}],
                "_system": "",
                "_tools": "",
                "_images": [str(image_path)],
                "_videos": None,
                "_audios": None,
                "_metadata": metadata,
            }
        ]
    )
    return dataset, image_path


def _build_expected_fixed_gaze_prompt(bbox: list[float]) -> str:
    bbox_qwen = [int(round(value * 1000)) for value in bbox]
    person_desc = FIXED_COORD_PERSON_TEMPLATE.format(bbox=str(bbox_qwen))
    question = FIXED_GAZE_QUESTION_TEMPLATE.format(person_desc=person_desc)
    return f"<image>{question}"


def test_dynamic_gaze_templates_follow_q2_generation_templates():
    assert GAZE_QUESTIONS == Q2_GAZE_QUESTIONS
    assert INOUT_QUESTIONS == Q2_INOUT_QUESTIONS
    assert COORD_PERSON_TEMPLATES == Q2_COORD_PERSON_TEMPLATES
    assert PERSON == Q2_PERSON


def test_dynamic_gaze_fixed_question_templates():
    assert FIXED_GAZE_QUESTION_TEMPLATE == "What is the gaze point of {person_desc}?"
    assert FIXED_COORD_PERSON_TEMPLATE == "the person located at {bbox}"


def test_dynamic_gaze_dataset_is_deterministic_within_epoch_and_changes_across_epochs(tmp_path: Path):
    dataset, _ = _build_aligned_dataset(tmp_path)
    data_args = DataArguments(
        gaze_augment=True,
        gaze_bbox_jitter=True,
        gaze_safe_crop=True,
        gaze_safe_crop_p=1.0,
    )
    dynamic_dataset = DynamicGazeAugmentedSupervisedDataset(dataset, _StubProcessor(), data_args=data_args, seed=7)

    first_runtime = dynamic_dataset.get_runtime_sample(0)
    second_runtime = dynamic_dataset.get_runtime_sample(0)
    assert first_runtime == second_runtime

    first_encoded = dynamic_dataset[0]
    second_encoded = dynamic_dataset[0]
    assert first_encoded == second_encoded
    assert first_encoded["metadata"]["gaze_aug_epoch"] == 0
    assert first_encoded["metadata"]["head_bbox_jittered"] == first_encoded["metadata"]["gaze_aug_head_bbox"]

    dynamic_dataset.set_epoch(1)
    third_runtime = dynamic_dataset.get_runtime_sample(0)
    assert third_runtime["_prompt"][0]["content"] != first_runtime["_prompt"][0]["content"] or (
        third_runtime["_metadata"]["gaze_aug_head_bbox"] != first_runtime["_metadata"]["gaze_aug_head_bbox"]
    )


def test_dynamic_gaze_dataset_supports_inout_question_resampling(tmp_path: Path):
    dataset, _ = _build_aligned_dataset(
        tmp_path,
        prompt="<image>Is the gaze target of the person inside the frame?",
        response_payload=[{"inout": 1.0}],
    )
    dynamic_dataset = DynamicGazeAugmentedSupervisedDataset(
        dataset,
        _StubProcessor(),
        data_args=DataArguments(
            gaze_augment=True,
            gaze_bbox_jitter=True,
            gaze_hflip=True,
            gaze_hflip_p=1.0,
        ),
        seed=7,
    )

    runtime_sample = dynamic_dataset.get_runtime_sample(0)
    response = json.loads(runtime_sample["_response"][0]["content"])

    assert response == [{"inout": 1.0}]
    assert runtime_sample["_prompt"][0]["content"] != dataset[0]["_prompt"][0]["content"]
    assert runtime_sample["_metadata"]["gaze_aug_question_type"] == "inout"
    assert runtime_sample["_metadata"]["gaze_aug_inout"] == 1.0
    assert runtime_sample["_metadata"]["gaze_aug_gaze_point"] is None
    assert "crop" not in runtime_sample["_metadata"]["gaze_aug_spec"]["operations"]


def test_dynamic_gaze_dataset_supports_fixed_gaze_question_template(tmp_path: Path):
    dataset, _ = _build_aligned_dataset(tmp_path)
    dynamic_dataset = DynamicGazeAugmentedSupervisedDataset(
        dataset,
        _StubProcessor(),
        data_args=DataArguments(gaze_augment=True, gaze_fixed_question=True, gaze_augment_seed=42),
        seed=7,
    )

    runtime_sample = dynamic_dataset.get_runtime_sample(0)

    assert runtime_sample["_prompt"][0]["content"] == _build_expected_fixed_gaze_prompt([0.2, 0.25, 0.45, 0.6])
    assert runtime_sample["_metadata"]["gaze_aug_question_type"] == "gaze"


def test_dynamic_gaze_fixed_question_stays_constant_across_epochs_without_geometry_change(tmp_path: Path):
    dataset, _ = _build_aligned_dataset(tmp_path)
    dynamic_dataset = DynamicGazeAugmentedSupervisedDataset(
        dataset,
        _StubProcessor(),
        data_args=DataArguments(gaze_augment=True, gaze_fixed_question=True, gaze_augment_seed=42),
        seed=7,
    )

    prompt_epoch0 = dynamic_dataset.get_runtime_sample(0)["_prompt"][0]["content"]
    dynamic_dataset.set_epoch(1)
    prompt_epoch1 = dynamic_dataset.get_runtime_sample(0)["_prompt"][0]["content"]

    assert prompt_epoch0 == prompt_epoch1


def test_dynamic_gaze_fixed_question_uses_runtime_bbox_after_geometry_transform(tmp_path: Path):
    dataset, _ = _build_aligned_dataset(tmp_path)
    dynamic_dataset = DynamicGazeAugmentedSupervisedDataset(
        dataset,
        _StubProcessor(),
        data_args=DataArguments(
            gaze_augment=True,
            gaze_fixed_question=True,
            gaze_hflip=True,
            gaze_hflip_p=1.0,
        ),
        seed=7,
    )

    runtime_sample = dynamic_dataset.get_runtime_sample(0)

    assert runtime_sample["_prompt"][0]["content"] == _build_expected_fixed_gaze_prompt([0.55, 0.25, 0.8, 0.6])
    assert runtime_sample["_metadata"]["gaze_aug_head_bbox"] == [0.55, 0.25, 0.8, 0.6]


def test_dynamic_gaze_dataset_preserves_combined_inout_and_gaze_payloads(tmp_path: Path):
    dataset, _ = _build_aligned_dataset(
        tmp_path,
        response_payload=[{"inout": 1.0, "gaze_point": [750, 500]}],
    )
    dynamic_dataset = DynamicGazeAugmentedSupervisedDataset(
        dataset,
        _StubProcessor(),
        data_args=DataArguments(
            gaze_augment=True,
            gaze_fixed_question=True,
            gaze_hflip=True,
            gaze_hflip_p=1.0,
        ),
        seed=7,
    )

    runtime_sample = dynamic_dataset.get_runtime_sample(0)
    response = json.loads(runtime_sample["_response"][0]["content"])

    assert response == [{"inout": 1.0, "gaze_point": [250, 500]}]
    assert runtime_sample["_prompt"][0]["content"] == _build_expected_fixed_gaze_prompt([0.55, 0.25, 0.8, 0.6])
    assert runtime_sample["_metadata"]["gaze_aug_question_type"] == "gaze"
    assert runtime_sample["_metadata"]["gaze_aug_inout"] == 1.0
    assert runtime_sample["_metadata"]["gaze_aug_gaze_point"] == [0.25, 0.5]


def test_dynamic_gaze_fixed_question_does_not_affect_inout_sampling(tmp_path: Path):
    dataset, _ = _build_aligned_dataset(
        tmp_path,
        prompt="<image>Is the gaze target of the person inside the frame?",
        response_payload=[{"inout": 1.0}],
    )
    dynamic_dataset = DynamicGazeAugmentedSupervisedDataset(
        dataset,
        _StubProcessor(),
        data_args=DataArguments(gaze_augment=True, gaze_fixed_question=True, gaze_augment_seed=42),
        seed=7,
    )

    runtime_sample = dynamic_dataset.get_runtime_sample(0)

    assert runtime_sample["_metadata"]["gaze_aug_question_type"] == "inout"
    assert "What is the gaze point of the person located at" not in runtime_sample["_prompt"][0]["content"]


@pytest.mark.parametrize("task", ["laeo", "sa"])
def test_social_pair_question_resampling_is_deterministic_within_epoch(tmp_path: Path, task: str):
    dataset, _ = _build_social_pair_dataset(tmp_path, task=task, label=1)
    dynamic_dataset = DynamicGazeAugmentedSupervisedDataset(
        dataset,
        _StubProcessor(),
        data_args=DataArguments(gaze_augment=True, gaze_augment_seed=42),
        seed=7,
    )

    prompt_epoch0_first = dynamic_dataset.get_runtime_sample(0)["_prompt"][0]["content"]
    prompt_epoch0_second = dynamic_dataset.get_runtime_sample(0)["_prompt"][0]["content"]
    assert prompt_epoch0_first == prompt_epoch0_second

    prompts = []
    for epoch in range(6):
        dynamic_dataset.set_epoch(epoch)
        runtime_sample = dynamic_dataset.get_runtime_sample(0)
        prompts.append(runtime_sample["_prompt"][0]["content"])
        assert json.loads(runtime_sample["_response"][0]["content"]) == [{"label": 1}]
        assert runtime_sample["_metadata"]["gaze_aug_task"] == task
        assert runtime_sample["_metadata"]["gaze_aug_pair_boxes"] == dataset[0]["_metadata"]["pair_boxes"]
        assert runtime_sample["_metadata"]["gaze_aug_spec"]["operations"] == []

    assert len(set(prompts)) > 1


def test_social_pair_lah_preserves_source_to_target_order(tmp_path: Path):
    pair_boxes = [[0.14, 0.18, 0.32, 0.46], [0.61, 0.22, 0.82, 0.54]]
    dataset, _ = _build_social_pair_dataset(tmp_path, task="lah", pair_boxes=pair_boxes)
    dynamic_dataset = DynamicGazeAugmentedSupervisedDataset(
        dataset,
        _StubProcessor(),
        data_args=DataArguments(gaze_augment=True, gaze_augment_seed=5),
        seed=7,
    )

    runtime_sample = dynamic_dataset.get_runtime_sample(0)
    prompt = runtime_sample["_prompt"][0]["content"]
    source_box = str(format_box_1000(pair_boxes[0]))
    target_box = str(format_box_1000(pair_boxes[1]))

    assert source_box in prompt
    assert target_box in prompt
    assert prompt.index(source_box) < prompt.index(target_box)
    assert runtime_sample["_metadata"]["question_metadata"]["pair_direction"] == "source->target"
    assert runtime_sample["_metadata"]["gaze_aug_pair_boxes"] == pair_boxes


def test_social_pair_missing_metadata_fails_fast(tmp_path: Path):
    dataset, _ = _build_social_pair_dataset(tmp_path, task="laeo", include_metadata=False)
    dynamic_dataset = DynamicGazeAugmentedSupervisedDataset(
        dataset,
        _StubProcessor(),
        data_args=DataArguments(gaze_augment=True),
        seed=7,
    )

    with pytest.raises(ValueError, match="sharegpt_meta|social_pair"):
        dynamic_dataset.get_runtime_sample(0)


def test_question_sampling_is_isolated_from_augmentation_rng(tmp_path: Path):
    dataset, _ = _build_aligned_dataset(tmp_path)
    base_args = dict(gaze_augment=True, gaze_augment_seed=42)
    plain_dataset = DynamicGazeAugmentedSupervisedDataset(
        dataset,
        _StubProcessor(),
        data_args=DataArguments(**base_args),
        seed=7,
    )
    augmented_dataset = DynamicGazeAugmentedSupervisedDataset(
        dataset,
        _StubProcessor(),
        data_args=DataArguments(
            **base_args,
            gaze_bbox_jitter=True,
            gaze_safe_crop=True,
            gaze_safe_crop_p=1.0,
            gaze_hflip=True,
            gaze_hflip_p=1.0,
            gaze_color_jitter=True,
            gaze_color_jitter_p=1.0,
        ),
        seed=7,
    )

    plain_prompt = plain_dataset.get_runtime_sample(0)["_prompt"][0]["content"]
    augmented_prompt = augmented_dataset.get_runtime_sample(0)["_prompt"][0]["content"]
    strip_bbox = lambda text: re.sub(r"\[\d+, \d+, \d+, \d+\]", "[BBOX]", text)

    assert plain_prompt != augmented_prompt
    assert strip_bbox(plain_prompt) == strip_bbox(augmented_prompt)


def test_gaze_geometry_transforms_keep_coordinates_valid():
    rng = __import__("random").Random(3)
    bbox = [0.2, 0.25, 0.45, 0.6]
    gaze_point = [0.75, 0.5]

    jittered_bbox = apply_bbox_jitter(bbox, rng, (-0.1, 0.1))
    assert all(0.0 <= value <= 1.0 for value in jittered_bbox)
    assert jittered_bbox[0] < jittered_bbox[2]
    assert jittered_bbox[1] < jittered_bbox[3]

    crop_result = sample_safe_crop(jittered_bbox, gaze_point, image_size=(120, 80), rng=rng, expand_ratio=0.2)
    assert crop_result is not None
    cropped_bbox, cropped_gaze_point, crop_spec = crop_result
    assert crop_spec["width"] > 0 and crop_spec["height"] > 0
    assert all(0.0 <= value <= 1.0 for value in cropped_bbox)
    assert all(0.0 <= value <= 1.0 for value in cropped_gaze_point)

    flipped_bbox, flipped_gaze_point = apply_horizontal_flip(cropped_bbox, cropped_gaze_point)
    assert flipped_bbox[0] == pytest.approx(1.0 - cropped_bbox[2])
    assert flipped_bbox[2] == pytest.approx(1.0 - cropped_bbox[0])
    assert flipped_gaze_point[0] == pytest.approx(1.0 - cropped_gaze_point[0])


def test_use_dynamic_gaze_augmentation_is_strict_noop_when_disabled():
    data_args = DataArguments(gaze_augment=False)
    assert use_dynamic_gaze_augmentation(data_args, stage="sft", is_train=True) is False


def test_gaze_augment_argument_constraints():
    with pytest.raises(ValueError, match="`gaze_augment` is incompatible with `packing`"):
        validate_gaze_augmentation_args(DataArguments(gaze_augment=True, packing=True), stage="sft", do_train=True)

    with pytest.raises(ValueError, match="`gaze_augment` is incompatible with `streaming`"):
        validate_gaze_augmentation_args(DataArguments(gaze_augment=True, streaming=True), stage="sft", do_train=True)

    with pytest.raises(ValueError, match="only supports the SFT stage"):
        validate_gaze_augmentation_args(DataArguments(gaze_augment=True), stage="pt", do_train=True)

    with pytest.raises(ValueError, match="train `tokenized_path`"):
        validate_gaze_augmentation_args(
            DataArguments(gaze_augment=True, tokenized_path="tokenized/path"),
            stage="sft",
            do_train=True,
        )


def test_gaze_aug_spec_image_application():
    image = Image.new("RGB", (4, 2), color=(255, 255, 255))
    cropped = apply_gaze_aug_spec_to_image(
        image,
        {
            "operations": ["crop", "hflip"],
            "crop": {"left": 1, "top": 0, "width": 2, "height": 2},
        },
    )
    assert cropped.size == (4, 2)


def test_coord_gaze_aug_collator_applies_image_transform(tmp_path: Path):
    image_path = tmp_path / "collator.png"
    image = Image.new("RGB", (3, 1), color=(255, 255, 255))
    image.putpixel((0, 0), (255, 0, 0))
    image.putpixel((2, 0), (0, 0, 255))
    image.save(image_path)

    template = _DummyTemplate()
    data_collator = MultiModalDataCollatorForSeq2Seq(
        template=template,
        tokenizer=_DummyTokenizer(),
        pad_to_multiple_of=1,
        label_pad_token_id=IGNORE_INDEX,
    )
    batch = data_collator(
        [
            {
                "input_ids": [1, 2],
                "attention_mask": [1, 1],
                "labels": [1, 2],
                "images": [str(image_path)],
                "metadata": {
                    "mode": "coord",
                    "gaze_aug_spec": {
                        "operations": ["crop", "hflip"],
                        "crop": {"left": 0, "top": 0, "width": 2, "height": 1},
                    },
                },
            }
        ]
    )

    assert batch["input_ids"].shape == (1, 2)
    assert len(template.mm_plugin.captured_images) == 1
    transformed_image = template.mm_plugin.captured_images[0]
    assert transformed_image.size == image.size
    assert list(transformed_image.getdata()) != list(image.getdata())
