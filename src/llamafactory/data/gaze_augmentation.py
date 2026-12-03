# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

from __future__ import annotations

import ast
import copy
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import numpy as np
from PIL import Image, ImageEnhance, ImageOps
from torch.utils.data import Dataset as TorchDataset

from ..extras import logging
from .social_gaze_prompts import render_social_prompt


if TYPE_CHECKING:
    from ..hparams import DataArguments
    from .processor import SupervisedDatasetProcessor


logger = logging.get_logger(__name__)

_IMAGE_PREFIX_PATTERN = re.compile(r"^((?:<image>\s*)+)")
_Q2_TEMPLATE_NAMES = {
    "INOUT_QUESTIONS",
    "GAZE_QUESTIONS",
    "COORD_PERSON_TEMPLATES",
    "BBOX_PERSON_TEMPLATES",
    "PERSON",
}


def _load_q2_template_literals() -> dict[str, list[str]]:
    repo_root = Path(__file__).resolve().parents[3]
    module_path = repo_root / "qa_generation" / "QA_pairs_q2.py"
    if not module_path.is_file():
        raise FileNotFoundError(f"Cannot find Q2 template source: {module_path}")

    parsed = ast.parse(module_path.read_text(encoding="utf-8"), filename=str(module_path))
    values: dict[str, list[str]] = {}
    for node in parsed.body:
        if not isinstance(node, ast.Assign):
            continue

        for target in node.targets:
            if isinstance(target, ast.Name) and target.id in _Q2_TEMPLATE_NAMES and target.id not in values:
                values[target.id] = ast.literal_eval(node.value)

    missing = sorted(_Q2_TEMPLATE_NAMES.difference(values))
    if missing:
        missing_str = ", ".join(missing)
        raise RuntimeError(f"Failed to load Q2 templates from {module_path}: missing {missing_str}.")

    return values


_Q2_TEMPLATE_LITERALS = _load_q2_template_literals()
INOUT_QUESTIONS = list(_Q2_TEMPLATE_LITERALS["INOUT_QUESTIONS"])
GAZE_QUESTIONS = list(_Q2_TEMPLATE_LITERALS["GAZE_QUESTIONS"])
COORD_PERSON_TEMPLATES = list(_Q2_TEMPLATE_LITERALS["COORD_PERSON_TEMPLATES"])
BBOX_PERSON_TEMPLATES = list(_Q2_TEMPLATE_LITERALS["BBOX_PERSON_TEMPLATES"])
PERSON = list(_Q2_TEMPLATE_LITERALS["PERSON"])
FIXED_GAZE_QUESTION_TEMPLATE = "What is the gaze point of {person_desc}?"
FIXED_COORD_PERSON_TEMPLATE = "the person located at {bbox}"


def use_dynamic_gaze_augmentation(
    data_args: DataArguments,
    stage: str,
    is_train: bool,
) -> bool:
    return bool(data_args.gaze_augment and stage == "sft" and is_train)


def validate_gaze_augmentation_args(
    data_args: DataArguments,
    stage: str,
    do_train: bool,
) -> None:
    if not data_args.gaze_augment:
        return

    if stage != "sft":
        raise ValueError("`gaze_augment` only supports the SFT stage.")

    if data_args.packing:
        raise ValueError("`gaze_augment` is incompatible with `packing`.")

    if data_args.streaming:
        raise ValueError("`gaze_augment` is incompatible with `streaming`.")

    if do_train and data_args.tokenized_path is not None:
        raise ValueError("`gaze_augment` is incompatible with train `tokenized_path`.")


def _replace_person_placeholder(text: str, replacement: str) -> str:
    return text.replace("<PERSON>", replacement).replace("<person>", replacement)


def _choice(rng: random.Random, items: list[str]) -> str:
    return items[rng.randrange(len(items))]


def _clip01(value: float) -> float:
    return min(max(float(value), 0.0), 1.0)


def _round_norm_list(values: list[float]) -> list[float]:
    return [round(float(value), 6) for value in values]


def _parse_range(range_value: str | list[float] | tuple[float, float] | None) -> tuple[float, float] | None:
    if range_value is None:
        return None

    if isinstance(range_value, str):
        parts = [part.strip() for part in range_value.split(",")]
        if len(parts) != 2:
            raise ValueError(f"Invalid range value: {range_value}. Expected `min,max`.")

        return float(parts[0]), float(parts[1])

    if len(range_value) != 2:
        raise ValueError(f"Invalid range value: {range_value}. Expected length 2.")

    return float(range_value[0]), float(range_value[1])


def _normalize_bbox(bbox: list[float] | tuple[float, float, float, float]) -> list[float]:
    if len(bbox) != 4:
        raise ValueError("Bounding box must contain four values.")

    x1, y1, x2, y2 = map(_clip01, bbox)
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Invalid normalized bbox: {bbox}.")

    return [x1, y1, x2, y2]


def _normalize_point(point: list[float] | tuple[float, float]) -> list[float]:
    if len(point) != 2:
        raise ValueError("Point must contain two values.")

    return [_clip01(point[0]), _clip01(point[1])]


def _normalize_inout(value: object) -> float:
    inout = float(value)
    if inout == -1.0:
        return -1.0

    return float(np.clip(inout, 0.0, 1.0))


def format_bbox_qwen(bbox: list[float]) -> str:
    scaled = [int(round(value * 1000)) for value in bbox]
    return f"[{scaled[0]}, {scaled[1]}, {scaled[2]}, {scaled[3]}]"


def format_point_qwen(point: list[float]) -> list[int]:
    return [int(round(point[0] * 1000)), int(round(point[1] * 1000))]


def apply_bbox_jitter(
    bbox: list[float],
    rng: random.Random,
    jitter_range: tuple[float, float],
) -> list[float]:
    x1, y1, x2, y2 = bbox
    width = x2 - x1
    height = y2 - y1
    jitter = [rng.uniform(*jitter_range) for _ in range(4)]
    jittered_bbox = [
        _clip01(x1 - width * jitter[0]),
        _clip01(y1 - height * jitter[1]),
        _clip01(x2 + width * jitter[2]),
        _clip01(y2 + height * jitter[3]),
    ]
    return _normalize_bbox(jittered_bbox)


def apply_horizontal_flip(
    bbox: list[float], gaze_point: Optional[list[float]] = None
) -> tuple[list[float], Optional[list[float]]]:
    x1, y1, x2, y2 = bbox
    flipped_bbox = _normalize_bbox([1.0 - x2, y1, 1.0 - x1, y2])
    flipped_gaze_point = None
    if gaze_point is not None:
        gaze_x, gaze_y = gaze_point
        flipped_gaze_point = _normalize_point([1.0 - gaze_x, gaze_y])

    return flipped_bbox, flipped_gaze_point


def sample_safe_crop(
    bbox: list[float],
    gaze_point: list[float],
    image_size: tuple[int, int],
    rng: random.Random,
    expand_ratio: float,
) -> Optional[tuple[list[float], list[float], dict[str, int]]]:
    image_width, image_height = image_size
    if image_width <= 0 or image_height <= 0:
        return None

    x1, y1, x2, y2 = bbox
    gaze_x, gaze_y = gaze_point
    bbox_px = [x1 * image_width, y1 * image_height, x2 * image_width, y2 * image_height]
    gaze_px = [gaze_x * image_width, gaze_y * image_height]

    safe_min_x = min(bbox_px[0], gaze_px[0])
    safe_min_y = min(bbox_px[1], gaze_px[1])
    safe_max_x = max(bbox_px[2], gaze_px[0])
    safe_max_y = max(bbox_px[3], gaze_px[1])
    safe_width = max(safe_max_x - safe_min_x, 1.0)
    safe_height = max(safe_max_y - safe_min_y, 1.0)

    safe_min_x = max(0.0, safe_min_x - safe_width * expand_ratio)
    safe_min_y = max(0.0, safe_min_y - safe_height * expand_ratio)
    safe_max_x = min(float(image_width), safe_max_x + safe_width * expand_ratio)
    safe_max_y = min(float(image_height), safe_max_y + safe_height * expand_ratio)
    safe_width = max(safe_max_x - safe_min_x, 1.0)
    safe_height = max(safe_max_y - safe_min_y, 1.0)

    min_scale = max(safe_width / image_width, safe_height / image_height)
    min_scale = min(max(min_scale, 1.0 / max(image_width, image_height)), 1.0)
    scale = rng.uniform(min_scale, 1.0)
    crop_width = max(1, min(image_width, int(round(image_width * scale))))
    crop_height = max(1, min(image_height, int(round(image_height * scale))))

    min_left = max(0, int(np.ceil(safe_max_x - crop_width)))
    max_left = min(int(np.floor(safe_min_x)), image_width - crop_width)
    min_top = max(0, int(np.ceil(safe_max_y - crop_height)))
    max_top = min(int(np.floor(safe_min_y)), image_height - crop_height)
    if min_left > max_left or min_top > max_top:
        return None

    crop_left = rng.randint(min_left, max_left)
    crop_top = rng.randint(min_top, max_top)
    crop_spec = {
        "left": crop_left,
        "top": crop_top,
        "width": crop_width,
        "height": crop_height,
    }

    crop_bbox = _normalize_bbox(
        [
            (bbox_px[0] - crop_left) / crop_width,
            (bbox_px[1] - crop_top) / crop_height,
            (bbox_px[2] - crop_left) / crop_width,
            (bbox_px[3] - crop_top) / crop_height,
        ]
    )
    crop_gaze_point = _normalize_point(
        [
            (gaze_px[0] - crop_left) / crop_width,
            (gaze_px[1] - crop_top) / crop_height,
        ]
    )
    return crop_bbox, crop_gaze_point, crop_spec


def _sample_color_jitter_spec(
    rng: random.Random,
    brightness_range: tuple[float, float],
    contrast_range: tuple[float, float],
    saturation_range: tuple[float, float],
    hue_range: tuple[float, float] | None,
) -> dict[str, Any]:
    factors: dict[str, float] = {
        "brightness": rng.uniform(*brightness_range),
        "contrast": rng.uniform(*contrast_range),
        "saturation": rng.uniform(*saturation_range),
    }
    order = list(factors.keys())
    if hue_range is not None:
        factors["hue"] = rng.uniform(*hue_range)
        order.append("hue")

    rng.shuffle(order)
    return {"order": order, **factors}


def _apply_hue(image: Image.Image, hue_factor: float) -> Image.Image:
    hsv_image = np.array(image.convert("HSV"), dtype=np.uint8)
    hsv_image[..., 0] = (hsv_image[..., 0].astype(np.int16) + int(round(hue_factor * 255))) % 256
    return Image.fromarray(hsv_image, mode="HSV").convert("RGB")


def apply_gaze_aug_spec_to_image(image: Image.Image, spec: Optional[dict[str, Any]]) -> Image.Image:
    if spec is None:
        return image

    processed_image = image.convert("RGB")
    original_size = processed_image.size
    for operation in spec.get("operations", []):
        if operation == "crop":
            crop = spec["crop"]
            left = int(crop["left"])
            top = int(crop["top"])
            width = int(crop["width"])
            height = int(crop["height"])
            processed_image = processed_image.crop((left, top, left + width, top + height))
        elif operation == "hflip":
            processed_image = ImageOps.mirror(processed_image)
        elif operation == "color_jitter":
            color_spec = spec["color_jitter"]
            for color_op in color_spec.get("order", []):
                if color_op == "brightness":
                    processed_image = ImageEnhance.Brightness(processed_image).enhance(color_spec[color_op])
                elif color_op == "contrast":
                    processed_image = ImageEnhance.Contrast(processed_image).enhance(color_spec[color_op])
                elif color_op == "saturation":
                    processed_image = ImageEnhance.Color(processed_image).enhance(color_spec[color_op])
                elif color_op == "hue":
                    processed_image = _apply_hue(processed_image, color_spec[color_op])

    if processed_image.size != original_size:
        resampling = Image.Resampling.BICUBIC if hasattr(Image, "Resampling") else Image.BICUBIC
        processed_image = processed_image.resize(original_size, resample=resampling)

    return processed_image


@dataclass
class _GazeAugmentationSettings:
    fixed_question: bool
    bbox_jitter: bool
    bbox_jitter_range: tuple[float, float]
    safe_crop: bool
    safe_crop_p: float
    safe_crop_expand_ratio: float
    hflip: bool
    hflip_p: float
    color_jitter: bool
    color_jitter_p: float
    brightness_range: tuple[float, float]
    contrast_range: tuple[float, float]
    saturation_range: tuple[float, float]
    hue_range: tuple[float, float] | None
    base_seed: int

    @classmethod
    def from_data_args(cls, data_args: DataArguments, fallback_seed: int) -> _GazeAugmentationSettings:
        return cls(
            fixed_question=data_args.gaze_fixed_question,
            bbox_jitter=data_args.gaze_bbox_jitter,
            bbox_jitter_range=_parse_range(data_args.gaze_bbox_jitter_range) or (-0.1, 0.1),
            safe_crop=data_args.gaze_safe_crop,
            safe_crop_p=float(data_args.gaze_safe_crop_p),
            safe_crop_expand_ratio=float(data_args.gaze_safe_crop_expand_ratio),
            hflip=data_args.gaze_hflip,
            hflip_p=float(data_args.gaze_hflip_p),
            color_jitter=data_args.gaze_color_jitter,
            color_jitter_p=float(data_args.gaze_color_jitter_p),
            brightness_range=_parse_range(data_args.gaze_brightness_range) or (0.5, 1.5),
            contrast_range=_parse_range(data_args.gaze_contrast_range) or (0.5, 1.5),
            saturation_range=_parse_range(data_args.gaze_saturation_range) or (0.0, 1.5),
            hue_range=_parse_range(data_args.gaze_hue_range),
            base_seed=data_args.gaze_augment_seed if data_args.gaze_augment_seed is not None else fallback_seed,
        )


@dataclass
class _CanonicalResponse:
    question_type: str
    include_inout: bool
    include_gaze_point: bool
    include_label: bool = False
    inout: float | None = None
    gaze_point: list[float] | None = None
    label: int | None = None


class DynamicGazeAugmentedSupervisedDataset(TorchDataset):
    def __init__(
        self,
        dataset: Any,
        dataset_processor: SupervisedDatasetProcessor,
        data_args: DataArguments,
        seed: int,
    ) -> None:
        self.dataset = dataset
        self.dataset_processor = dataset_processor
        self.settings = _GazeAugmentationSettings.from_data_args(data_args, seed)
        self.epoch = 0
        self._image_size_cache: dict[str, tuple[int, int]] = {}

    def __len__(self) -> int:
        return len(self.dataset)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _get_rng(self, index: int, stream: str) -> random.Random:
        return random.Random(f"{self.settings.base_seed}:{stream}:{self.epoch}:{index}")

    def _get_augmentation_rng(self, index: int) -> random.Random:
        return self._get_rng(index, stream="augmentation")

    def _get_question_rng(self, index: int) -> random.Random:
        return self._get_rng(index, stream="question")

    def _get_image_size(self, image_path: str) -> tuple[int, int]:
        if image_path not in self._image_size_cache:
            with Image.open(image_path) as image:
                self._image_size_cache[image_path] = image.size

        return self._image_size_cache[image_path]

    def _parse_optional_gaze_point(self, gaze_point: Any) -> list[float] | None:
        if gaze_point is None:
            return None

        if not isinstance(gaze_point, list) or len(gaze_point) != 2:
            raise ValueError("Invalid gaze point payload.")

        if max(gaze_point) > 1.0 or min(gaze_point) < 0.0:
            gaze_point = [float(gaze_point[0]) / 1000.0, float(gaze_point[1]) / 1000.0]

        return _normalize_point(gaze_point)

    def _parse_canonical_response(self, content: str) -> _CanonicalResponse:
        payload = json.loads(content)
        if not isinstance(payload, list) or len(payload) != 1 or not isinstance(payload[0], dict):
            raise ValueError("Assistant payload must be a single-item JSON list.")

        item = payload[0]
        keys = set(item.keys())
        if keys == {"gaze_point"}:
            return _CanonicalResponse(
                question_type="gaze",
                include_inout=False,
                include_gaze_point=True,
                gaze_point=self._parse_optional_gaze_point(item["gaze_point"]),
            )

        if keys == {"inout"}:
            return _CanonicalResponse(
                question_type="inout",
                include_inout=True,
                include_gaze_point=False,
                inout=_normalize_inout(item["inout"]),
            )

        if keys == {"inout", "gaze_point"}:
            return _CanonicalResponse(
                question_type="gaze",
                include_inout=True,
                include_gaze_point=True,
                inout=_normalize_inout(item["inout"]),
                gaze_point=self._parse_optional_gaze_point(item["gaze_point"]),
            )

        if keys == {"label"}:
            return _CanonicalResponse(
                question_type="social",
                include_inout=False,
                include_gaze_point=False,
                include_label=True,
                label=int(item["label"]),
            )

        raise ValueError(f"Unsupported assistant payload keys: {sorted(keys)}")

    def _extract_image_prefix(self, content: str) -> str:
        match = _IMAGE_PREFIX_PATTERN.match(content)
        return match.group(1) if match else ""

    def _build_fixed_gaze_question(self, bbox: list[float], image_prefix: str) -> str:
        bbox_text = format_bbox_qwen(bbox)
        person_desc = FIXED_COORD_PERSON_TEMPLATE.format(bbox=bbox_text)
        question = FIXED_GAZE_QUESTION_TEMPLATE.format(person_desc=person_desc)
        return f"{image_prefix}{question}"

    def _build_question(self, rng: random.Random, bbox: list[float], image_prefix: str, question_type: str) -> str:
        if question_type == "gaze" and self.settings.fixed_question:
            return self._build_fixed_gaze_question(bbox, image_prefix)

        bbox_text = format_bbox_qwen(bbox)
        person_template = _choice(rng, COORD_PERSON_TEMPLATES)
        person_ref = _choice(rng, PERSON)
        person_desc = _replace_person_placeholder(person_template.format(bbox=bbox_text), person_ref)
        if question_type == "gaze":
            question_template = _choice(rng, GAZE_QUESTIONS)
        elif question_type == "inout":
            question_template = _choice(rng, INOUT_QUESTIONS)
        else:
            raise ValueError(f"Unsupported question type: {question_type}")

        question = _replace_person_placeholder(question_template, person_desc)
        return f"{image_prefix}{question}"

    def _build_response_content(self, response: _CanonicalResponse) -> str:
        payload: dict[str, Any] = {}
        if response.include_inout:
            payload["inout"] = None if response.inout is None else float(response.inout)
        if response.include_gaze_point:
            payload["gaze_point"] = None if response.gaze_point is None else format_point_qwen(response.gaze_point)
        if response.include_label:
            payload["label"] = None if response.label is None else int(response.label)

        return json.dumps([payload], ensure_ascii=False)

    def _is_supported_example_shape(self, example: dict[str, Any]) -> bool:
        return bool(
            isinstance(example.get("_images"), list)
            and len(example["_images"]) == 1
            and not example.get("_videos")
            and not example.get("_audios")
            and isinstance(example.get("_prompt"), list)
            and len(example["_prompt"]) == 1
            and isinstance(example.get("_response"), list)
            and len(example["_response"]) == 1
        )

    def _get_runtime_mode(self, example: dict[str, Any]) -> str | None:
        if not self._is_supported_example_shape(example):
            return None

        metadata = example.get("_metadata")
        if isinstance(metadata, dict):
            mode = metadata.get("mode")
            if mode in {"coord", "social_pair"}:
                return str(mode)

        response = self._parse_canonical_response(example["_response"][0]["content"])
        if response.question_type == "social":
            raise ValueError(
                'Dynamic gaze augmentation requires `metadata.mode == "social_pair"` for social gaze samples. '
                "Use the *_qwen_sharegpt_meta datasets."
            )

        return None

    def _get_social_pair_boxes(self, metadata: dict[str, Any]) -> list[list[float]]:
        pair_boxes = metadata.get("pair_boxes")
        if not isinstance(pair_boxes, list) or len(pair_boxes) != 2:
            raise ValueError("Social gaze augmentation requires two `pair_boxes` entries in metadata.")

        return [_normalize_bbox(pair_boxes[0]), _normalize_bbox(pair_boxes[1])]

    def _build_coord_runtime_sample(self, example: dict[str, Any], index: int) -> dict[str, Any]:
        metadata = copy.deepcopy(example["_metadata"])
        image_path = example["_images"][0]
        if not isinstance(image_path, str):
            raise ValueError("Dynamic gaze augmentation currently expects image paths.")

        image_size = self._get_image_size(image_path)
        bbox = _normalize_bbox(metadata["head_bbox"])
        response = self._parse_canonical_response(example["_response"][0]["content"])
        aug_rng = self._get_augmentation_rng(index)
        question_rng = self._get_question_rng(index)

        augmented_bbox = bbox[:]
        augmented_gaze_point = response.gaze_point[:] if response.gaze_point is not None else None
        spec: dict[str, Any] = {"version": 1, "operations": []}

        if self.settings.bbox_jitter:
            augmented_bbox = apply_bbox_jitter(augmented_bbox, aug_rng, self.settings.bbox_jitter_range)
            spec["bbox_jitter"] = {"bbox": _round_norm_list(augmented_bbox)}

        if (
            augmented_gaze_point is not None
            and self.settings.safe_crop
            and aug_rng.random() < self.settings.safe_crop_p
        ):
            crop_result = sample_safe_crop(
                augmented_bbox,
                augmented_gaze_point,
                image_size=image_size,
                rng=aug_rng,
                expand_ratio=self.settings.safe_crop_expand_ratio,
            )
            if crop_result is not None:
                augmented_bbox, augmented_gaze_point, crop_spec = crop_result
                spec["operations"].append("crop")
                spec["crop"] = crop_spec

        if self.settings.hflip and aug_rng.random() < self.settings.hflip_p:
            augmented_bbox, augmented_gaze_point = apply_horizontal_flip(augmented_bbox, augmented_gaze_point)
            spec["operations"].append("hflip")

        if self.settings.color_jitter and aug_rng.random() < self.settings.color_jitter_p:
            spec["operations"].append("color_jitter")
            spec["color_jitter"] = _sample_color_jitter_spec(
                aug_rng,
                brightness_range=self.settings.brightness_range,
                contrast_range=self.settings.contrast_range,
                saturation_range=self.settings.saturation_range,
                hue_range=self.settings.hue_range,
            )

        image_prefix = self._extract_image_prefix(example["_prompt"][0]["content"])
        response.gaze_point = augmented_gaze_point
        example["_prompt"][0]["content"] = self._build_question(
            question_rng,
            augmented_bbox,
            image_prefix,
            question_type=response.question_type,
        )
        example["_response"][0]["content"] = self._build_response_content(response)

        metadata["head_bbox_jittered"] = _round_norm_list(augmented_bbox)
        metadata["gaze_aug_applied"] = True
        metadata["gaze_aug_epoch"] = self.epoch
        metadata["gaze_aug_question_type"] = response.question_type
        metadata["gaze_aug_head_bbox"] = _round_norm_list(augmented_bbox)
        metadata["gaze_aug_gaze_point"] = (
            _round_norm_list(augmented_gaze_point) if augmented_gaze_point is not None else None
        )
        if response.inout is not None:
            metadata["gaze_aug_inout"] = float(response.inout)
        metadata["gaze_aug_source_bbox"] = "head_bbox"
        metadata["gaze_aug_spec"] = spec
        example["_metadata"] = metadata
        return example

    def _build_social_runtime_sample(self, example: dict[str, Any], index: int) -> dict[str, Any]:
        metadata = copy.deepcopy(example["_metadata"])
        response = self._parse_canonical_response(example["_response"][0]["content"])
        if response.question_type != "social" or not response.include_label:
            raise ValueError('Social gaze augmentation expects a `[{"label": ...}]` assistant payload.')

        task = metadata.get("task")
        if task not in {"laeo", "lah", "sa"}:
            raise ValueError(f"Unsupported social gaze task: {task}")

        pair_boxes = self._get_social_pair_boxes(metadata)
        question_rng = self._get_question_rng(index)
        prompt = render_social_prompt(task, pair_boxes[0], pair_boxes[1], rng=question_rng)
        image_prefix = self._extract_image_prefix(example["_prompt"][0]["content"])
        example["_prompt"][0]["content"] = f"{image_prefix}{prompt}"
        example["_response"][0]["content"] = self._build_response_content(response)

        metadata["gaze_aug_applied"] = True
        metadata["gaze_aug_epoch"] = self.epoch
        metadata["gaze_aug_task"] = task
        metadata["gaze_aug_pair_boxes"] = [_round_norm_list(box) for box in pair_boxes]
        metadata["gaze_aug_spec"] = {"version": 1, "operations": []}
        example["_metadata"] = metadata
        return example

    def get_runtime_sample(self, index: int) -> dict[str, Any]:
        example = copy.deepcopy(self.dataset[int(index)])
        runtime_mode = self._get_runtime_mode(example)
        if runtime_mode is None:
            return example

        if runtime_mode == "social_pair":
            return self._build_social_runtime_sample(example, int(index))

        try:
            return self._build_coord_runtime_sample(example, int(index))
        except Exception as exc:
            logger.warning_rank0_once(f"Skip dynamic gaze augmentation for unsupported sample: {exc}")
            return copy.deepcopy(self.dataset[int(index)])

    def __getitem__(self, index: int) -> dict[str, Any]:
        runtime_sample = self.get_runtime_sample(index)
        model_input = self.dataset_processor.preprocess_single_example(
            prompt=runtime_sample["_prompt"],
            response=runtime_sample["_response"],
            system=runtime_sample.get("_system", ""),
            tools=runtime_sample.get("_tools", ""),
            images=runtime_sample.get("_images") or [],
            videos=runtime_sample.get("_videos") or [],
            audios=runtime_sample.get("_audios") or [],
            metadata=runtime_sample.get("_metadata"),
        )
        if model_input is None:
            raise ValueError(f"Dynamic gaze augmentation produced an invalid example at index {index}.")

        return model_input
