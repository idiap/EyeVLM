# Copyright 2025 the LlamaFactory team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
# Modified by Idiap Research Institute for EyeVLM.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import base64
import gc
import io
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import fire
import yaml
from datasets import load_dataset
from PIL import Image, ImageDraw
from transformers import Seq2SeqTrainingArguments


try:
    import av
except ImportError:
    av = None

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"

for path in (str(REPO_ROOT), str(SRC_DIR), str(SCRIPTS_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

from eval_bleu_rouge import compute_metrics

from inference.incontext_policy import resolve_incontext_image
from llamafactory.data import get_dataset, get_template_and_fix_tokenizer
from llamafactory.extras.constants import IGNORE_INDEX as IGNORE_INDEX
from llamafactory.extras.misc import get_device_count
from llamafactory.extras.packages import is_vllm_available
from llamafactory.hparams import get_infer_args
from llamafactory.model import load_tokenizer
from vllm_mig_uuid_patch import maybe_patch_vllm_for_mig_uuid


if is_vllm_available():
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
else:
    LLM = None
    SamplingParams = None
    LoRARequest = None


try:
    from transformers import Qwen3VLTextConfig  # type: ignore[attr-defined]

    if not hasattr(Qwen3VLTextConfig, "tie_word_embeddings"):
        _orig_qwen3vl_text_init = Qwen3VLTextConfig.__init__

        def _patched_qwen3vl_text_init(self, *args, **kwargs):
            _orig_qwen3vl_text_init(self, *args, **kwargs)
            if not hasattr(self, "tie_word_embeddings"):
                self.tie_word_embeddings = False

        Qwen3VLTextConfig.__init__ = _patched_qwen3vl_text_init
except (ImportError, AttributeError):
    pass


NON_QWEN_COORD_NOTE = "You MUST output normalized coordinates as float values between 0.0 and 1.0."
INCONTEXT_DATASET_KEY_MAPPING = {
    "gazefollow": "example_gazefollow",
    "vat": "example_vat",
    "childplay": "example_childplay",
}


@dataclass
class VllmRuntime:
    """Holds the initialized components for a vLLM inference run."""

    model_args: Any
    data_args: Any
    generating_args: Any
    tokenizer_module: dict[str, Any]
    tokenizer: Any
    template_obj: Any
    llm: Any
    train_dataset: Any
    sampling_params: Any
    lora_request: Any
    engine_args: dict[str, Any]
    model_preparation_start_time: float


def ensure_parent_dir(path: str) -> None:
    """Create the parent directory of a file path when needed."""
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)


def draw_bbox_on_image(
    image_path: str,
    bbox: list[float],
    box_color: str = "red",
    line_width: int = 3,
) -> Image.Image:
    """Draw a normalized bounding box on an image."""
    img = Image.open(image_path).convert("RGB")
    width, height = img.size

    x_min = int(bbox[0] * width)
    y_min = int(bbox[1] * height)
    x_max = int(bbox[2] * width)
    y_max = int(bbox[3] * height)

    draw = ImageDraw.Draw(img)
    draw.rectangle([x_min, y_min, x_max, y_max], outline=box_color, width=line_width)
    return img


def need_video_kwargs(template: str) -> bool:
    """Return whether the template requires extra vLLM video metadata."""
    return any(name in template for name in ["qwen3_vl", "glm4v"])


def build_limit_mm_per_prompt(template_obj: Any, template: str, max_images: int) -> dict[str, int]:
    """Build a safe per-prompt multimodal limit config for vLLM."""
    plugin_name = template_obj.mm_plugin.__class__.__name__
    template_name = template.lower()
    if plugin_name == "InternVLPlugin" or "intern_vl" in template_name or "internvl" in template_name:
        return {"image": max_images, "video": 0, "audio": 0}

    return {"image": max_images, "video": 2, "audio": 2}


def count_text_tokens(tokenizer: Any, text: str | None) -> int:
    """Count tokenizer tokens for plain text without special tokens."""
    if not text:
        return 0
    try:
        return len(tokenizer.encode(text, add_special_tokens=False))
    except Exception:
        return -1


def count_generated_tokens(generation_output: Any, tokenizer: Any) -> int:
    """Count generated tokens from one vLLM output."""
    token_ids = getattr(generation_output, "token_ids", None)
    if token_ids is not None:
        return len(token_ids)

    text = getattr(generation_output, "text", None)
    return count_text_tokens(tokenizer, text)


def _to_list(value: Any) -> list[Any]:
    """Normalize a value to a list for debug logging."""
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


def _describe_image_item(item: Any) -> dict[str, Any]:
    """Describe an image-like object for debug output."""
    info: dict[str, Any] = {"python_type": type(item).__name__}

    if isinstance(item, str):
        info["source"] = item
        if os.path.exists(item):
            try:
                with Image.open(item) as img:
                    info["width"] = int(img.width)
                    info["height"] = int(img.height)
                    info["mode"] = img.mode
            except Exception as err:
                info["open_error"] = str(err)
        else:
            info["exists"] = False
        return info

    if isinstance(item, Image.Image):
        info["width"] = int(item.width)
        info["height"] = int(item.height)
        info["mode"] = item.mode
        return info

    shape = getattr(item, "shape", None)
    if shape is not None:
        info["shape"] = list(shape)
        dtype = getattr(item, "dtype", None)
        if dtype is not None:
            info["dtype"] = str(dtype)

    return info


def describe_images(images: Any) -> list[dict[str, Any]]:
    """Describe an image collection for debug logging."""
    return [_describe_image_item(item) for item in _to_list(images)]


def get_hf_processor_mm_token_stats(
    tokenizer: Any,
    processor: Any,
    prompt_token_ids: list[int],
    multi_modal_data: Any,
) -> tuple[int | None, int | None, str | None]:
    """Estimate multimodal-expanded prompt length using the HF processor."""
    if processor is None:
        return None, None, "processor is None"

    if multi_modal_data is None or "image" not in multi_modal_data:
        return None, None, "no image multimodal data"

    try:
        prompt_text = tokenizer.decode(prompt_token_ids, skip_special_tokens=False)
        images = multi_modal_data["image"]
        outputs = processor(text=prompt_text, images=images, return_tensors="pt")
        input_ids = outputs.get("input_ids", None)
        if input_ids is None:
            return None, None, "processor output has no input_ids"

        total_len = int(input_ids.shape[-1])
        text_len = int(len(prompt_token_ids))
        mm_len = max(total_len - text_len, 0)
        return total_len, mm_len, None
    except Exception as err:
        return None, None, str(err)


def build_mm_debug_record(
    *,
    sample_index: int,
    model_name_or_path: str,
    template: str,
    sys_prompt_name: str | None,
    use_system_prompt: bool,
    system_prompt: str | None,
    user_prompt_for_debug: str | None,
    prompt_token_ids: list[int],
    tokenizer: Any,
    processor: Any,
    raw_images: Any,
    multi_modal_data: Any,
    max_model_len: int,
) -> dict[str, Any]:
    """Build a serializable multimodal debug record."""
    decoded_prompt = tokenizer.decode(prompt_token_ids, skip_special_tokens=False)
    total_len, mm_len, mm_err = get_hf_processor_mm_token_stats(
        tokenizer=tokenizer,
        processor=processor,
        prompt_token_ids=prompt_token_ids,
        multi_modal_data=multi_modal_data,
    )

    image_processor = getattr(processor, "image_processor", None) if processor is not None else None
    processor_info = {
        "processor_class": type(processor).__name__ if processor is not None else None,
        "image_processor_class": type(image_processor).__name__ if image_processor is not None else None,
        "image_processor_aspect_ratio_setting": (
            getattr(image_processor, "aspect_ratio_setting", None) if image_processor is not None else None
        ),
        "image_processor_crop_size": getattr(image_processor, "crop_size", None) if image_processor else None,
        "image_processor_size": getattr(image_processor, "size", None) if image_processor else None,
        "processor_patch_size": getattr(processor, "patch_size", None) if processor is not None else None,
        "processor_num_additional_image_tokens": (
            getattr(processor, "num_additional_image_tokens", None) if processor is not None else None
        ),
    }

    mm_images = None
    if isinstance(multi_modal_data, dict) and "image" in multi_modal_data:
        mm_images = multi_modal_data["image"]

    return {
        "sample_index": sample_index,
        "model_name_or_path": model_name_or_path,
        "template": template,
        "sys_prompt_name": sys_prompt_name,
        "use_system_prompt": bool(use_system_prompt),
        "max_model_len": int(max_model_len),
        "system_prompt_text": system_prompt,
        "system_prompt_chars": len(system_prompt) if system_prompt else 0,
        "system_prompt_token_count": count_text_tokens(tokenizer, system_prompt),
        "user_prompt_text": user_prompt_for_debug,
        "user_prompt_chars": len(user_prompt_for_debug) if user_prompt_for_debug else 0,
        "user_prompt_token_count": count_text_tokens(tokenizer, user_prompt_for_debug),
        "text_prompt_token_count": len(prompt_token_ids),
        "decoded_prompt_chars": len(decoded_prompt),
        "decoded_prompt_preview": decoded_prompt[:400],
        "raw_images": describe_images(raw_images),
        "regularized_images": describe_images(mm_images),
        "hf_processor_total_token_count": total_len,
        "hf_processor_estimated_mm_token_count": mm_len,
        "hf_processor_error": mm_err,
        "processor_info": processor_info,
    }


def load_system_prompt(sys_prompt_file: str, prompt_name: str) -> str:
    """Load a system prompt from YAML and resolve `${prompt.xxx}` references."""
    with open(sys_prompt_file, encoding="utf-8") as file:
        config = yaml.safe_load(file)

    prompts = config.get("prompt", {})
    if prompt_name not in prompts:
        raise ValueError(f"Prompt '{prompt_name}' not found in {sys_prompt_file}")

    def resolve_references(text: str, max_depth: int = 10) -> str:
        if not isinstance(text, str) or "${prompt." not in text or max_depth <= 0:
            return text

        def replacer(match: re.Match[str]) -> str:
            var_name = match.group(1)
            if var_name in prompts:
                return resolve_references(str(prompts[var_name]), max_depth - 1)
            return match.group(0)

        return re.sub(r"\$\{prompt\.(\w+)\}", replacer, text)

    return resolve_references(prompts[prompt_name]).strip()


def is_incontext_prompt(prompt_name: str) -> bool:
    """Return whether the prompt is PrInContext-CoT (system prompt plus in-context examples)."""
    return prompt_name == "PrInContext-CoT"


def is_qwen_template(template: str) -> bool:
    """Return whether the template should use Qwen-style 0-1000 coordinates."""
    return "qwen" in template.lower()


def use_text_only_incontext_examples(template: str) -> bool:
    """Return whether in-context examples should omit images for the given template."""
    return template.lower() in {"llava_next", "intern_vl"}


def use_single_incontext_example(template: str) -> bool:
    """Return whether only one in-context example should be kept for the given template."""
    return template.lower() == "llava_next"


def strip_image_placeholders(text: str) -> str:
    """Remove multimodal placeholder tokens from a prompt while preserving the text portion."""
    text = re.sub(r"<image>\s*", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def format_text_only_incontext_prompt(
    mode: str,
    head_bbox: list[float] | None = None,
    template: str = "",
    use_qwen_coord_scale: bool | None = None,
) -> str:
    """Build a text-only fallback prompt for in-context examples."""
    if mode == "coord" and head_bbox is not None:
        use_qwen_coords = use_qwen_coord_scale if use_qwen_coord_scale is not None else is_qwen_template(template)
        if use_qwen_coords:
            x_min = int(head_bbox[0] * 1000)
            y_min = int(head_bbox[1] * 1000)
            x_max = int(head_bbox[2] * 1000)
            y_max = int(head_bbox[3] * 1000)
        else:
            x_min = round(head_bbox[0], 3)
            y_min = round(head_bbox[1], 3)
            x_max = round(head_bbox[2], 3)
            y_max = round(head_bbox[3], 3)

        return f"Head bounding box: [{x_min}, {y_min}, {x_max}, {y_max}]"

    if mode == "bbox":
        return "The person's head is enclosed by a red bounding box."

    return ""


def build_text_only_incontext_user_text(
    text: str | None,
    mode: str | None = None,
    head_bbox: list[float] | None = None,
    template: str = "",
    use_qwen_coord_scale: bool | None = None,
) -> str:
    """Convert an image-grounded example prompt into a text-only variant."""
    if text:
        stripped = strip_image_placeholders(text)
        if stripped:
            return stripped

    if mode is not None:
        return format_text_only_incontext_prompt(
            mode,
            head_bbox,
            template,
            use_qwen_coord_scale=use_qwen_coord_scale,
        )

    return ""


def append_non_qwen_coord_note(prompt: str | None, is_non_qwen: bool) -> str | None:
    """Append the normalized-coordinate note to a user prompt when needed."""
    if not prompt or not is_non_qwen:
        return prompt

    prompt = prompt.strip()
    if NON_QWEN_COORD_NOTE in prompt:
        return prompt

    return f"{prompt}\n{NON_QWEN_COORD_NOTE}"


def format_normalized_coord_value(value: float) -> str:
    """Format one normalized coordinate in a compact float representation."""
    text = f"{value:.3f}".rstrip("0").rstrip(".")
    if "." not in text:
        text = f"{text}.0"
    if text == "-0.0":
        return "0.0"
    return text


def normalize_coord_value(value: float, scale: float = 1000.0) -> float:
    """Normalize a coordinate value to [0, 1] if it appears to be pixel-style."""
    if abs(value) > 1.0:
        return value / scale
    return value


def format_normalized_coord_list(values: list[float]) -> str:
    """Format a normalized coordinate list."""
    return "[" + ", ".join(format_normalized_coord_value(value) for value in values) + "]"


def normalize_bbox_text(
    text: str | None,
    bbox: list[float] | None = None,
    scale: float = 1000.0,
) -> str | None:
    """Normalize the first 4-value bounding-box coordinate list inside a prompt."""
    if not text:
        return text

    pattern = r"\[\s*(-?\d*\.?\d+)\s*,\s*(-?\d*\.?\d+)\s*,\s*(-?\d*\.?\d+)\s*,\s*(-?\d*\.?\d+)\s*\]"
    match = re.search(pattern, text)
    if match is None:
        return text

    if bbox is not None and len(bbox) == 4:
        normalized_values = [float(value) for value in bbox]
    else:
        raw_values = [float(match.group(index)) for index in range(1, 5)]
        normalized_values = [normalize_coord_value(value, scale=scale) for value in raw_values]

    replacement = format_normalized_coord_list(normalized_values)
    return re.sub(pattern, replacement, text, count=1)


def normalize_response_coord_text(text: str | None, scale: float = 1000.0) -> str | None:
    """Normalize gaze-point-like coordinate fields inside a JSON-ish response string."""
    if not text:
        return text

    def replacer(match: re.Match[str]) -> str:
        values = [float(match.group(2)), float(match.group(3))]
        normalized_values = [normalize_coord_value(value, scale=scale) for value in values]
        return f'"{match.group(1)}": {format_normalized_coord_list(normalized_values)}'

    return re.sub(
        r'"(gaze_point|entity_coord)"\s*:\s*\[\s*(-?\d*\.?\d+)\s*,\s*(-?\d*\.?\d+)\s*\]',
        replacer,
        text,
    )


def normalize_user_prompt_for_non_qwen(
    text: str | None,
    mode: str | None = None,
    head_bbox: list[float] | None = None,
    head_bbox_jittered: list[float] | None = None,
) -> str | None:
    """Normalize a coord-mode user prompt to use [0, 1] coordinates."""
    if not text:
        return text
    if mode != "coord":
        return text
    return normalize_bbox_text(text, bbox=head_bbox_jittered or head_bbox)


def normalize_incontext_example_user_text(
    text: str | None,
    mode: str | None = None,
    head_bbox: list[float] | None = None,
    head_bbox_jittered: list[float] | None = None,
    template: str = "",
    text_only: bool = False,
) -> str:
    """Normalize an in-context example user prompt for non-Qwen prompting."""
    bbox = head_bbox_jittered or head_bbox
    if text_only:
        normalized_text = build_text_only_incontext_user_text(text, mode, head_bbox, template)
    else:
        normalized_text = text or ""

    return normalize_user_prompt_for_non_qwen(normalized_text, mode, head_bbox=bbox, head_bbox_jittered=bbox) or ""


def scale_gaze_points_in_text(text: str, scale: int = 1000) -> str:
    """Scale `[0, 1]` gaze coordinates inside example JSON text."""

    def replacer(match: re.Match[str]) -> str:
        x_scaled = int(float(match.group(1)) * scale)
        y_scaled = int(float(match.group(2)) * scale)
        return f'"gaze_point": [{x_scaled}, {y_scaled}]'

    return re.sub(
        r'"gaze_point"\s*:\s*\[\s*([\d.]+)\s*,\s*([\d.]+)\s*\]',
        replacer,
        text,
    )


def resolve_incontext_example_key(dataset_name: str | None) -> str:
    """Resolve the in-context example key from the test dataset name."""
    if not dataset_name:
        raise ValueError("dataset is required to resolve dataset-specific in-context examples.")

    for name in iter_dataset_names(dataset_name):
        normalized_name = name.lower()
        for dataset_keyword, example_key in INCONTEXT_DATASET_KEY_MAPPING.items():
            if dataset_keyword in normalized_name:
                return example_key

    supported = ", ".join(sorted(INCONTEXT_DATASET_KEY_MAPPING))
    raise ValueError(
        f"Failed to resolve dataset-specific in-context examples for dataset '{dataset_name}'. "
        f"Supported dataset keywords: {supported}."
    )


def load_incontext_example_items(
    incontext_file: str,
    dataset_name: str | None,
    num_examples: int,
) -> tuple[str, list[dict[str, Any]]]:
    """Load in-context examples for a dataset; raise if the key is missing."""
    with open(incontext_file, encoding="utf-8") as file:
        incontext_data = json.load(file)

    example_key = resolve_incontext_example_key(dataset_name)
    if example_key not in incontext_data:
        raise ValueError(f"{incontext_file} must contain top-level key '{example_key}' for dataset '{dataset_name}'.")

    examples = incontext_data[example_key]
    if not isinstance(examples, list):
        raise ValueError(f"Top-level key '{example_key}' in {incontext_file} must map to a list.")

    if len(examples) < num_examples:
        raise ValueError(
            f"{incontext_file} key '{example_key}' must contain at least {num_examples} examples, got {len(examples)}."
        )

    return example_key, examples


def resolve_incontext_text_keys(example_key: str, num_examples: int) -> tuple[str, str | None]:
    """Resolve the text example key from the dataset example key."""
    if not example_key.startswith("example_"):
        raise ValueError(f"Unsupported in-context example key: {example_key}.")

    dataset_suffix = example_key.removeprefix("example_")
    example1_text_key = f"example1_{dataset_suffix}"
    example2_text_key = f"example2_{dataset_suffix}" if num_examples > 1 else None
    return example1_text_key, example2_text_key


def load_incontext_examples(
    sys_prompt_file: str,
    incontext_file: str,
    template: str,
    mode: str,
    dataset_name: str | None = None,
    num_examples: int = 2,
    use_qwen_coord_scale: bool | None = None,
) -> dict[str, Any]:
    """Load explicit in-context examples for a dataset and normalize them for the target model."""
    if num_examples < 1:
        raise ValueError(f"num_examples must be at least 1, got {num_examples}.")

    example_key, examples = load_incontext_example_items(
        incontext_file=incontext_file,
        dataset_name=dataset_name,
        num_examples=num_examples,
    )

    with open(sys_prompt_file, encoding="utf-8") as file:
        config = yaml.safe_load(file)
    prompts = config.get("prompt", {})

    example1_text_key, example2_text_key = resolve_incontext_text_keys(example_key, num_examples)
    example1_text = prompts.get(example1_text_key, "")
    if not example1_text:
        raise ValueError(f"{sys_prompt_file} must define prompt key '{example1_text_key}'.")

    example2_text = None
    if num_examples > 1 and example2_text_key is not None:
        example2_text = prompts.get(example2_text_key, "")
        if not example2_text:
            raise ValueError(f"{sys_prompt_file} must define prompt key '{example2_text_key}' when num_examples > 1.")

    use_qwen_coords = use_qwen_coord_scale if use_qwen_coord_scale is not None else is_qwen_template(template)
    if use_qwen_coords:
        example1_text = scale_gaze_points_in_text(example1_text, scale=1000)
        if example2_text is not None:
            example2_text = scale_gaze_points_in_text(example2_text, scale=1000)

    def _resolve_image(path: str) -> str:
        return resolve_incontext_image(path, incontext_file)

    result = {
        "example_key": example_key,
        "example1_text_key": example1_text_key,
        "example1_image_path": _resolve_image(examples[0]["image"]),
        "example1_head_bbox": examples[0]["head_bbox"],
        "example1_text": example1_text.strip(),
        "mode": mode,
    }
    if num_examples > 1 and example2_text is not None:
        result.update(
            {
                "example2_text_key": example2_text_key,
                "example2_image_path": _resolve_image(examples[1]["image"]),
                "example2_head_bbox": examples[1]["head_bbox"],
                "example2_text": example2_text.strip(),
            }
        )

    return result


def parse_json_from_text(text: str) -> list[dict[str, Any]]:
    """Extract a JSON object or array from model output text."""
    json_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?\s*```", text, re.DOTALL)
    if json_match:
        try:
            return json.loads(json_match.group(1).strip())
        except json.JSONDecodeError:
            pass

    json_match = re.search(r"\[\s*\{.*?\}\s*\]", text, re.DOTALL)
    if json_match:
        try:
            return json.loads(json_match.group(0))
        except json.JSONDecodeError:
            pass

    json_match = re.search(r"\{.*?\}", text, re.DOTALL)
    if json_match:
        try:
            result = json.loads(json_match.group(0))
            return [result] if isinstance(result, dict) else []
        except json.JSONDecodeError:
            pass

    return []


def format_user_prompt(
    mode: str,
    head_bbox: list[float] | None = None,
    template: str = "",
    use_qwen_coord_scale: bool | None = None,
) -> str:
    """Format the user prompt for coord or bbox mode."""
    if mode == "coord":
        if head_bbox is None:
            raise ValueError("head_bbox is required for coord mode.")

        use_qwen_coords = use_qwen_coord_scale if use_qwen_coord_scale is not None else is_qwen_template(template)
        if use_qwen_coords:
            x_min = int(head_bbox[0] * 1000)
            y_min = int(head_bbox[1] * 1000)
            x_max = int(head_bbox[2] * 1000)
            y_max = int(head_bbox[3] * 1000)
        else:
            x_min, y_min, x_max, y_max = head_bbox

        return f"<image>[{x_min}, {y_min}, {x_max}, {y_max}]"

    if mode == "bbox":
        return "<image>"

    raise ValueError(f"Unknown mode: {mode}")


def format_user_prompt_with_template(
    mode: str,
    head_bbox: list[float] | None,
    template: str,
    user_prompt_template: str | None,
    use_qwen_coord_scale: bool | None = None,
) -> str:
    """Build the user prompt from an explicit template; keep the default input when it is empty."""
    if not user_prompt_template:
        return format_user_prompt(mode, head_bbox, template, use_qwen_coord_scale=use_qwen_coord_scale)

    if mode not in {"coord", "bbox"}:
        raise ValueError(f"Unknown mode: {mode}")
    if head_bbox is None:
        raise ValueError("head_bbox is required when user_prompt_template is set.")

    use_qwen_coords = use_qwen_coord_scale if use_qwen_coord_scale is not None else is_qwen_template(template)
    if use_qwen_coords:
        x1 = int(head_bbox[0] * 1000)
        y1 = int(head_bbox[1] * 1000)
        x2 = int(head_bbox[2] * 1000)
        y2 = int(head_bbox[3] * 1000)
    else:
        x1, y1, x2, y2 = head_bbox

    # The CLI may pass only the question text; add the image placeholder here.
    prompt_template = user_prompt_template.strip()
    if "<image>" not in prompt_template:
        prompt_template = f"<image>{prompt_template}"

    try:
        return prompt_template.format(x1=x1, y1=y1, x2=x2, y2=y2)
    except KeyError as exc:
        raise ValueError("user_prompt_template only supports placeholders {x1}, {y1}, {x2}, {y2}.") from exc


def is_model_from_saves(model_name_or_path: str) -> bool:
    """Check whether the model path points to a local `./saves` checkpoint."""
    normalized_path = model_name_or_path.strip().replace("\\", "/")
    if normalized_path.startswith("saves/") or normalized_path.startswith("./saves/"):
        return True

    if os.path.exists(model_name_or_path):
        abs_path = os.path.abspath(model_name_or_path).replace("\\", "/")
        return "/saves/" in abs_path

    return False


def load_dataset_info(dataset_dir: str) -> tuple[str, dict[str, Any]]:
    """Load `dataset_info.json` from a dataset directory."""
    dataset_info_path = os.path.join(dataset_dir, "dataset_info.json")
    with open(dataset_info_path, encoding="utf-8") as file:
        dataset_info = json.load(file)
    return dataset_info_path, dataset_info


def iter_dataset_names(dataset_name: str) -> list[str]:
    """Split comma-separated dataset names."""
    return [name.strip() for name in dataset_name.split(",") if name.strip()]


def resolve_train_dataset_name(name: str, dataset_info: dict[str, Any]) -> str | None:
    """Resolve a test/val dataset name to its corresponding train dataset name."""
    candidates = []
    if "_test_" in name:
        candidates.append(name.replace("_test_", "_train_", 1))
    if "_val_" in name:
        candidates.append(name.replace("_val_", "_train_", 1))
    if "_dev_" in name:
        candidates.append(name.replace("_dev_", "_train_", 1))
    if "_eval_" in name:
        candidates.append(name.replace("_eval_", "_train_", 1))
    if "_train_" in name:
        candidates.append(name)

    deduped = []
    for candidate in candidates:
        if candidate not in deduped:
            deduped.append(candidate)

    for candidate in deduped:
        if candidate in dataset_info:
            return candidate
    return None


def resolve_media_path(path: str, media_dir: str | os.PathLike[str]) -> str:
    """Resolve an image path like LLaMA-Factory does: join it with `media_dir` when that file exists.

    Released data files store image paths relative to the data directory (e.g. ``raw/gazefollow_extended/...``);
    absolute paths are returned unchanged.
    """
    if not isinstance(path, str) or os.path.isabs(path):
        return path
    candidate = os.path.join(media_dir, path)
    return candidate if os.path.isfile(candidate) else path


def resolve_item_images(items: list[dict[str, Any]], media_dir: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """Resolve the `images` entries of raw dataset items against `media_dir` (in place)."""
    for item in items:
        images = item.get("images")
        if isinstance(images, list):
            item["images"] = [resolve_media_path(path, media_dir) for path in images]
        elif isinstance(images, str):
            item["images"] = resolve_media_path(images, media_dir)
    return items


def load_dataset_head(file_path: str, num_samples: int) -> list[dict[str, Any]]:
    """Load the first `num_samples` items from a dataset file, resolving relative image paths."""
    return resolve_item_images(_read_dataset_head(file_path, num_samples), os.path.dirname(os.path.abspath(file_path)))


def _read_dataset_head(file_path: str, num_samples: int) -> list[dict[str, Any]]:
    """Read the first `num_samples` items from a dataset file."""
    if num_samples <= 0:
        return []

    if file_path.endswith(".jsonl"):
        items = []
        with open(file_path, encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue
                items.append(json.loads(line))
                if len(items) >= num_samples:
                    break
        return items

    try:
        stream = load_dataset("json", data_files=file_path, split="train", streaming=True)
        items = []
        for item in stream:
            items.append(dict(item))
            if len(items) >= num_samples:
                break
        return items
    except Exception:
        with open(file_path, encoding="utf-8") as file:
            items = json.load(file)
        return items[:num_samples]


def extract_first_user_assistant_turns(item: dict[str, Any]) -> tuple[str, str]:
    """Extract the first user turn and first assistant turn from ShareGPT-like data."""
    conversations = item.get("conversations") or item.get("messages") or []
    user_text = ""
    assistant_text = ""
    seen_user = False

    for turn in conversations:
        role = (turn.get("from") or turn.get("role") or "").lower()
        text = turn.get("value", turn.get("content", ""))
        if not isinstance(text, str):
            continue

        if role in {"human", "user"} and not seen_user:
            user_text = text.strip()
            seen_user = True
            continue

        if role in {"gpt", "assistant"} and seen_user:
            assistant_text = text.strip()
            break

    return user_text, assistant_text


def load_auto_incontext_examples(dataset_name: str, dataset_dir: str, num_examples: int = 2) -> list[dict[str, Any]]:
    """Load few-shot examples from the corresponding train dataset(s)."""
    dataset_info_path, dataset_info = load_dataset_info(dataset_dir)
    examples: list[dict[str, Any]] = []

    for name in iter_dataset_names(dataset_name):
        train_name = resolve_train_dataset_name(name, dataset_info)
        if train_name is None:
            print(f"[Auto in-context] Skip '{name}': failed to resolve a matching train dataset.")
            continue

        file_name = dataset_info[train_name]["file_name"]
        file_path = os.path.join(dataset_dir, file_name)
        items = load_dataset_head(file_path, num_samples=max(32, num_examples * 8))

        for item in items:
            user_text, assistant_text = extract_first_user_assistant_turns(item)
            images = item.get("images") or []
            image_path = images[0] if isinstance(images, list) and len(images) > 0 else None
            if not user_text or not assistant_text or image_path is None:
                continue

            metadata = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
            examples.append(
                {
                    "user_text": user_text,
                    "assistant_text": assistant_text,
                    "image_path": image_path,
                    "head_bbox": metadata.get("head_bbox"),
                    "head_bbox_jittered": metadata.get("head_bbox_jittered"),
                    "mode": metadata.get("mode"),
                }
            )
            if len(examples) >= num_examples:
                return examples

    print(
        f"[Auto in-context] Failed to collect {num_examples} examples from train datasets for '{dataset_name}' "
        f"using {dataset_info_path}."
    )
    return examples


def load_raw_dataset(dataset_name: str, dataset_dir: str, max_samples: int | None = None) -> list[dict[str, Any]]:
    """Load raw JSON/JSONL items based on `dataset_info.json`."""
    dataset_info_path, dataset_info = load_dataset_info(dataset_dir)
    all_items: list[dict[str, Any]] = []

    for name in iter_dataset_names(dataset_name):
        if name not in dataset_info:
            raise ValueError(f"Dataset '{name}' not found in {dataset_info_path}")

        file_name = dataset_info[name]["file_name"]
        file_path = os.path.join(dataset_dir, file_name)

        if file_path.endswith(".jsonl"):
            with open(file_path, encoding="utf-8") as file:
                items = [json.loads(line) for line in file if line.strip()]
        else:
            with open(file_path, encoding="utf-8") as file:
                items = json.load(file)

        all_items.extend(resolve_item_images(items, dataset_dir))

    if max_samples is not None:
        return all_items[:max_samples]
    return all_items


def encode_image_to_base64(
    image: Image.Image,
    image_max_pixels: int = 448 * 448,
    image_min_pixels: int = 448 * 448,
) -> str:
    """Encode a PIL image to a base64 JPEG after applying pixel limits."""
    width, height = image.size
    total_pixels = width * height

    if total_pixels > image_max_pixels:
        scale = (image_max_pixels / total_pixels) ** 0.5
        image = image.resize((max(1, int(width * scale)), max(1, int(height * scale))), Image.LANCZOS)
    elif total_pixels < image_min_pixels:
        scale = (image_min_pixels / total_pixels) ** 0.5
        image = image.resize((int(width * scale), int(height * scale)), Image.LANCZOS)

    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=90)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def normalize_image_list(images: Any) -> list[Any]:
    """Normalize an image input into a list."""
    if images is None:
        return []
    if isinstance(images, list):
        return images
    return [images]


def build_regularized_mm_data(
    *,
    template_obj: Any,
    tokenizer_module: dict[str, Any],
    template: str,
    images: Any = None,
    videos: Any = None,
    audios: Any = None,
    image_max_pixels: int,
    image_min_pixels: int,
    video_fps: float,
    video_maxlen: int,
) -> tuple[Any, dict[str, Any] | None]:
    """Build regularized multimodal input data for vLLM."""
    video_metadata_kwargs = None

    if images is not None:
        multi_modal_data = {
            "image": template_obj.mm_plugin._regularize_images(
                images,
                image_max_pixels=image_max_pixels,
                image_min_pixels=image_min_pixels,
            )["images"]
        }
        return multi_modal_data, video_metadata_kwargs

    if videos is not None:
        if need_video_kwargs(template) and av is None:
            raise ImportError(
                "PyAV is required for video inference with the current template. Install it with: pip install av"
            )

        multi_modal_data = {
            "video": template_obj.mm_plugin._regularize_videos(
                videos,
                image_max_pixels=image_max_pixels,
                image_min_pixels=image_min_pixels,
                video_fps=video_fps,
                video_maxlen=video_maxlen,
            )["videos"]
        }
        if need_video_kwargs(template):
            container = av.open(videos[0], "r")
            video_stream = next(stream for stream in container.streams if stream.type == "video")
            sampling_indices = template_obj.mm_plugin._get_video_sample_indices(video_stream, video_fps, video_maxlen)
            total_frames = video_stream.frames
            video_metadata_kwargs = {
                "fps": getattr(tokenizer_module["processor"], "video_fps", 24.0),
                "do_sample_frames": False,
                "total_num_frames": total_frames,
            }
            video_metadata = dict(
                fps=video_fps,
                frames_indices=sampling_indices,
                total_num_frames=total_frames,
                video_backend="opencv",
            )
            multi_modal_data["video"] = (multi_modal_data["video"], video_metadata)

        return multi_modal_data, video_metadata_kwargs

    if audios is not None:
        audio_data = template_obj.mm_plugin._regularize_audios(audios, sampling_rate=16000)
        multi_modal_data = {"audio": zip(audio_data["audios"], audio_data["sampling_rates"])}
        return multi_modal_data, video_metadata_kwargs

    return None, video_metadata_kwargs


def init_token_stats() -> dict[str, int]:
    """Initialize token usage counters."""
    return {
        "input_total": 0,
        "input_exceed_count": 0,
        "max_input_tokens": 0,
        "output_total": 0,
        "output_exceed_count": 0,
        "max_output_tokens": 0,
        "output_count_unavailable": 0,
    }


def update_input_token_stats(
    token_stats: dict[str, int],
    input_token_count: int,
    cutoff_len: int,
    stage: str,
    sample_index: int,
    overflow_examples: list[dict[str, Any]],
) -> None:
    """Update input token counters."""
    token_stats["input_total"] += 1
    token_stats["max_input_tokens"] = max(token_stats["max_input_tokens"], input_token_count)
    if input_token_count > cutoff_len:
        token_stats["input_exceed_count"] += 1
        if len(overflow_examples) < 5:
            overflow_examples.append(
                {
                    "stage": stage,
                    "sample_index": sample_index,
                    "input_tokens": input_token_count,
                }
            )


def update_output_token_stats(
    token_stats: dict[str, int],
    generated_token_count: int,
    max_new_tokens: int,
    stage: str,
    sample_index: int,
    overflow_examples: list[dict[str, Any]],
) -> None:
    """Update output token counters."""
    token_stats["output_total"] += 1
    if generated_token_count < 0:
        token_stats["output_count_unavailable"] += 1
        return

    token_stats["max_output_tokens"] = max(token_stats["max_output_tokens"], generated_token_count)
    if generated_token_count > max_new_tokens:
        token_stats["output_exceed_count"] += 1
        if len(overflow_examples) < 5:
            overflow_examples.append(
                {
                    "stage": stage,
                    "sample_index": sample_index,
                    "output_tokens": generated_token_count,
                }
            )


def print_vllm_token_summary(
    token_stats: dict[str, int],
    cutoff_len: int,
    max_new_tokens: int,
    input_exceed_examples: list[dict[str, Any]],
    output_exceed_examples: list[dict[str, Any]],
) -> None:
    """Print a summary of observed vLLM token usage."""
    print("Token limit validation summary (vLLM):")
    print(
        f"  Input tokens > VLLM_CUTOFF_LEN ({cutoff_len}): "
        f"{token_stats['input_exceed_count']} / {token_stats['input_total']}"
    )
    print(
        f"  Output tokens > VLLM_MAX_NEW_TOKENS ({max_new_tokens}): "
        f"{token_stats['output_exceed_count']} / {token_stats['output_total']}"
    )
    print(
        f"  Max input tokens observed: {token_stats['max_input_tokens']}; "
        f"max output tokens observed: {token_stats['max_output_tokens']}"
    )
    if token_stats["output_count_unavailable"] > 0:
        print(f"  Output token count unavailable: {token_stats['output_count_unavailable']}")
    if input_exceed_examples:
        print("  Input overflow examples (up to 5):")
        for example in input_exceed_examples:
            print(
                f"    [{example['stage']}] sample_index={example['sample_index']}, "
                f"input_tokens={example['input_tokens']}"
            )
    if output_exceed_examples:
        print("  Output overflow examples (up to 5):")
        for example in output_exceed_examples:
            print(
                f"    [{example['stage']}] sample_index={example['sample_index']}, "
                f"output_tokens={example['output_tokens']}"
            )
    print("*" * 70)


def save_debug_mm_records(debug_mm_dump_path: str | None, debug_mm_records: list[dict[str, Any]]) -> None:
    """Persist collected multimodal debug records."""
    if not debug_mm_dump_path:
        return

    ensure_parent_dir(debug_mm_dump_path)
    with open(debug_mm_dump_path, "w", encoding="utf-8") as file:
        json.dump(debug_mm_records, file, ensure_ascii=False, indent=2)
    print(f"[DEBUG_MM] Saved {len(debug_mm_records)} records to {debug_mm_dump_path}")


def print_inference_sample_preview(stage: str, sample_index: int, prompt: str, answer: str) -> None:
    """Print a full prompt/answer preview for one sample."""
    print("*" * 100)
    print(f"[{stage}] Sample {sample_index}")
    print("*" * 100)
    print("INPUT:")
    print(prompt)
    print("*" * 100)
    print("ANSWER:")
    print(answer)
    print("*" * 100)


def format_openai_messages_for_preview(messages: list[dict[str, Any]]) -> str:
    """Format OpenAI chat messages for readable logging without dumping image base64 blobs."""
    sanitized_messages = []
    for message in messages:
        sanitized_message = dict(message)
        content = sanitized_message.get("content")
        if isinstance(content, list):
            sanitized_content = []
            for part in content:
                if not isinstance(part, dict):
                    sanitized_content.append(part)
                    continue

                sanitized_part = dict(part)
                if sanitized_part.get("type") == "image_url":
                    image_url = sanitized_part.get("image_url")
                    if isinstance(image_url, dict):
                        sanitized_image_url = dict(image_url)
                        url = sanitized_image_url.get("url")
                        if isinstance(url, str) and url.startswith("data:"):
                            sanitized_image_url["url"] = "<data-image-url omitted>"
                        sanitized_part["image_url"] = sanitized_image_url
                sanitized_content.append(sanitized_part)
            sanitized_message["content"] = sanitized_content
        sanitized_messages.append(sanitized_message)

    return json.dumps(sanitized_messages, ensure_ascii=False, indent=2)


def count_existing_predictions(save_name: str) -> int:
    """Count completed prediction rows in an existing JSONL file for resume support.

    Returns the number of non-empty lines (i.e. already-written prediction rows).
    Returns 0 if the file does not exist.
    """
    path = Path(save_name)
    if not path.exists():
        return 0
    count = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                count += 1
    return count


def _build_prediction_row(
    *,
    prompt: str,
    pred: str,
    label: str,
    metadata: dict[str, Any] | None,
    prompt_field_value: str | None = None,
) -> str:
    """Build a single JSONL prediction row string (without trailing newline)."""
    result_dict: dict[str, Any] = {"prompt": prompt, "predict": pred, "label": label}
    # Keep social-pair metadata so rows can be traced back to the GT file.
    if isinstance(metadata, dict) and metadata.get("mode") == "social_pair":
        result_dict["metadata"] = metadata
    if prompt_field_value is not None:
        result_dict["prompt"] = prompt_field_value
    if metadata and isinstance(metadata, dict) and "head_bbox" in metadata:
        result_dict["head_bbox"] = metadata["head_bbox"]
    return json.dumps(result_dict, ensure_ascii=False)


def flush_batch_predictions(
    file_handle: Any,
    *,
    prompts: list[str],
    preds: list[str],
    labels: list[str],
    metadata_list: list[dict[str, Any] | None],
    prompt_field_value: str | None = None,
) -> None:
    """Write a batch of prediction rows to an already-open file handle and flush."""
    for idx in range(len(prompts)):
        row = _build_prediction_row(
            prompt=prompts[idx],
            pred=preds[idx],
            label=labels[idx],
            metadata=metadata_list[idx],
            prompt_field_value=prompt_field_value,
        )
        file_handle.write(row + "\n")
    file_handle.flush()


def open_prediction_file(save_name: str, *, resume_from: int) -> Any:
    """Open the prediction JSONL file in the correct mode for writing.

    If *resume_from* > 0 the file is opened in append mode so that
    previously written rows are preserved.  Otherwise a fresh file is
    created (truncating any existing content).
    """
    ensure_parent_dir(save_name)
    mode = "a" if resume_from > 0 else "w"
    return open(save_name, mode, encoding="utf-8")


def setup_resume(save_name: str, total_samples: int) -> int:
    """Detect existing predictions and return the sample index to resume from.

    Prints informative messages about the resume state.  Returns 0 when
    there is nothing to resume.
    """
    num_completed = count_existing_predictions(save_name)
    if num_completed <= 0:
        return 0
    resume_from = min(num_completed, total_samples)
    if resume_from >= total_samples:
        print("*" * 70)
        print(f"[Resume] All {total_samples} predictions already exist in {save_name}. Skipping inference.")
        print("*" * 70)
    else:
        print("*" * 70)
        print(
            f"[Resume] Found {num_completed} existing predictions in {save_name}. "
            f"Resuming from sample {resume_from}/{total_samples}."
        )
        print("*" * 70)
    return resume_from


def write_prediction_results(
    *,
    save_name: str,
    prompts: list[str],
    preds: list[str],
    labels: list[str],
    metadata_list: list[dict[str, Any] | None],
    prompt_field_value: str | None = None,
) -> None:
    """Write all JSONL prediction rows at once (final write after inference)."""
    ensure_parent_dir(save_name)
    with open(save_name, "w", encoding="utf-8") as file:
        for prompt, pred, label, metadata in zip(prompts, preds, labels, metadata_list):
            result_dict: dict[str, Any] = {"prompt": prompt, "predict": pred, "label": label}
            if isinstance(metadata, dict) and metadata.get("mode") == "social_pair":
                result_dict["metadata"] = metadata
            if prompt_field_value is not None:
                result_dict["prompt"] = prompt_field_value
            if metadata and isinstance(metadata, dict) and "head_bbox" in metadata:
                result_dict["head_bbox"] = metadata["head_bbox"]
            file.write(json.dumps(result_dict, ensure_ascii=False) + "\n")

    print("*" * 70)
    print(f"{len(prompts)} total generated results have been saved at {save_name}.")
    print("*" * 70)


def save_matrix_metrics(
    *,
    save_name: str,
    matrix_save_name: str,
    predict_time: float,
    preparation_time: float | None = None,
    num_steps: int | None = None,
) -> None:
    """Compute and save aggregated metrics from a prediction JSONL file."""
    start_time = time.time()
    dataset = load_dataset("json", data_files=save_name, split="train")
    dataset = dataset.map(compute_metrics, num_proc=8, remove_columns=dataset.column_names)
    score_dict = dataset.to_dict()

    average_score: dict[str, float] = {}
    for task, scores in sorted(score_dict.items(), key=lambda item: item[0]):
        score = sum(scores) / len(scores) if scores else 0.0
        print(f"predict_{task}: {score:.4f}")
        average_score[f"predict_{task}"] = score

    if preparation_time is not None:
        average_score["predict_model_preparation_time"] = preparation_time
    average_score["predict_runtime"] = predict_time
    average_score["predict_samples_per_second"] = len(dataset) / predict_time if predict_time > 0 else 0.0
    if num_steps is not None:
        average_score["predict_steps_per_second"] = num_steps / predict_time if predict_time > 0 else 0.0

    ensure_parent_dir(matrix_save_name)
    with open(matrix_save_name, "w", encoding="utf-8") as file:
        json.dump(average_score, file, indent=4)

    print("*" * 70)
    print(f"\nDone in {time.time() - start_time:.3f}s.\nScore file saved to {matrix_save_name}.")
    print("*" * 70)


def build_vllm_runtime(
    *,
    model_name_or_path: str,
    adapter_name_or_path: str | None,
    dataset: str,
    dataset_dir: str,
    template: str,
    cutoff_len: int,
    max_samples: int | None,
    vllm_config: str,
    temperature: float,
    top_p: float,
    top_k: int,
    max_new_tokens: int,
    repetition_penalty: float,
    skip_special_tokens: bool,
    default_system: str | None,
    enable_thinking: bool,
    seed: int | None,
    tensor_parallel_size: int,
    pipeline_parallel_size: int,
    max_images: int,
    max_num_batched_tokens: int | None = None,
    max_num_seqs: int | None = None,
    disable_custom_all_reduce: bool = False,
) -> VllmRuntime:
    """Initialize vLLM, tokenizer/template, dataset, and sampling params."""
    if not is_vllm_available() or LLM is None or SamplingParams is None:
        raise ImportError("vllm is required for this inference script.")

    device_count = get_device_count()
    if tensor_parallel_size < 1:
        raise ValueError("Tensor parallel size must be at least 1.")
    if pipeline_parallel_size < 1:
        raise ValueError("Pipeline parallel size must be at least 1.")
    if tensor_parallel_size * pipeline_parallel_size > device_count:
        raise ValueError(
            "tensor_parallel_size * pipeline_parallel_size should not exceed the number of GPUs. "
            f"Got tp={tensor_parallel_size}, pp={pipeline_parallel_size}, gpus={device_count}."
        )
    if max_num_batched_tokens is not None and max_num_batched_tokens < 1:
        raise ValueError("max_num_batched_tokens must be positive when provided.")
    if max_num_seqs is not None and max_num_seqs < 1:
        raise ValueError("max_num_seqs must be positive when provided.")
    if max_num_batched_tokens is not None and max_num_seqs is not None and max_num_batched_tokens < max_num_seqs:
        raise ValueError(
            "max_num_batched_tokens must be greater than or equal to max_num_seqs. "
            f"Got max_num_batched_tokens={max_num_batched_tokens}, max_num_seqs={max_num_seqs}."
        )

    overwrite_cache = resolve_vllm_overwrite_cache(default=False)
    preprocessing_num_workers = resolve_vllm_preprocessing_num_workers(default=16)
    print(f"Using datasets overwrite_cache={overwrite_cache}")
    print(f"Using datasets preprocessing_num_workers={preprocessing_num_workers}")

    model_args, data_args, _, generating_args = get_infer_args(
        dict(
            model_name_or_path=model_name_or_path,
            adapter_name_or_path=adapter_name_or_path,
            dataset=dataset,
            dataset_dir=dataset_dir,
            template=template,
            cutoff_len=cutoff_len,
            max_samples=max_samples,
            preprocessing_num_workers=preprocessing_num_workers,
            default_system=default_system,
            enable_thinking=enable_thinking,
            vllm_config=vllm_config,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            max_new_tokens=max_new_tokens,
            repetition_penalty=repetition_penalty,
            overwrite_cache=overwrite_cache,
            trust_remote_code=True,
        )
    )

    training_args = Seq2SeqTrainingArguments(output_dir="dummy_dir")
    tokenizer_module = load_tokenizer(model_args)
    tokenizer = tokenizer_module["tokenizer"]
    template_obj = get_template_and_fix_tokenizer(tokenizer, data_args)
    template_obj.mm_plugin.expand_mm_tokens = False

    engine_args = {
        "model": model_args.model_name_or_path,
        "trust_remote_code": True,
        "dtype": model_args.infer_dtype,
        "max_model_len": cutoff_len + max_new_tokens,
        "tensor_parallel_size": tensor_parallel_size,
        "pipeline_parallel_size": pipeline_parallel_size,
        "disable_log_stats": True,
        "enable_lora": model_args.adapter_name_or_path is not None,
    }
    if disable_custom_all_reduce:
        engine_args["disable_custom_all_reduce"] = True
        print("[vLLM] disable_custom_all_reduce=True, falling back to NCCL.")
    if isinstance(model_args.vllm_config, dict):
        engine_args.update(model_args.vllm_config)
    if max_num_batched_tokens is not None:
        engine_args["max_num_batched_tokens"] = max_num_batched_tokens
    if max_num_seqs is not None:
        engine_args["max_num_seqs"] = max_num_seqs
    if max_num_batched_tokens is not None or max_num_seqs is not None:
        print(
            "Using scheduler overrides: "
            f"max_num_batched_tokens={engine_args.get('max_num_batched_tokens')}, "
            f"max_num_seqs={engine_args.get('max_num_seqs')}"
        )

    if template_obj.mm_plugin.__class__.__name__ != "BasePlugin":
        engine_args["limit_mm_per_prompt"] = build_limit_mm_per_prompt(template_obj, template, max_images=max_images)
        print(f"Using limit_mm_per_prompt: {engine_args['limit_mm_per_prompt']}")

    maybe_patch_vllm_for_mig_uuid()

    model_preparation_start_time = time.time()
    llm = LLM(**engine_args)

    dataset_module = get_dataset(template_obj, model_args, data_args, training_args, "ppo", **tokenizer_module)
    train_dataset = dataset_module["train_dataset"]

    sampling_params = SamplingParams(
        repetition_penalty=generating_args.repetition_penalty or 1.0,
        temperature=generating_args.temperature,
        top_p=generating_args.top_p or 1.0,
        top_k=generating_args.top_k or -1,
        stop_token_ids=template_obj.get_stop_token_ids(tokenizer),
        max_tokens=generating_args.max_new_tokens,
        skip_special_tokens=skip_special_tokens,
        seed=seed,
    )
    if model_args.adapter_name_or_path is not None and LoRARequest is not None:
        lora_request = LoRARequest("default", 1, model_args.adapter_name_or_path[0])
    else:
        lora_request = None

    return VllmRuntime(
        model_args=model_args,
        data_args=data_args,
        generating_args=generating_args,
        tokenizer_module=tokenizer_module,
        tokenizer=tokenizer,
        template_obj=template_obj,
        llm=llm,
        train_dataset=train_dataset,
        sampling_params=sampling_params,
        lora_request=lora_request,
        engine_args=engine_args,
        model_preparation_start_time=model_preparation_start_time,
    )


def resolve_vllm_overwrite_cache(default: bool = False) -> bool:
    """Read the datasets cache overwrite policy for vLLM inference from an internal env var."""
    raw_value = os.getenv("EYEVLM_VLLM_OVERWRITE_CACHE")
    if raw_value is None or raw_value.strip() == "":
        return default

    normalized = raw_value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False

    print(
        f"WARNING: Invalid EYEVLM_VLLM_OVERWRITE_CACHE={raw_value!r}; fallback to default overwrite_cache={default}."
    )
    return default


def resolve_vllm_preprocessing_num_workers(default: int = 16) -> int:
    """Read the dataset preprocessing worker count from EYEVLM_VLLM_PREPROCESSING_NUM_WORKERS (default 16)."""
    raw_value = os.getenv("EYEVLM_VLLM_PREPROCESSING_NUM_WORKERS")
    if raw_value is None or raw_value.strip() == "":
        return default
    try:
        parsed = int(raw_value)
    except ValueError:
        print(f"WARNING: invalid EYEVLM_VLLM_PREPROCESSING_NUM_WORKERS={raw_value!r}; using {default}.")
        return default
    if parsed < 1:
        print(f"WARNING: EYEVLM_VLLM_PREPROCESSING_NUM_WORKERS must be positive, got {parsed}; using {default}.")
        return default
    return parsed


def run_with_optional_yaml(entrypoint: Any) -> None:
    """Run a Fire entrypoint, optionally loading kwargs from a YAML file."""
    config_file = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1].endswith(".yaml") else None
    if config_file is not None:
        with open(config_file, encoding="utf-8") as file:
            config = yaml.safe_load(file) or {}
        entrypoint(**config)
        return

    fire.Fire(entrypoint)


def collect_garbage() -> None:
    """Trigger Python garbage collection explicitly."""
    gc.collect()
