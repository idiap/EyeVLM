# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

# ruff: noqa: D415

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from inference.incontext_policy import resolve_incontext_image


VALID_SOCIAL_TASKS = {"laeo", "lah", "sa", "coatt"}
# Prompting strategies of the paper (Section 3.2); social gaze uses the same four as gaze following.
SOCIAL_PROMPT_NAMES = ("PrBase", "PrCoTBase", "PrCoTStruct", "PrInContext-CoT")
VALID_BBOX_TYPES = {"coordinates", "red"}
VALID_OUTPUT_MODES = {"binary", "probability"}
VALID_COORDINATE_FORMATS = {"qwen_1000", "normalized"}
VALID_SOCIAL_INCONTEXT_DATASETS = {"vat", "childplay"}
SOCIAL_INCONTEXT_LABELS_IN_ORDER = ("positive", "negative")
# Social gaze in-context examples used in the paper (PrInContext-CoT): head boxes and reasoning texts. The images are
# frames of the raw datasets and are read from data/raw/.
DEFAULT_SOCIAL_INCONTEXT_EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "prompts" / "social_incontext_examples"

CoordinateFormat = Literal["qwen_1000", "normalized"]


def normalize_social_task(task: str) -> tuple[str, str]:
    """Normalize a social gaze task name, mapping shared-attention aliases to the internal name."""
    task_name = str(task).strip().lower()
    if task_name not in VALID_SOCIAL_TASKS:
        raise ValueError(f"Unsupported social gaze task '{task}'. Expected one of: {sorted(VALID_SOCIAL_TASKS)}")
    if task_name in {"sa", "coatt"}:
        return "sa", "coatt"
    return task_name, task_name


def resolve_social_coordinate_format(template: str, override: str | None = None) -> CoordinateFormat:
    """Resolve the coordinate range used by social gaze prompts from the template name."""
    if override is not None:
        return validate_coordinate_format(override)
    if "qwen" in str(template).lower():
        return "qwen_1000"
    return "normalized"


def validate_coordinate_format(value: str) -> CoordinateFormat:
    """Validate the coordinate format name."""
    normalized = str(value).strip().lower()
    if normalized not in VALID_COORDINATE_FORMATS:
        raise ValueError(f"coordinate_format must be one of {sorted(VALID_COORDINATE_FORMATS)}, got {value!r}.")
    return normalized  # type: ignore[return-value]


def get_social_gaze_system_prompt(
    task: str,
    prompt_name: str,
    bbox: str,
    output_mode: str = "probability",
) -> str:
    """Build the social gaze system prompt; the output field is always `label`."""
    task_name, internal_task = normalize_social_task(task)
    if internal_task == "laeo":
        return _build_system_prompt(
            task_description="whether the people of interest are looking at each other",
            label_name="looking at each other",
            prompt_name=prompt_name,
            bbox=bbox,
            output_mode=output_mode,
        )
    if internal_task == "coatt":
        return _build_system_prompt(
            task_description=(
                "whether the people of interest are sharing attention, i.e., looking towards the same object or person in the scene"
            ),
            label_name="shared attention",
            prompt_name=prompt_name,
            bbox=bbox,
            output_mode=output_mode,
        )
    if task_name == "lah":
        return _build_system_prompt(
            task_description="whether person A is looking at person B",
            label_name="person A looking at person B",
            prompt_name=prompt_name,
            bbox=bbox,
            output_mode=output_mode,
        )
    raise ValueError(f"Unsupported social gaze task '{task}'.")


def build_social_gaze_user_prompt(
    task: str,
    box1: Any,
    box2: Any,
    bbox_type: str,
    coordinate_format: CoordinateFormat,
) -> str | None:
    """Build the social gaze user prompt; LAH strictly uses the box1(source) -> box2(target) direction."""
    _, internal_task = normalize_social_task(task)
    bbox_type = validate_bbox_type(bbox_type)

    if bbox_type == "red":
        return None

    coords1 = format_box_coordinates_text(box1, coordinate_format)
    coords2 = format_box_coordinates_text(box2, coordinate_format)

    if internal_task == "laeo":
        return (
            "Analyze the image and determine whether the people with head boxes at "
            f"{coords1} and {coords2} are looking at each other."
        )
    if internal_task == "coatt":
        return (
            "Analyze the image and determine whether the people with head boxes at "
            f"{coords1} and {coords2} are sharing attention."
        )
    return (
        "Analyze the image and determine whether person A with head box at "
        f"{coords1} is looking at person B with head box at {coords2}."
    )


def build_social_user_prompt_from_metadata(
    metadata: dict[str, Any],
    *,
    template: str,
    bbox_type: str,
    coordinate_format: str | None = None,
    social_task: str | None = None,
) -> tuple[str | None, str, CoordinateFormat]:
    """Read the task and pair boxes from social-pair metadata and build the user prompt."""
    if metadata.get("mode") != "social_pair":
        raise ValueError(f"Expected metadata.mode == 'social_pair', got {metadata.get('mode')!r}.")

    task = str(social_task or metadata.get("task") or "").strip().lower()
    if not task:
        raise ValueError("Social gaze metadata must provide `task`, or pass `social_task` explicitly.")
    if social_task is not None and str(metadata.get("task", "")).strip().lower() not in {"", task}:
        raise ValueError(f"social_task={task!r} conflicts with sample task={metadata.get('task')!r}.")

    resolved_format = resolve_social_coordinate_format(template, coordinate_format)
    pair_boxes_key = "pair_boxes_qwen" if resolved_format == "qwen_1000" else "pair_boxes"
    pair_boxes = metadata.get(pair_boxes_key)
    if not isinstance(pair_boxes, list) or len(pair_boxes) != 2:
        raise ValueError(f"Social gaze metadata must contain two boxes in `{pair_boxes_key}`.")

    user_prompt = build_social_gaze_user_prompt(
        task=task,
        box1=pair_boxes[0],
        box2=pair_boxes[1],
        bbox_type=bbox_type,
        coordinate_format=resolved_format,
    )
    return user_prompt, task, resolved_format


def resolve_social_incontext_dataset(dataset_name: str | None, metadata: dict[str, Any] | None = None) -> str:
    """Resolve the dataset name used for social gaze in-context examples."""
    metadata_dataset = metadata.get("dataset") if isinstance(metadata, dict) else None
    candidates = [metadata_dataset, dataset_name]
    for candidate in candidates:
        if not candidate:
            continue
        normalized = str(candidate).strip().lower()
        for dataset_key in sorted(VALID_SOCIAL_INCONTEXT_DATASETS):
            if dataset_key in normalized:
                return dataset_key
    raise ValueError(
        "Failed to resolve social in-context dataset. Expected metadata.dataset or dataset name to contain "
        f"one of {sorted(VALID_SOCIAL_INCONTEXT_DATASETS)}."
    )


def load_social_incontext_examples(
    *,
    dataset_name: str,
    task: str,
    bbox_type: str,
    coordinate_format: CoordinateFormat,
    output_mode: str = "probability",
    examples_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Load the positive and negative in-context examples of a dataset and task."""
    dataset_key = resolve_social_incontext_dataset(dataset_name)
    task_key, _ = normalize_social_task(task)
    root_dir = Path(examples_dir) if examples_dir is not None else DEFAULT_SOCIAL_INCONTEXT_EXAMPLES_DIR
    output_mode = validate_output_mode(output_mode)

    examples: list[dict[str, Any]] = []
    for label_name in SOCIAL_INCONTEXT_LABELS_IN_ORDER:
        text_path = root_dir / "text" / dataset_key / task_key / f"{label_name}.txt"
        metadata_path = root_dir / "metadata" / dataset_key / task_key / f"{label_name}.json"
        _ensure_existing_example_file(text_path)
        _ensure_existing_example_file(metadata_path)

        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        # The example image is a frame of the raw dataset (not distributed here); `image` gives its path.
        image_path = Path(resolve_incontext_image(metadata["image"], metadata_path))
        head_bboxes = metadata.get("head_bboxes")
        if not isinstance(head_bboxes, list) or len(head_bboxes) != 2:
            raise ValueError(f"Example metadata must contain two `head_bboxes`: {metadata_path}")

        prompt_box1, prompt_box2 = resolve_social_incontext_prompt_boxes(task_key, head_bboxes)
        user_prompt = build_social_gaze_user_prompt(
            task=task_key,
            box1=prompt_box1,
            box2=prompt_box2,
            bbox_type=bbox_type,
            coordinate_format=coordinate_format,
        )
        if user_prompt is None:
            raise ValueError("Social in-context coordinates mode must produce a text user prompt.")

        examples.append(
            {
                "label_name": label_name,
                "image_path": str(image_path),
                "text_path": str(text_path),
                "metadata_path": str(metadata_path),
                "metadata": metadata,
                "head_bboxes": head_bboxes,
                "prompt_head_bboxes": [prompt_box1, prompt_box2],
                "user_prompt": user_prompt,
                "assistant_text": build_social_incontext_assistant_text(
                    reasoning_text=text_path.read_text(encoding="utf-8").strip(),
                    label=metadata["label"],
                    output_mode=output_mode,
                ),
            }
        )
    return examples


def resolve_social_incontext_prompt_boxes(task: str, head_bboxes: list[Any]) -> tuple[Any, Any]:
    """Resolve the head box order used in prompts for external in-context examples."""
    task_key, _ = normalize_social_task(task)
    if len(head_bboxes) != 2:
        raise ValueError(f"Social in-context examples require exactly two head boxes, got {len(head_bboxes)}.")

    # In the LAH example texts, person A is head_bboxes[1] and person B is head_bboxes[0].
    if task_key == "lah":
        return head_bboxes[1], head_bboxes[0]
    return head_bboxes[0], head_bboxes[1]


def build_social_incontext_assistant_text(reasoning_text: str, label: int | float, output_mode: str) -> str:
    """Build the in-context assistant example; the field name is always `label`."""
    label_text = _format_social_label_value(label, output_mode)
    return (
        "### Reasoning ###\n"
        f"{reasoning_text.strip()}\n\n"
        "### Social Gaze Label ###\n"
        "```json\n"
        "[\n"
        f'  {{"label": {label_text}}}\n'
        "]\n"
        "```"
    )


def format_box_coordinates(box: Any, coordinate_format: CoordinateFormat) -> list[int] | list[float]:
    """Convert a head box into the coordinate list used in the prompt."""
    values = _coerce_box_values(box)
    max_abs_value = max(abs(value) for value in values)
    clipped = [min(max(float(value), 0.0), 1.0) for value in values]

    if coordinate_format == "normalized":
        if max_abs_value > 2.0:
            clipped = [min(max(float(value) / 1000.0, 0.0), 1.0) for value in values]
        return [round(value, 6) for value in clipped]

    if coordinate_format != "qwen_1000":
        raise ValueError(f"Unsupported coordinate_format: {coordinate_format!r}")

    if max_abs_value > 2.0:
        return [int(round(min(max(float(value), 0.0), 1000.0))) for value in values]
    return [int(round(value * 1000.0)) for value in clipped]


def format_box_coordinates_text(box: Any, coordinate_format: CoordinateFormat) -> str:
    """Convert a head box into prompt text; normalized coordinates use 3 decimals."""
    coords = format_box_coordinates(box, coordinate_format)
    if coordinate_format == "normalized":
        return "[" + ", ".join(f"{float(value):.3f}" for value in coords) + "]"
    return str(coords)


def validate_bbox_type(value: str) -> str:
    """Validate the bbox annotation mode."""
    normalized = str(value).strip().lower()
    if normalized not in VALID_BBOX_TYPES:
        raise ValueError(f"bbox_type must be one of {sorted(VALID_BBOX_TYPES)}, got {value!r}.")
    return normalized


def validate_prompt_name(value: str) -> str:
    """Validate the prompting strategy name (PrBase, PrCoTBase, PrCoTStruct or PrInContext-CoT)."""
    name = str(value).strip()
    if name not in SOCIAL_PROMPT_NAMES:
        raise ValueError(f"prompt_name must be one of {list(SOCIAL_PROMPT_NAMES)}, got {value!r}.")
    return name


def validate_output_mode(value: str) -> str:
    """Validate the output mode."""
    normalized = str(value).strip().lower()
    if normalized not in VALID_OUTPUT_MODES:
        raise ValueError(f"output_mode must be one of {sorted(VALID_OUTPUT_MODES)}, got {value!r}.")
    return normalized


def _coerce_box_values(box: Any) -> list[float]:
    """Convert a tensor, numpy array or sequence into four float coordinates."""
    if hasattr(box, "detach"):
        values = box.detach().cpu().tolist()
    elif hasattr(box, "tolist"):
        values = box.tolist()
    else:
        values = list(box)
    if len(values) != 4:
        raise ValueError(f"Expected a 4-value box, got {values!r}.")
    return [float(value) for value in values]


def _ensure_existing_example_file(path: Path) -> None:
    """Check that the in-context example file exists."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing social in-context example file: {path}")


def _format_social_label_value(label: int | float, output_mode: str) -> str:
    """Format a social gaze example label for the output mode."""
    output_mode = validate_output_mode(output_mode)
    value = float(label)
    if output_mode == "binary":
        return str(int(round(value)))
    return f"{min(max(value, 0.0), 1.0):.1f}"


def _get_cot_start_prompt(prompt_name: str, task: str, output_mode: str) -> str:
    """Build the CoT intro section of the system prompt."""
    prompt_name = validate_prompt_name(prompt_name)
    output_mode = validate_output_mode(output_mode)
    task_text = f"the binary {task} label" if output_mode == "binary" else f"the probability of {task}"

    if prompt_name == "PrBase":
        return ""
    if prompt_name == "PrCoTBase":
        return "**In order to achieve your task, you can first do a step-by-step analysis**."
    if prompt_name == "PrInContext-CoT":
        return (
            "**In order to achieve your task, you can first do a step-by-step analysis**. Your entire response, "
            "including reasoning and final answer, must not exceed 1000 tokens and avoid repetition."
        )
    return f"""**In order to achieve your task, you can first do a step-by-step analysis**. Your entire response, including reasoning and final answer, must not exceed 1000 tokens and avoid repetition.

For instance, you can do the following:

1. Describe what is happening in the image.
2. Identify the activity or activities in which the people of interest are engaged in.
3. Determine the direction of gaze of the people of interest. Analyze the orientation of their head and eyes (if visible) to infer their gaze direction.
4. Identify and locate all plausible gaze targets (objects and/or persons) in the image that are visible to the people of interest, that is, that are within their field-of-view.
5. Describe the spatial relationships between the people of interest and each of these plausible gaze targets.
6. Based on the scene context and information above, determine whether the people of interest are engaged in social gaze.
7. Using your reasoning, estimate {task_text} for the people of interest."""


def _get_cot_end_prompt(prompt_name: str) -> str:
    """Build the reasoning placeholder for the required output."""
    if validate_prompt_name(prompt_name) == "PrBase":
        return ""
    return """### Reasoning ###
<Your step-by-step reasoning here>"""


def _get_bbox_instruction(bbox: str) -> tuple[str, str]:
    """Describe how the people of interest are located in the input."""
    bbox = validate_bbox_type(bbox)
    if bbox == "coordinates":
        return (
            "The people of interest are identified by the **bounding box coordinates** of their heads in the "
            "user's input.",
            "An image followed by a pair of **bounding box coordinates** of the heads of the people of interest.",
        )
    return (
        "The people of interest are identified by **red bounding boxes** drawn around their heads in the input image.",
        "An image with **red bounding boxes** around the heads of the people of interest.",
    )


def _get_in_context_start_message(prompt_name: str) -> str:
    """Build the in-context example lead-in."""
    if validate_prompt_name(prompt_name) == "PrInContext-CoT":
        return "To help you understand how to do the analysis, I provide you with two examples:"
    return ""


def _join_prompt_sections(*sections: str) -> str:
    """Join non-empty prompt sections with blank lines."""
    return "\n\n".join(section for section in sections if section)


def _get_output_instruction(label_name: str, output_mode: str) -> tuple[str, str]:
    """Build the output field description and JSON example; the field is always `label`."""
    output_mode = validate_output_mode(output_mode)
    if output_mode == "binary":
        return (
            f"**label** the binary {label_name} label.",
            """### Social Gaze Label ###
```json
[
{"label": 0}
**or**
{"label": 1}
]
```""",
        )

    return (
        f"**label** the probability of {label_name}.",
        """### Social Gaze Label ###
```json
[
{"label": <0.0-1.0>}
]
```""",
    )


def _build_system_prompt(
    task_description: str,
    label_name: str,
    prompt_name: str,
    bbox: str,
    output_mode: str,
) -> str:
    """Build the social gaze system prompt from its sections."""
    cot_start = _get_cot_start_prompt(prompt_name=prompt_name, task=label_name, output_mode=output_mode)
    cot_end = _get_cot_end_prompt(prompt_name=prompt_name)
    in_context_start = _get_in_context_start_message(prompt_name)
    bbox_instruction1, bbox_instruction2 = _get_bbox_instruction(bbox=bbox)
    output_instruction, output_example = _get_output_instruction(label_name=label_name, output_mode=output_mode)

    io_section = "\n".join(
        [
            "### Input/Output Format:",
            f"- **Input:** {bbox_instruction2}",
            "- **Output:** Report in JSON format:",
            f"  - {output_instruction}",
        ]
    )
    required_output_section = _join_prompt_sections("**Required Output Format:**", cot_end)

    return _join_prompt_sections(
        (
            "You are a helpful assistant specializing in **human gaze analysis**. Your task is to analyze an "
            f"input image, and determine **{task_description}**. {bbox_instruction1}"
        ),
        cot_start,
        io_section,
        required_output_section,
        output_example,
        in_context_start,
    )
