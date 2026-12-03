# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

from __future__ import annotations

import concurrent.futures
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from PIL import Image
from tqdm import tqdm


ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from inference.common import (
    encode_image_to_base64,
    format_openai_messages_for_preview,
    load_raw_dataset,
    print_inference_sample_preview,
    run_with_optional_yaml,
    save_matrix_metrics,
    setup_resume,
)
from inference.social_gaze_prompts import (
    build_social_user_prompt_from_metadata,
    get_social_gaze_system_prompt,
    validate_bbox_type,
    validate_output_mode,
    validate_prompt_name,
)


OPENROUTER_RESPONSE_LENGTH_INSTRUCTION = (
    "Your entire response, including reasoning and final answer, must not exceed 1000 tokens and avoid repetition."
)


def openai_infer_social_gaze_with_system_prompt(
    model_name: str = "openai/gpt-5.4",
    api_key: str | None = None,
    api_base_url: str | None = "https://openrouter.ai/api/v1",
    dataset: str = "vat_test_laeo_qwen_sharegpt_meta",
    dataset_dir: str = "data",
    max_samples: int | None = None,
    save_name: str = "generated_predictions_social_openai.jsonl",
    matrix_save_name: str | None = None,
    prompt_preview_name: str | None = None,
    temperature: float = 0.0,
    max_new_tokens: int = 1024,
    request_interval: float = 0.0,
    batch_size: int = 1,
    seed: int = 42,
    enable_reasoning: bool = False,
    reasoning_effort: str | None = "high",
    reasoning_exclude: bool = True,
    social_prompt: str = "PrBase",
    social_bbox_type: str = "coordinates",
    social_output_mode: str = "probability",
    social_task: str | None = None,
    coordinate_format: str | None = "normalized",
    image_max_pixels: int = 448 * 448,
    image_min_pixels: int = 448 * 448,
    raise_api_errors: bool = False,
) -> None:
    """Run social gaze system prompt inference with an OpenAI-compatible API."""
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise ImportError("openai package is required. Install it with: pip install openai") from exc

    social_prompt = validate_prompt_name(social_prompt)
    social_bbox_type = validate_bbox_type(social_bbox_type)
    social_output_mode = validate_output_mode(social_output_mode)
    if social_bbox_type != "coordinates":
        raise NotImplementedError("OpenAI social gaze inference currently supports coordinates only.")

    api_key, api_key_source = _resolve_api_key_with_source(api_key=api_key, api_base_url=api_base_url)
    if api_key is None:
        raise ValueError(
            "api_key must be provided or set via the OPENAI_API_KEY / OPENROUTER_API_KEY environment variable."
        )

    normalized_reasoning_effort = _normalize_reasoning_effort(reasoning_effort)
    append_openrouter_response_limit = _is_openrouter_endpoint(api_base_url)
    client_kwargs = {"api_key": api_key}
    if api_base_url is not None:
        client_kwargs["base_url"] = api_base_url
    client = OpenAI(**client_kwargs)

    raw_items = load_raw_dataset(dataset, dataset_dir, max_samples)
    final_config = {
        "model_name": model_name,
        "api_base_url": api_base_url,
        "api_key_source": api_key_source,
        "dataset": dataset,
        "dataset_dir": dataset_dir,
        "num_samples_loaded": len(raw_items),
        "save_name": save_name,
        "matrix_save_name": matrix_save_name,
        "prompt_preview_name": prompt_preview_name,
        "temperature": temperature,
        "max_new_tokens": max_new_tokens,
        "request_interval": request_interval,
        "batch_size": batch_size,
        "seed": seed,
        "enable_reasoning": enable_reasoning,
        "reasoning_effort": normalized_reasoning_effort,
        "reasoning_exclude": reasoning_exclude,
        "social_prompt": social_prompt,
        "social_bbox_type": social_bbox_type,
        "social_output_mode": social_output_mode,
        "social_task": social_task,
        "coordinate_format": coordinate_format,
        "image_max_pixels": image_max_pixels,
        "image_min_pixels": image_min_pixels,
        "raise_api_errors": raise_api_errors,
        "append_openrouter_response_limit": append_openrouter_response_limit,
    }
    print(json.dumps(final_config, ensure_ascii=False, indent=2))

    total_samples = len(raw_items)
    resume_from = setup_resume(save_name, total_samples)
    if resume_from >= total_samples:
        return

    save_path = Path(save_name)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if resume_from > 0 else "w"
    raw_items_to_process = raw_items[resume_from:]
    prompt_previews: list[dict[str, Any]] = []
    model_predict_start_time = time.time()

    def process_item(item: dict[str, Any]) -> dict[str, Any]:
        """Build one API request and return the full prediction record."""
        if request_interval > 0:
            time.sleep(request_interval)
        return _process_social_item(
            client=client,
            item=item,
            model_name=model_name,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            seed=seed,
            enable_reasoning=enable_reasoning,
            reasoning_effort=normalized_reasoning_effort,
            reasoning_exclude=reasoning_exclude,
            social_prompt=social_prompt,
            social_bbox_type=social_bbox_type,
            social_output_mode=social_output_mode,
            social_task=social_task,
            coordinate_format=coordinate_format,
            image_max_pixels=image_max_pixels,
            image_min_pixels=image_min_pixels,
            raise_api_errors=raise_api_errors,
            append_openrouter_response_limit=append_openrouter_response_limit,
        )

    preview_printed = 0
    with open(save_path, mode, encoding="utf-8") as prediction_file:
        with concurrent.futures.ThreadPoolExecutor(max_workers=batch_size) as executor:
            for offset, row in _iter_ordered_executor_results(
                executor,
                process_item,
                raw_items_to_process,
                desc="OpenAI social gaze API inference",
            ):
                sample_index = resume_from + offset
                row["sample_index"] = sample_index
                prediction_file.write(json.dumps(row, ensure_ascii=False) + "\n")
                prediction_file.flush()

                if len(prompt_previews) < 3:
                    prompt_previews.append(
                        {
                            "sample_index": sample_index,
                            "source_index": (row.get("metadata") or {}).get("source_index"),
                            "task": row.get("task"),
                            "gt_label": row.get("gt_label"),
                            "system_prompt": row.get("system_prompt"),
                            "user_prompt": row.get("prompt"),
                            "messages": row.get("messages"),
                            "predict": row.get("predict"),
                            "api_error": row.get("api_error"),
                        }
                    )
                if preview_printed < 3:
                    print_inference_sample_preview(
                        stage="OpenAI social gaze",
                        sample_index=sample_index,
                        prompt=str(row.get("messages") or row.get("prompt") or ""),
                        answer=str(row.get("predict") or row.get("api_error") or ""),
                    )
                    preview_printed += 1

    if prompt_preview_name:
        preview_path = Path(prompt_preview_name)
        preview_path.parent.mkdir(parents=True, exist_ok=True)
        preview_path.write_text(json.dumps(prompt_previews, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Saved prompt preview to {preview_path}.")

    if matrix_save_name is not None:
        save_matrix_metrics(
            save_name=save_name,
            matrix_save_name=matrix_save_name,
            predict_time=time.time() - model_predict_start_time,
        )


def _process_social_item(
    *,
    client: Any,
    item: dict[str, Any],
    model_name: str,
    temperature: float,
    max_new_tokens: int,
    seed: int,
    enable_reasoning: bool,
    reasoning_effort: str | None,
    reasoning_exclude: bool,
    social_prompt: str,
    social_bbox_type: str,
    social_output_mode: str,
    social_task: str | None,
    coordinate_format: str | None,
    image_max_pixels: int,
    image_min_pixels: int,
    raise_api_errors: bool,
    append_openrouter_response_limit: bool,
) -> dict[str, Any]:
    """Build one social gaze API input and call the model."""
    metadata = item.get("metadata") or {}
    if not isinstance(metadata, dict):
        raise ValueError("Social gaze API inference requires dict metadata.")

    user_prompt, task, resolved_coordinate_format = build_social_user_prompt_from_metadata(
        metadata,
        template="openai",
        bbox_type=social_bbox_type,
        coordinate_format=coordinate_format,
        social_task=social_task,
    )
    if user_prompt is None:
        raise ValueError("Social gaze coordinates mode must produce a text user prompt.")
    system_prompt = get_social_gaze_system_prompt(
        task=task,
        prompt_name=social_prompt,
        bbox=social_bbox_type,
        output_mode=social_output_mode,
    )
    if append_openrouter_response_limit:
        system_prompt = _append_openrouter_response_length_instruction(system_prompt)
    label = _extract_label(item)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": _build_user_content(item, user_prompt, image_max_pixels, image_min_pixels)},
    ]
    predict = ""
    api_error: str | None = None
    try:
        response = client.chat.completions.create(
            **_build_request_kwargs(
                model_name=model_name,
                messages=messages,
                temperature=temperature,
                max_new_tokens=max_new_tokens,
                seed=seed,
                enable_reasoning=enable_reasoning,
                reasoning_effort=reasoning_effort,
                reasoning_exclude=reasoning_exclude,
            )
        )
        predict = response.choices[0].message.content or ""
    except Exception as exc:
        api_error = f"{type(exc).__name__}: {exc}"
        if raise_api_errors:
            raise
        print(f"Warning: API call failed: {api_error}")

    return {
        "prompt": user_prompt,
        "predict": predict,
        "label": label,
        "metadata": metadata,
        "task": task,
        "gt_label": _parse_gt_label(label),
        "system_prompt": system_prompt,
        "coordinate_format": resolved_coordinate_format,
        "messages": format_openai_messages_for_preview(messages),
        "api_error": api_error,
    }


def _build_user_content(
    item: dict[str, Any],
    user_prompt: str,
    image_max_pixels: int,
    image_min_pixels: int,
) -> list[dict[str, Any]]:
    """Convert the image and social gaze text prompt into OpenAI content parts."""
    content: list[dict[str, Any]] = []
    for image_path in item.get("images") or []:
        image = Image.open(image_path).convert("RGB")
        image_b64 = encode_image_to_base64(image, image_max_pixels, image_min_pixels)
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}})
    content.append({"type": "text", "text": user_prompt})
    return content


def _build_request_kwargs(
    *,
    model_name: str,
    messages: list[dict[str, Any]],
    temperature: float,
    max_new_tokens: int,
    seed: int,
    enable_reasoning: bool,
    reasoning_effort: str | None,
    reasoning_exclude: bool,
) -> dict[str, Any]:
    """Build OpenRouter/OpenAI chat.completions request arguments."""
    request_kwargs: dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_new_tokens,
        "seed": seed,
    }
    if reasoning_effort is not None:
        request_kwargs["extra_body"] = {"reasoning": {"effort": reasoning_effort, "exclude": reasoning_exclude}}
    elif enable_reasoning:
        request_kwargs["extra_body"] = {"reasoning": {"enabled": True}}
    return request_kwargs


def _normalize_reasoning_effort(reasoning_effort: str | None) -> str | None:
    """Validate and normalize the OpenRouter reasoning effort."""
    if reasoning_effort is None:
        return None
    normalized = reasoning_effort.strip().lower()
    supported_reasoning_efforts = {"none", "minimal", "low", "medium", "high", "xhigh"}
    if normalized not in supported_reasoning_efforts:
        supported_values = ", ".join(sorted(supported_reasoning_efforts))
        raise ValueError(f"Unsupported reasoning_effort={reasoning_effort!r}. Supported values: {supported_values}.")
    return normalized


def _resolve_api_key_with_source(api_key: str | None, api_base_url: str | None) -> tuple[str | None, str]:
    """Pick the default API key env var for the endpoint and return its name."""
    if api_key is not None:
        return api_key, "api_key_arg"
    if _is_openrouter_endpoint(api_base_url):
        return _first_env_value("OPENROUTER_API_KEY", "OPENAI_API_KEY")
    return _first_env_value("OPENAI_API_KEY", "OPENROUTER_API_KEY")


def _is_openrouter_endpoint(api_base_url: str | None) -> bool:
    """Return whether the OpenAI-compatible endpoint is OpenRouter."""
    return api_base_url is not None and "openrouter.ai" in api_base_url.lower()


def _append_openrouter_response_length_instruction(system_prompt: str) -> str:
    """Append a response-length limit to the OpenRouter system prompt, without duplicates."""
    sections = [
        section.strip() for section in system_prompt.split(OPENROUTER_RESPONSE_LENGTH_INSTRUCTION) if section.strip()
    ]
    sections.append(OPENROUTER_RESPONSE_LENGTH_INSTRUCTION)
    return "\n\n".join(sections)


def _first_env_value(*names: str) -> tuple[str | None, str]:
    """Return the first non-empty env var value and its name."""
    for name in names:
        value = os.environ.get(name)
        if value:
            return value, name
    return None, "missing"


def _extract_label(item: dict[str, Any]) -> str:
    """Extract the GT assistant text from a sharegpt conversation."""
    for turn in reversed(item.get("conversations") or []):
        if turn.get("from") == "gpt":
            return str(turn.get("value", ""))
    return ""


def _parse_gt_label(label_text: str) -> int | None:
    """Parse the binary label from GT JSON text."""
    try:
        data = json.loads(label_text)
    except json.JSONDecodeError:
        return None
    first_item = data[0] if isinstance(data, list) and data else data
    if isinstance(first_item, dict) and "label" in first_item:
        return int(round(float(first_item["label"])))
    return None


def _iter_ordered_executor_results(
    executor: concurrent.futures.ThreadPoolExecutor,
    fn: Any,
    items: list[Any],
    *,
    desc: str,
):
    """Run tasks concurrently but return results in input order so the JSONL matches the dataset."""
    future_to_index = {executor.submit(fn, item): index for index, item in enumerate(items)}
    pending_results_by_index: dict[int, Any] = {}
    next_index_to_yield = 0
    with tqdm(total=len(items), desc=desc) as progress_bar:
        for future in concurrent.futures.as_completed(future_to_index):
            item_index = future_to_index[future]
            pending_results_by_index[item_index] = future.result()
            progress_bar.update(1)
            while next_index_to_yield in pending_results_by_index:
                yield next_index_to_yield, pending_results_by_index.pop(next_index_to_yield)
                next_index_to_yield += 1


if __name__ == "__main__":
    run_with_optional_yaml(openai_infer_social_gaze_with_system_prompt)
