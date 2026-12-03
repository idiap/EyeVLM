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

import concurrent.futures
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
    NON_QWEN_COORD_NOTE,
    append_non_qwen_coord_note,
    draw_bbox_on_image,
    encode_image_to_base64,
    flush_batch_predictions,
    format_openai_messages_for_preview,
    is_incontext_prompt,
    is_model_from_saves,
    load_auto_incontext_examples,
    load_incontext_examples,
    load_raw_dataset,
    load_system_prompt,
    normalize_incontext_example_user_text,
    normalize_response_coord_text,
    normalize_user_prompt_for_non_qwen,
    open_prediction_file,
    print_inference_sample_preview,
    run_with_optional_yaml,
    save_matrix_metrics,
    setup_resume,
    write_prediction_results,
)


def openai_infer(
    model_name: str = "openai/gpt-5.4",
    api_key: str | None = None,
    api_base_url: str | None = "https://openrouter.ai/api/v1",
    dataset: str = "gazefollow_test_coord_qwen_sharegpt",
    dataset_dir: str = "data",
    max_samples: int | None = None,
    save_name: str = "generated_predictions_openai.jsonl",
    matrix_save_name: str | None = None,
    temperature: float = 0.7,
    max_new_tokens: int = 1024,
    request_interval: float = 0.0,
    batch_size: int = 16,
    seed: int = 42,
    enable_reasoning: bool = False,
    reasoning_effort: str | None = None,
    reasoning_exclude: bool = True,
    use_system_prompt: bool = False,
    sys_prompt_file: str = "prompts/sys_prompts.yaml",
    sys_prompt_name: str = "PrBase",
    incontext_file: str = "prompts/inContext.json",
    image_max_pixels: int = 448 * 448,
    image_min_pixels: int = 448 * 448,
) -> None:
    """Run OpenAI-compatible multimodal inference."""
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise ImportError("openai package is required. Install it with: pip install openai") from exc

    if api_key is None:
        api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENROUTER_API_KEY")
    if api_key is None:
        raise ValueError(
            "api_key must be provided or set via the OPENAI_API_KEY / OPENROUTER_API_KEY environment variable."
        )

    client_kwargs = {"api_key": api_key}
    if api_base_url is not None:
        client_kwargs["base_url"] = api_base_url
    client = OpenAI(**client_kwargs)

    system_prompt: str | None = None
    incontext_examples: dict[str, Any] | None = None
    is_incontext = False
    auto_incontext = False
    auto_incontext_messages: list[dict[str, Any]] | None = None

    if use_system_prompt:
        if is_incontext_prompt(sys_prompt_name):
            is_incontext = True
            system_prompt = load_system_prompt(sys_prompt_file, sys_prompt_name)
            system_prompt = f"{system_prompt}\n{NON_QWEN_COORD_NOTE}"
            print("[OpenAI] Appended normalized-coordinate note to system prompt.")

            incontext_mode = "coord"  # the paper prompts give the head box as coordinates
            incontext_examples = load_incontext_examples(
                sys_prompt_file=sys_prompt_file,
                incontext_file=incontext_file,
                template="openai",
                mode=incontext_mode,
                dataset_name=dataset,
                num_examples=2,
                use_qwen_coord_scale=False,
            )

            print("*" * 70)
            print(f"Using IN-CONTEXT system prompt: {sys_prompt_name}")
            print(f"System prompt content:\n{system_prompt}")
            print("-" * 70)
            print(f"In-context mode: {incontext_mode}")
            print(f"In-context example key: {incontext_examples['example_key']}")
            print(f"Example 1 image: {incontext_examples['example1_image_path']}")
            print(f"Example 1 head_bbox: {incontext_examples['example1_head_bbox']}")
            print(f"Example 1 text (first 200 chars): {incontext_examples['example1_text'][:200]}")
            print("-" * 70)
            print(f"Example 2 image: {incontext_examples['example2_image_path']}")
            print(f"Example 2 head_bbox: {incontext_examples['example2_head_bbox']}")
            print(f"Example 2 text (first 200 chars): {incontext_examples['example2_text'][:200]}")
            print("*" * 70)
        else:
            system_prompt = load_system_prompt(sys_prompt_file, sys_prompt_name)
            system_prompt = f"{system_prompt}\n{NON_QWEN_COORD_NOTE}"
            print("[OpenAI] Appended normalized-coordinate note to system prompt.")
            print("*" * 70)
            print(f"Using system prompt: {sys_prompt_name}")
            print(f"System prompt content:\n{system_prompt}")
            print("*" * 70)

    raw_items = load_raw_dataset(dataset, dataset_dir, max_samples)
    print(f"Loaded {len(raw_items)} samples from dataset '{dataset}'.")

    normalized_reasoning_effort: str | None = None
    if reasoning_effort is not None:
        # OpenRouter uses an OpenAI-style effort to control reasoning strength.
        normalized_reasoning_effort = reasoning_effort.strip().lower()
        supported_reasoning_efforts = {"none", "minimal", "low", "medium", "high", "xhigh"}
        if normalized_reasoning_effort not in supported_reasoning_efforts:
            supported_values = ", ".join(sorted(supported_reasoning_efforts))
            raise ValueError(
                f"Unsupported reasoning_effort={reasoning_effort!r}. Supported values: {supported_values}."
            )

    def iter_ordered_executor_results(
        executor: concurrent.futures.ThreadPoolExecutor,
        fn: Any,
        items: list[Any],
        *,
        desc: str,
    ):
        """Run tasks concurrently and stream results in the original sample order."""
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

    def log_stream_progress(stage: str, completed: int, total: int) -> None:
        """Periodically print write progress for monitoring background logs."""
        if total <= 0:
            return

        if completed == 1 or completed == total or completed % 10 == 0:
            print(f"[Progress][{stage}] Saved {completed}/{total} predictions to {save_name}")

    def build_user_content(
        item: dict[str, Any],
        text_prompt: str | None = None,
        add_non_qwen_note: bool = False,
    ) -> list[dict[str, Any]]:
        content: list[dict[str, Any]] = []
        image_paths = item.get("images") or []
        for image_path in image_paths:
            try:
                image = Image.open(image_path).convert("RGB")
                metadata = item.get("metadata") or {}
                if metadata.get("mode") == "bbox" and "head_bbox" in metadata:
                    image = draw_bbox_on_image(image_path, metadata["head_bbox"])
                image_b64 = encode_image_to_base64(image, image_max_pixels, image_min_pixels)
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
                    }
                )
            except Exception as exc:
                print(f"Warning: failed to load image '{image_path}': {exc}")

        if text_prompt is None:
            conversations = item.get("conversations") or []
            if conversations:
                raw_value = conversations[0].get("value", "")
                text_prompt = raw_value.replace("<image>", "").strip()

                if use_system_prompt and system_prompt is not None:
                    metadata = item.get("metadata") or {}
                    mode = metadata.get("mode")
                    head_bbox = metadata.get("head_bbox")
                    if mode in {"coord", "bbox"} and head_bbox is not None:
                        if mode == "coord":
                            x_min, y_min, x_max, y_max = head_bbox
                            text_prompt = f"[{x_min:.3f}, {y_min:.3f}, {x_max:.3f}, {y_max:.3f}]"
                        else:
                            text_prompt = ""

        metadata = item.get("metadata") or {}
        if add_non_qwen_note:
            text_prompt = normalize_user_prompt_for_non_qwen(
                text_prompt,
                metadata.get("mode"),
                head_bbox=metadata.get("head_bbox"),
                head_bbox_jittered=metadata.get("head_bbox_jittered"),
            )
        text_prompt = append_non_qwen_coord_note(text_prompt, add_non_qwen_note)
        if text_prompt:
            content.append({"type": "text", "text": text_prompt})

        return content

    explicit_incontext_messages: list[dict[str, Any]] | None = None
    if is_incontext and incontext_examples is not None:
        # Explicit in-context examples reuse the data already normalized by the other inference entry points.
        explicit_incontext_messages = []
        incontext_mode = incontext_examples["mode"]
        for example_index in (1, 2):
            example_item = {
                "images": [incontext_examples[f"example{example_index}_image_path"]],
                "metadata": {
                    "mode": incontext_mode,
                    "head_bbox": incontext_examples[f"example{example_index}_head_bbox"],
                },
                "conversations": [{"from": "human", "value": "<image>"}],
            }
            example_answer = normalize_response_coord_text(incontext_examples[f"example{example_index}_text"]) or ""
            explicit_incontext_messages.append({"role": "user", "content": build_user_content(example_item)})
            explicit_incontext_messages.append({"role": "assistant", "content": example_answer})

    def call_api(messages: list[dict[str, Any]]) -> str:
        try:
            request_kwargs: dict[str, Any] = dict(
                model=model_name,
                messages=messages,
                temperature=temperature,
                max_tokens=max_new_tokens,
                seed=seed,
            )
            if normalized_reasoning_effort is not None:
                request_kwargs["extra_body"] = {
                    "reasoning": {"effort": normalized_reasoning_effort, "exclude": reasoning_exclude}
                }
            elif enable_reasoning:
                request_kwargs["extra_body"] = {"reasoning": {"enabled": True}}

            response = client.chat.completions.create(**request_kwargs)
            return response.choices[0].message.content or ""
        except Exception as exc:
            print(f"Warning: API call failed: {exc}")
            return ""

    if not use_system_prompt and not is_model_from_saves(model_name):
        auto_incontext_examples = load_auto_incontext_examples(dataset, dataset_dir, num_examples=2)
        if len(auto_incontext_examples) >= 2:
            auto_incontext = True
            auto_incontext_messages = []
            for example in auto_incontext_examples:
                example_user_text = normalize_incontext_example_user_text(
                    example["user_text"],
                    example.get("mode"),
                    example.get("head_bbox"),
                    example.get("head_bbox_jittered"),
                    text_only=False,
                )
                example_answer_text = normalize_response_coord_text(example["assistant_text"]) or ""
                example_item = {
                    "images": [example["image_path"]],
                    "metadata": {
                        "mode": example.get("mode"),
                        "head_bbox": example.get("head_bbox"),
                        "head_bbox_jittered": example.get("head_bbox_jittered"),
                    },
                    "conversations": [{"from": "human", "value": example_user_text}],
                }
                auto_incontext_messages.append({"role": "user", "content": build_user_content(example_item)})
                auto_incontext_messages.append({"role": "assistant", "content": example_answer_text})

            auto_incontext_messages.append(
                {"role": "user", "content": "Examples provided. Answer the next query in the same JSON format."}
            )
            print("*" * 70)
            print("[Auto in-context][OpenAI] Enabled (non-./saves model + no system prompt).")
            example1_prompt_preview = normalize_incontext_example_user_text(
                auto_incontext_examples[0]["user_text"],
                auto_incontext_examples[0].get("mode"),
                auto_incontext_examples[0].get("head_bbox"),
                auto_incontext_examples[0].get("head_bbox_jittered"),
            )
            example1_answer_preview = normalize_response_coord_text(auto_incontext_examples[0]["assistant_text"]) or ""
            example2_prompt_preview = normalize_incontext_example_user_text(
                auto_incontext_examples[1]["user_text"],
                auto_incontext_examples[1].get("mode"),
                auto_incontext_examples[1].get("head_bbox"),
                auto_incontext_examples[1].get("head_bbox_jittered"),
            )
            example2_answer_preview = normalize_response_coord_text(auto_incontext_examples[1]["assistant_text"]) or ""
            print(f"Example 1 prompt: {example1_prompt_preview[:160]}")
            print(f"Example 1 answer: {example1_answer_preview[:160]}")
            print(f"Example 2 prompt: {example2_prompt_preview[:160]}")
            print(f"Example 2 answer: {example2_answer_preview[:160]}")
            print("*" * 70)
        else:
            print("[Auto in-context][OpenAI] Disabled: not enough train examples found.")

    all_prompts: list[str] = []
    all_preds: list[str] = []
    all_labels: list[str] = []
    all_metadata: list[dict[str, Any] | None] = []
    model_predict_start_time = time.time()

    total_samples = len(raw_items)
    resume_from = setup_resume(save_name, total_samples)
    all_predictions_already_exist = resume_from >= total_samples
    prediction_file = (
        open_prediction_file(save_name, resume_from=resume_from) if not all_predictions_already_exist else None
    )
    raw_items_to_process = raw_items[resume_from:]

    def process_item(item: dict[str, Any]) -> tuple[str, str, str, dict[str, Any], str]:
        metadata = item.get("metadata") or {}
        conversations = item.get("conversations") or []

        label = ""
        for turn in reversed(conversations):
            if turn.get("from") == "gpt":
                label = turn.get("value", "")
                break

        user_content = build_user_content(
            item,
            add_non_qwen_note=(not use_system_prompt),
        )
        api_messages: list[dict[str, Any]] = []
        if system_prompt is not None:
            api_messages.append({"role": "system", "content": system_prompt})
        if explicit_incontext_messages:
            api_messages.extend(explicit_incontext_messages)
        if auto_incontext and auto_incontext_messages:
            api_messages.extend(auto_incontext_messages)
        api_messages.append({"role": "user", "content": user_content})

        prompt_text = " ".join(
            part["text"] for part in user_content if isinstance(part, dict) and part.get("type") == "text"
        )

        if request_interval > 0:
            time.sleep(request_interval)

        pred = call_api(api_messages)
        return prompt_text, pred, label, metadata, format_openai_messages_for_preview(api_messages)

    preview_printed = 0

    print(f"Running inference with batch_size={batch_size} concurrent workers...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=batch_size) as executor:
        for offset, (prompt_text, pred, label, metadata, input_preview) in iter_ordered_executor_results(
            executor,
            process_item,
            raw_items_to_process,
            desc="OpenAI API inference",
        ):
            sample_index = resume_from + offset

            if preview_printed < 3:
                print_inference_sample_preview(
                    stage="Inference",
                    sample_index=sample_index,
                    prompt=input_preview,
                    answer=pred,
                )
                preview_printed += 1

            all_prompts.append(prompt_text)
            all_preds.append(pred)
            all_labels.append(label)
            all_metadata.append(metadata)

            if prediction_file is not None:
                flush_batch_predictions(
                    prediction_file,
                    prompts=[prompt_text],
                    preds=[pred],
                    labels=[label],
                    metadata_list=[metadata],
                    prompt_field_value=sys_prompt_name if use_system_prompt else None,
                )
                log_stream_progress("Inference", offset + 1, len(raw_items_to_process))

    model_predict_end_time = time.time()
    if prediction_file is not None:
        prediction_file.close()
        print(f"[Resume] Prediction file closed: {save_name}")
    elif not all_predictions_already_exist:
        write_prediction_results(
            save_name=save_name,
            prompts=all_prompts,
            preds=all_preds,
            labels=all_labels,
            metadata_list=all_metadata,
            prompt_field_value=sys_prompt_name if use_system_prompt else None,
        )

    if matrix_save_name is not None:
        save_matrix_metrics(
            save_name=save_name,
            matrix_save_name=matrix_save_name,
            predict_time=model_predict_end_time - model_predict_start_time,
        )


if __name__ == "__main__":
    run_with_optional_yaml(openai_infer)
