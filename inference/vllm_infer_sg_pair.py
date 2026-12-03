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

import json
import re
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
    build_mm_debug_record,
    build_regularized_mm_data,
    build_vllm_runtime,
    collect_garbage,
    count_generated_tokens,
    extract_first_user_assistant_turns,
    flush_batch_predictions,
    format_normalized_coord_value,
    init_token_stats,
    is_model_from_saves,
    is_qwen_template,
    iter_dataset_names,
    load_dataset_head,
    load_dataset_info,
    load_raw_dataset,
    normalize_coord_value,
    normalize_image_list,
    open_prediction_file,
    print_inference_sample_preview,
    print_vllm_token_summary,
    resolve_train_dataset_name,
    run_with_optional_yaml,
    save_debug_mm_records,
    save_matrix_metrics,
    setup_resume,
    strip_image_placeholders,
    update_input_token_stats,
    update_output_token_stats,
    use_single_incontext_example,
    use_text_only_incontext_examples,
    write_prediction_results,
)


SG_PAIR_LABEL_FORMAT_NOTE = 'Answer with JSON only: [{"label": <number between 0 and 1>}]. Do not add explanation.'
BBOX_PATTERN = re.compile(r"\[\s*(-?\d*\.?\d+)\s*,\s*(-?\d*\.?\d+)\s*,\s*(-?\d*\.?\d+)\s*,\s*(-?\d*\.?\d+)\s*\]")


def append_sg_pair_label_format_note(prompt: str | None) -> str | None:
    """Append the SG pair output contract once."""
    if not prompt:
        return prompt

    prompt = prompt.strip()
    if SG_PAIR_LABEL_FORMAT_NOTE in prompt:
        return prompt
    return f"{prompt}\n{SG_PAIR_LABEL_FORMAT_NOTE}"


def normalize_all_bbox_text(text: str | None, scale: float = 1000.0) -> str | None:
    """Normalize all 4-value bbox lists inside one prompt to [0, 1]."""
    if not text:
        return text

    def replacer(match: re.Match[str]) -> str:
        values = [float(match.group(index)) for index in range(1, 5)]
        normalized_values = [normalize_coord_value(value, scale=scale) for value in values]
        formatted_values = ", ".join(format_normalized_coord_value(value) for value in normalized_values)
        return f"[{formatted_values}]"

    return BBOX_PATTERN.sub(replacer, text)


def normalize_sg_pair_user_text(text: str | None, template: str, text_only: bool = False) -> str:
    """Normalize one SG pair user prompt for the target template."""
    if not text:
        return ""

    normalized_text = strip_image_placeholders(text) if text_only else text.strip()
    if not is_qwen_template(template):
        normalized_text = normalize_all_bbox_text(normalized_text) or ""
    return normalized_text.strip()


def canonicalize_sg_pair_label_text(text: str | None) -> str:
    """Validate and canonicalize SG pair label JSON text."""
    if not text:
        raise ValueError("Assistant response is empty.")

    cleaned = text.strip()
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Assistant response is not valid JSON: {cleaned}") from exc

    if isinstance(data, list) and len(data) == 1 and isinstance(data[0], dict):
        payload = data[0]
    elif isinstance(data, dict):
        payload = data
    else:
        raise ValueError(f"Assistant response must be a dict or one-item list: {cleaned}")

    if "label" not in payload:
        raise ValueError(f"Assistant response is missing `label`: {cleaned}")

    try:
        label_value = float(payload["label"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Assistant label is not numeric: {cleaned}") from exc

    if not 0.0 <= label_value <= 1.0:
        raise ValueError(f"Assistant label must be within [0, 1]: {cleaned}")

    normalized_label: int | float = int(label_value) if label_value.is_integer() else label_value
    return json.dumps([{"label": normalized_label}], ensure_ascii=False)


def prepare_sg_pair_records(items: list[dict[str, Any]], source_name: str) -> list[dict[str, str]]:
    """Validate SG pair raw items and extract their first user/assistant turn."""
    records: list[dict[str, str]] = []
    for index, item in enumerate(items):
        user_text, assistant_text = extract_first_user_assistant_turns(item)
        if not user_text:
            raise ValueError(f"{source_name} sample {index} is missing the first user prompt.")

        records.append(
            {
                "user_text": user_text,
                "assistant_text": canonicalize_sg_pair_label_text(assistant_text),
            }
        )

    return records


def load_sg_pair_auto_incontext_examples(
    dataset_name: str, dataset_dir: str, num_examples: int = 2
) -> list[dict[str, Any]]:
    """Load validated SG pair in-context examples from the matching train datasets."""
    dataset_info_path, dataset_info = load_dataset_info(dataset_dir)
    examples: list[dict[str, Any]] = []

    for name in iter_dataset_names(dataset_name):
        train_name = resolve_train_dataset_name(name, dataset_info)
        if train_name is None:
            print(f"[Auto in-context] Skip '{name}': failed to resolve a matching train dataset.")
            continue

        file_name = dataset_info[train_name]["file_name"]
        file_path = Path(dataset_dir) / file_name
        items = load_dataset_head(str(file_path), num_samples=max(64, num_examples * 16))

        for item in items:
            user_text, assistant_text = extract_first_user_assistant_turns(item)
            images = item.get("images") or []
            image_path = images[0] if isinstance(images, list) and images else None
            if not user_text or image_path is None:
                continue

            try:
                assistant_text = canonicalize_sg_pair_label_text(assistant_text)
            except ValueError:
                continue

            examples.append(
                {
                    "user_text": user_text,
                    "assistant_text": assistant_text,
                    "image_path": image_path,
                }
            )
            if len(examples) >= num_examples:
                return examples

    print(
        f"[Auto in-context] Failed to collect {num_examples} SG pair examples from train datasets for "
        f"'{dataset_name}' using {dataset_info_path}."
    )
    return examples


def build_sg_pair_messages(
    *,
    actual_user_prompt: str,
    template: str,
    auto_incontext_examples: list[dict[str, Any]] | None,
) -> tuple[list[dict[str, str]], list[Any]]:
    """Build SG pair chat messages and any extra in-context images."""
    single_incontext_example = use_single_incontext_example(template)
    text_only_incontext_examples = use_text_only_incontext_examples(template)
    messages: list[dict[str, str]] = []
    incontext_extra_images: list[Any] = []

    if auto_incontext_examples:
        ex1 = auto_incontext_examples[0]
        messages.extend(
            [
                {
                    "role": "user",
                    "content": normalize_sg_pair_user_text(
                        ex1["user_text"],
                        template,
                        text_only=text_only_incontext_examples,
                    ),
                },
                {"role": "assistant", "content": ex1["assistant_text"]},
            ]
        )

        if not text_only_incontext_examples:
            incontext_extra_images.append(Image.open(ex1["image_path"]).convert("RGB"))

        if not single_incontext_example and len(auto_incontext_examples) > 1:
            ex2 = auto_incontext_examples[1]
            messages.extend(
                [
                    {
                        "role": "user",
                        "content": normalize_sg_pair_user_text(
                            ex2["user_text"],
                            template,
                            text_only=text_only_incontext_examples,
                        ),
                    },
                    {"role": "assistant", "content": ex2["assistant_text"]},
                ]
            )
            if not text_only_incontext_examples:
                incontext_extra_images.append(Image.open(ex2["image_path"]).convert("RGB"))

        transition_prompt = (
            "Example provided. Answer the next query in the same JSON format."
            if single_incontext_example
            else "Examples provided. Answer the next query in the same JSON format."
        )
        messages.append({"role": "user", "content": transition_prompt})

    messages.append({"role": "user", "content": actual_user_prompt})
    return messages, incontext_extra_images


def has_adapter_name_or_path(adapter_name_or_path: str | None) -> bool:
    """Return whether an adapter path was explicitly provided."""
    return bool(adapter_name_or_path and adapter_name_or_path.strip())


def vllm_infer_sg_pair(
    model_name_or_path: str,
    adapter_name_or_path: str | None = None,
    dataset: str = "vat_test_laeo_qwen_sharegpt_meta",
    dataset_dir: str = "data",
    template: str = "qwen3_vl_nothink",
    cutoff_len: int = 2048,
    max_samples: int | None = None,
    vllm_config: str = "{}",
    save_name: str = "generated_predictions.jsonl",
    matrix_save_name: str | None = None,
    temperature: float = 0.95,
    top_p: float = 0.7,
    top_k: int = 50,
    max_new_tokens: int = 1024,
    repetition_penalty: float = 1.0,
    skip_special_tokens: bool = True,
    default_system: str | None = None,
    enable_thinking: bool = True,
    seed: int | None = 42,
    tensor_parallel_size: int = 1,
    pipeline_parallel_size: int = 1,
    image_max_pixels: int = 448 * 448,
    image_min_pixels: int = 448 * 448,
    video_fps: float = 2.0,
    video_maxlen: int = 128,
    batch_size: int = 1024,
    max_num_batched_tokens: int | None = None,
    max_num_seqs: int | None = None,
    debug_mm: bool = False,
    debug_mm_samples: int = 1,
    debug_mm_dump_path: str | None = None,
    enable_auto_incontext: bool = False,
) -> None:
    """Run SG pair vLLM inference without a system prompt."""
    print("Running SG pair vLLM inference")
    print(f"  model_name_or_path: {model_name_or_path}")
    print(f"  adapter_name_or_path: {adapter_name_or_path or '<none>'}")
    print(f"  dataset: {dataset}")
    print(f"  dataset_dir: {dataset_dir}")
    print(f"  template: {template}")
    print(f"  cutoff_len: {cutoff_len}")
    print(f"  max_samples: {max_samples if max_samples is not None else '<all>'}")
    print(f"  vllm_config: {vllm_config}")
    print(f"  save_name: {save_name}")
    print(f"  matrix_save_name: {matrix_save_name or '<none>'}")
    print(f"  temperature: {temperature}")
    print(f"  top_p: {top_p}")
    print(f"  top_k: {top_k}")
    print(f"  max_new_tokens: {max_new_tokens}")
    print(f"  repetition_penalty: {repetition_penalty}")
    print(f"  skip_special_tokens: {skip_special_tokens}")
    print(f"  default_system: {default_system or '<none>'}")
    print(f"  enable_thinking: {enable_thinking}")
    print(f"  seed: {seed}")
    print(f"  tensor_parallel_size: {tensor_parallel_size}")
    print(f"  pipeline_parallel_size: {pipeline_parallel_size}")
    print(f"  image_max_pixels: {image_max_pixels}")
    print(f"  image_min_pixels: {image_min_pixels}")
    print(f"  video_fps: {video_fps}")
    print(f"  video_maxlen: {video_maxlen}")
    print(f"  batch_size: {batch_size}")
    print(f"  max_num_batched_tokens: {max_num_batched_tokens}")
    print(f"  max_num_seqs: {max_num_seqs}")
    print(f"  debug_mm: {debug_mm}")
    print(f"  debug_mm_samples: {debug_mm_samples}")
    print(f"  debug_mm_dump_path: {debug_mm_dump_path or '<none>'}")
    print(f"  enable_auto_incontext: {enable_auto_incontext}")

    raw_eval_items = load_raw_dataset(dataset, dataset_dir, max_samples)
    raw_eval_records = prepare_sg_pair_records(raw_eval_items, dataset)

    auto_incontext = False
    auto_incontext_examples: list[dict[str, Any]] | None = None
    single_incontext_example = use_single_incontext_example(template)
    text_only_incontext_examples = use_text_only_incontext_examples(template)
    required_num_examples = 1 if single_incontext_example else 2

    if not enable_auto_incontext:
        print("[Auto in-context] Disabled: enable_auto_incontext is false.")
    elif has_adapter_name_or_path(adapter_name_or_path):
        print("[Auto in-context] Disabled: adapter_name_or_path is set.")
    elif is_model_from_saves(model_name_or_path):
        print("[Auto in-context] Disabled: model_name_or_path points to a local saves checkpoint.")
    else:
        auto_incontext_examples = load_sg_pair_auto_incontext_examples(
            dataset,
            dataset_dir,
            num_examples=required_num_examples,
        )
        if len(auto_incontext_examples) >= required_num_examples:
            auto_incontext = True
            print("*" * 70)
            print("[Auto in-context] Enabled for SG pair.")
            print(
                f"Example 1 prompt: "
                f"{normalize_sg_pair_user_text(auto_incontext_examples[0]['user_text'], template, text_only=text_only_incontext_examples)[:160]}"
            )
            print(f"Example 1 answer: {auto_incontext_examples[0]['assistant_text'][:160]}")
            if not single_incontext_example:
                print(
                    f"Example 2 prompt: "
                    f"{normalize_sg_pair_user_text(auto_incontext_examples[1]['user_text'], template, text_only=text_only_incontext_examples)[:160]}"
                )
                print(f"Example 2 answer: {auto_incontext_examples[1]['assistant_text'][:160]}")
            if text_only_incontext_examples:
                print(f"[Auto in-context] Template is {template}, so example images will be omitted.")
            if single_incontext_example:
                print(f"[Auto in-context] Template is {template}, so only one example will be used.")
            print("*" * 70)
        else:
            print("[Auto in-context] Disabled: not enough SG pair train examples found.")

    runtime = build_vllm_runtime(
        model_name_or_path=model_name_or_path,
        adapter_name_or_path=adapter_name_or_path,
        dataset=dataset,
        dataset_dir=dataset_dir,
        template=template,
        cutoff_len=cutoff_len,
        max_samples=max_samples,
        vllm_config=vllm_config,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        max_new_tokens=max_new_tokens,
        repetition_penalty=repetition_penalty,
        skip_special_tokens=skip_special_tokens,
        default_system=default_system,
        enable_thinking=enable_thinking,
        seed=seed,
        tensor_parallel_size=tensor_parallel_size,
        pipeline_parallel_size=pipeline_parallel_size,
        max_images=6 if auto_incontext and not text_only_incontext_examples else 4,
        max_num_batched_tokens=max_num_batched_tokens,
        max_num_seqs=max_num_seqs,
    )

    tokenizer = runtime.tokenizer
    tokenizer_module = runtime.tokenizer_module
    template_obj = runtime.template_obj
    processor = tokenizer_module.get("processor")
    train_dataset = runtime.train_dataset

    if len(raw_eval_records) != len(train_dataset):
        raise ValueError(
            f"Raw dataset size mismatch for {dataset}: loaded {len(raw_eval_records)} records but runtime dataset has "
            f"{len(train_dataset)} samples."
        )

    all_prompts: list[str] = []
    all_preds: list[str] = []
    all_labels: list[str] = []
    all_metadata: list[dict[str, Any] | None] = []
    debug_mm_records: list[dict[str, Any]] = []
    token_stats = init_token_stats()
    input_exceed_examples: list[dict[str, Any]] = []
    output_exceed_examples: list[dict[str, Any]] = []
    preview_printed = 0

    model_predict_start_time = time.time()
    total_samples = len(train_dataset)
    resume_from = setup_resume(save_name, total_samples)
    prediction_file = open_prediction_file(save_name, resume_from=resume_from) if resume_from < total_samples else None
    done_batches = resume_from // batch_size
    for batch_start in tqdm(
        range(resume_from, total_samples, batch_size),
        desc="Processing batched inference",
        initial=done_batches,
        total=(total_samples + batch_size - 1) // batch_size,
    ):
        batch = train_dataset[batch_start : min(batch_start + batch_size, len(train_dataset))]
        vllm_inputs: list[dict[str, Any]] = []
        prompts: list[str] = []
        labels: list[str] = []
        metadatas: list[dict[str, Any] | None] = []
        batch_sample_indices: list[int] = []

        for batch_offset in range(len(batch["input_ids"])):
            sample_index = batch_start + batch_offset
            metadata = batch.get("metadata", [None] * len(batch["input_ids"]))[batch_offset]
            raw_images_for_debug = batch["images"][batch_offset]
            record = raw_eval_records[sample_index]

            actual_user_prompt = normalize_sg_pair_user_text(record["user_text"], template)
            actual_user_prompt = append_sg_pair_label_format_note(actual_user_prompt) or ""

            messages, incontext_extra_images = build_sg_pair_messages(
                actual_user_prompt=actual_user_prompt,
                template=template,
                auto_incontext_examples=auto_incontext_examples if auto_incontext else None,
            )

            if batch["images"][batch_offset] is not None:
                all_images_for_processing = incontext_extra_images + normalize_image_list(
                    batch["images"][batch_offset]
                )
            else:
                all_images_for_processing = incontext_extra_images

            processed_messages = template_obj.mm_plugin.process_messages(
                messages,
                all_images_for_processing,
                batch["videos"][batch_offset] or [],
                batch["audios"][batch_offset] or [],
                processor,
            )
            processed_messages = processed_messages + [{"role": "assistant", "content": ""}]
            input_ids_to_use, _ = template_obj.encode_oneturn(
                tokenizer=tokenizer,
                messages=processed_messages,
                system=None,
                tools="",
            )

            update_input_token_stats(
                token_stats,
                len(input_ids_to_use),
                cutoff_len,
                "inference",
                sample_index,
                input_exceed_examples,
            )

            if batch["images"][batch_offset] is not None:
                image_input = incontext_extra_images + normalize_image_list(batch["images"][batch_offset])
                multi_modal_data, video_metadata_kwargs = build_regularized_mm_data(
                    template_obj=template_obj,
                    tokenizer_module=tokenizer_module,
                    template=template,
                    images=image_input,
                    image_max_pixels=image_max_pixels,
                    image_min_pixels=image_min_pixels,
                    video_fps=video_fps,
                    video_maxlen=video_maxlen,
                )
            elif batch["videos"][batch_offset] is not None:
                multi_modal_data, video_metadata_kwargs = build_regularized_mm_data(
                    template_obj=template_obj,
                    tokenizer_module=tokenizer_module,
                    template=template,
                    videos=batch["videos"][batch_offset],
                    image_max_pixels=image_max_pixels,
                    image_min_pixels=image_min_pixels,
                    video_fps=video_fps,
                    video_maxlen=video_maxlen,
                )
            elif batch["audios"][batch_offset] is not None:
                multi_modal_data, video_metadata_kwargs = build_regularized_mm_data(
                    template_obj=template_obj,
                    tokenizer_module=tokenizer_module,
                    template=template,
                    audios=batch["audios"][batch_offset],
                    image_max_pixels=image_max_pixels,
                    image_min_pixels=image_min_pixels,
                    video_fps=video_fps,
                    video_maxlen=video_maxlen,
                )
            else:
                multi_modal_data = None
                video_metadata_kwargs = None

            if debug_mm and len(debug_mm_records) < max(debug_mm_samples, 0):
                debug_record = build_mm_debug_record(
                    sample_index=sample_index,
                    model_name_or_path=runtime.model_args.model_name_or_path,
                    template=template,
                    sys_prompt_name=None,
                    use_system_prompt=False,
                    system_prompt=None,
                    user_prompt_for_debug=actual_user_prompt,
                    prompt_token_ids=input_ids_to_use,
                    tokenizer=tokenizer,
                    processor=processor,
                    raw_images=raw_images_for_debug,
                    multi_modal_data=multi_modal_data,
                    max_model_len=int(runtime.engine_args["max_model_len"]),
                )
                debug_mm_records.append(debug_record)
                print(f"[DEBUG_MM] {json.dumps(debug_record, ensure_ascii=False)}")

            vllm_input_data = {"prompt_token_ids": input_ids_to_use, "multi_modal_data": multi_modal_data}
            if video_metadata_kwargs is not None:
                vllm_input_data["mm_processor_kwargs"] = video_metadata_kwargs

            vllm_inputs.append(vllm_input_data)
            batch_sample_indices.append(sample_index)
            prompts.append(tokenizer.decode(input_ids_to_use, skip_special_tokens=skip_special_tokens))
            labels.append(record["assistant_text"])
            metadatas.append(metadata)

        results = runtime.llm.generate(vllm_inputs, runtime.sampling_params, lora_request=runtime.lora_request)
        preds = []
        for local_idx, result in enumerate(results):
            output = result.outputs[0]
            preds.append(output.text)
            if preview_printed < 3:
                print_inference_sample_preview(
                    stage="Inference",
                    sample_index=batch_sample_indices[local_idx],
                    prompt=prompts[local_idx],
                    answer=output.text,
                )
                preview_printed += 1
            update_output_token_stats(
                token_stats,
                count_generated_tokens(output, tokenizer),
                max_new_tokens,
                "inference",
                batch_sample_indices[local_idx],
                output_exceed_examples,
            )

        all_prompts.extend(prompts)
        all_preds.extend(preds)
        all_labels.extend(labels)
        all_metadata.extend(metadatas)

        if prediction_file is not None:
            flush_batch_predictions(
                prediction_file,
                prompts=prompts,
                preds=preds,
                labels=labels,
                metadata_list=metadatas,
            )

        collect_garbage()

    model_predict_end_time = time.time()
    if debug_mm:
        save_debug_mm_records(debug_mm_dump_path, debug_mm_records)

    if prediction_file is not None:
        prediction_file.close()
        print(f"[Resume] Prediction file closed: {save_name}")
    elif resume_from < total_samples:
        write_prediction_results(
            save_name=save_name,
            prompts=all_prompts,
            preds=all_preds,
            labels=all_labels,
            metadata_list=all_metadata,
        )
    else:
        # As in vllm_infer_without_system_prompt.py: keep an already
        # complete file instead of overwriting it with the empty in-memory results.
        print(f"[Resume] Existing complete prediction file kept: {save_name}")
    print_vllm_token_summary(
        token_stats,
        cutoff_len,
        max_new_tokens,
        input_exceed_examples,
        output_exceed_examples,
    )

    if matrix_save_name is not None:
        save_matrix_metrics(
            save_name=save_name,
            matrix_save_name=matrix_save_name,
            predict_time=model_predict_end_time - model_predict_start_time,
            preparation_time=model_predict_start_time - runtime.model_preparation_start_time,
            num_steps=len(range(0, len(train_dataset), batch_size)),
        )


if __name__ == "__main__":
    run_with_optional_yaml(vllm_infer_sg_pair)
