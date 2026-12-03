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

# ruff: noqa: D415, E402, I001

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from inference.common import (
    IGNORE_INDEX,
    build_mm_debug_record,
    build_regularized_mm_data,
    build_vllm_runtime,
    collect_garbage,
    count_generated_tokens,
    flush_batch_predictions,
    init_token_stats,
    normalize_image_list,
    open_prediction_file,
    print_inference_sample_preview,
    print_vllm_token_summary,
    run_with_optional_yaml,
    save_debug_mm_records,
    save_matrix_metrics,
    setup_resume,
    update_input_token_stats,
    update_output_token_stats,
    write_prediction_results,
)
from inference.social_gaze_prompts import (
    build_social_user_prompt_from_metadata,
    get_social_gaze_system_prompt,
    load_social_incontext_examples,
    validate_bbox_type,
    validate_prompt_name,
    validate_output_mode,
)


def vllm_infer_social_gaze_with_system_prompt(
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
    temperature: float = 0.0,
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
    social_prompt: str = "PrBase",
    social_bbox_type: str = "coordinates",
    social_output_mode: str = "probability",
    social_task: str | None = None,
    coordinate_format: str | None = None,
    social_incontext_examples_dir: str | None = None,
    debug_mm: bool = False,
    debug_mm_samples: int = 5,
    debug_mm_dump_path: str | None = None,
    disable_custom_all_reduce: bool = False,
) -> None:
    """Run vLLM inference with the ported social gaze system prompt."""
    social_prompt = validate_prompt_name(social_prompt)
    social_bbox_type = validate_bbox_type(social_bbox_type)
    social_output_mode = validate_output_mode(social_output_mode)
    if social_bbox_type != "coordinates":
        raise NotImplementedError("Social gaze vLLM system-prompt inference currently supports coordinates only.")
    is_incontext = social_prompt == "PrInContext-CoT"

    print("*" * 70)
    print("Using social gaze system-prompt inference.")
    print(f"social_prompt={social_prompt}")
    print(f"social_bbox_type={social_bbox_type}")
    print(f"social_output_mode={social_output_mode}")
    print(f"social_task={social_task}")
    print(f"coordinate_format={coordinate_format or 'auto'}")
    print(f"social_incontext_examples_dir={social_incontext_examples_dir or 'default'}")
    print("*" * 70)

    # Plain social gaze inference uses only the target image; in-context uses 2 example images + 1 target.
    # Set vLLM's per-prompt image limit to the real count so profiling does not reserve too much memory.
    max_images_per_prompt = 3 if is_incontext else 1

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
        max_images=max_images_per_prompt,
        max_num_batched_tokens=max_num_batched_tokens,
        max_num_seqs=max_num_seqs,
        disable_custom_all_reduce=disable_custom_all_reduce,
    )

    tokenizer = runtime.tokenizer
    tokenizer_module = runtime.tokenizer_module
    template_obj = runtime.template_obj
    processor = tokenizer_module.get("processor")
    train_dataset = runtime.train_dataset

    all_prompts: list[str] = []
    all_preds: list[str] = []
    all_labels: list[str] = []
    all_metadata: list[dict[str, Any] | None] = []
    debug_mm_records: list[dict[str, Any]] = []
    token_stats = init_token_stats()
    input_exceed_examples: list[dict[str, Any]] = []
    output_exceed_examples: list[dict[str, Any]] = []
    preview_printed = 0
    system_prompt_cache: dict[str, str] = {}
    incontext_examples_cache: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}

    total_samples = len(train_dataset)
    resume_from = setup_resume(save_name, total_samples)
    prediction_file = open_prediction_file(save_name, resume_from=resume_from) if resume_from < total_samples else None

    model_predict_start_time = time.time()
    total_batches = (total_samples + batch_size - 1) // batch_size
    done_batches = resume_from // batch_size
    for batch_start in tqdm(
        range(resume_from, total_samples, batch_size),
        desc="Processing social gaze batched inference",
        initial=done_batches,
        total=total_batches,
    ):
        batch = train_dataset[batch_start : min(batch_start + batch_size, len(train_dataset))]
        vllm_inputs: list[dict[str, Any]] = []
        prompts: list[str] = []
        labels: list[str] = []
        metadatas: list[dict[str, Any] | None] = []
        batch_sample_indices: list[int] = []

        for batch_offset in range(len(batch["input_ids"])):
            metadata = batch.get("metadata", [None] * len(batch["input_ids"]))[batch_offset]
            sample_index = batch_start + batch_offset
            if not isinstance(metadata, dict):
                raise ValueError(f"Social gaze inference requires dict metadata at sample {sample_index}.")
            incontext_extra_images: list[Any] = []

            user_prompt, task, resolved_coordinate_format = build_social_user_prompt_from_metadata(
                metadata,
                template=template,
                bbox_type=social_bbox_type,
                coordinate_format=coordinate_format,
                social_task=social_task,
            )
            if user_prompt is None:
                raise ValueError("Social gaze coordinates mode must produce a text user prompt.")

            system_prompt = system_prompt_cache.get(task)
            if system_prompt is None:
                system_prompt = get_social_gaze_system_prompt(
                    task=task,
                    prompt_name=social_prompt,
                    bbox=social_bbox_type,
                    output_mode=social_output_mode,
                )
                system_prompt_cache[task] = system_prompt
                print("*" * 70)
                print(f"Using social system prompt for task={task}, coordinate_format={resolved_coordinate_format}:")
                print(system_prompt)
                print("*" * 70)

            user_prompt_for_model = _ensure_image_prefix(user_prompt)
            if is_incontext:
                example_dataset_name = str(metadata.get("dataset") or dataset)
                cache_key = (
                    example_dataset_name,
                    task,
                    resolved_coordinate_format,
                    social_output_mode,
                )
                incontext_examples = incontext_examples_cache.get(cache_key)
                if incontext_examples is None:
                    incontext_examples = load_social_incontext_examples(
                        dataset_name=example_dataset_name,
                        task=task,
                        bbox_type=social_bbox_type,
                        coordinate_format=resolved_coordinate_format,
                        output_mode=social_output_mode,
                        examples_dir=social_incontext_examples_dir,
                    )
                    incontext_examples_cache[cache_key] = incontext_examples
                    _print_social_incontext_example_summary(
                        task=task,
                        dataset_name=example_dataset_name,
                        coordinate_format=resolved_coordinate_format,
                        examples=incontext_examples,
                    )

                messages = []
                for example in incontext_examples:
                    messages.extend(
                        [
                            {"role": "user", "content": _ensure_image_prefix(example["user_prompt"])},
                            {"role": "assistant", "content": example["assistant_text"]},
                        ]
                    )
                    incontext_extra_images.append(example["image_path"])
                messages.extend(
                    [
                        {"role": "user", "content": "Examples provided. Now, analyze the following image."},
                        {"role": "user", "content": user_prompt_for_model},
                    ]
                )
                images_for_processing = incontext_extra_images + normalize_image_list(batch["images"][batch_offset])
            else:
                messages = [{"role": "user", "content": user_prompt_for_model}]
                images_for_processing = batch["images"][batch_offset] or []

            processed_messages = template_obj.mm_plugin.process_messages(
                messages,
                images_for_processing,
                batch["videos"][batch_offset] or [],
                batch["audios"][batch_offset] or [],
                processor,
            )
            processed_messages = processed_messages + [{"role": "assistant", "content": ""}]
            input_ids_to_use, _ = template_obj.encode_oneturn(
                tokenizer=tokenizer,
                messages=processed_messages,
                system=system_prompt,
                tools="",
            )

            video_metadata_kwargs = None
            if batch["images"][batch_offset] is not None:
                image_input = normalize_image_list(batch["images"][batch_offset])
                if incontext_extra_images:
                    image_input = incontext_extra_images + image_input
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

            update_input_token_stats(
                token_stats,
                len(input_ids_to_use),
                cutoff_len,
                "social",
                sample_index,
                input_exceed_examples,
            )

            if debug_mm and len(debug_mm_records) < max(debug_mm_samples, 0):
                debug_record = build_mm_debug_record(
                    sample_index=sample_index,
                    model_name_or_path=runtime.model_args.model_name_or_path,
                    template=template,
                    sys_prompt_name=_build_social_prompt_name(task, social_prompt, social_output_mode),
                    use_system_prompt=True,
                    system_prompt=system_prompt,
                    user_prompt_for_debug=user_prompt_for_model,
                    prompt_token_ids=input_ids_to_use,
                    tokenizer=tokenizer,
                    processor=processor,
                    raw_images=batch["images"][batch_offset],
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
            labels.append(
                tokenizer.decode(
                    [token for token in batch["labels"][batch_offset] if token != IGNORE_INDEX],
                    skip_special_tokens=skip_special_tokens,
                )
            )
            metadatas.append(metadata)

        results = runtime.llm.generate(vllm_inputs, runtime.sampling_params, lora_request=runtime.lora_request)
        preds: list[str] = []
        for local_idx, result in enumerate(results):
            output = result.outputs[0]
            preds.append(output.text)
            if preview_printed < 3:
                print_inference_sample_preview(
                    stage="Social gaze",
                    sample_index=batch_sample_indices[local_idx]
                    if local_idx < len(batch_sample_indices)
                    else batch_start + local_idx,
                    prompt=prompts[local_idx],
                    answer=output.text,
                )
                preview_printed += 1
            update_output_token_stats(
                token_stats,
                count_generated_tokens(output, tokenizer),
                max_new_tokens,
                "social",
                batch_sample_indices[local_idx] if local_idx < len(batch_sample_indices) else batch_start + local_idx,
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


def _ensure_image_prefix(prompt: str) -> str:
    """Add the `<image>` placeholder used by LLaMA Factory multimodal templates."""
    stripped = prompt.lstrip()
    if stripped.startswith("<image>"):
        return prompt
    return f"<image>{prompt}"


def _build_social_prompt_name(task: str, prompt_name: str, output_mode: str) -> str:
    """Return the social prompt name for debug logs."""
    return f"social_{task}_{prompt_name}_{output_mode}_label"


def _print_social_incontext_example_summary(
    *,
    task: str,
    dataset_name: str,
    coordinate_format: str,
    examples: list[dict[str, Any]],
) -> None:
    """Print a summary of the social gaze in-context examples."""
    print("*" * 70)
    print(
        f"Using social in-context examples: dataset={dataset_name}, task={task}, coordinate_format={coordinate_format}"
    )
    for index, example in enumerate(examples, start=1):
        print("-" * 70)
        print(f"Example {index} label_name: {example['label_name']}")
        print(f"Example {index} image: {example['image_path']}")
        print(f"Example {index} head_bboxes: {example['head_bboxes']}")
        print(f"Example {index} user prompt: {example['user_prompt']}")
        print(f"Example {index} assistant preview: {example['assistant_text'][:240]}")
    print("*" * 70)


if __name__ == "__main__":
    run_with_optional_yaml(vllm_infer_social_gaze_with_system_prompt)
