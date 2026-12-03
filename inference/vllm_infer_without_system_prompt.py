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
    IGNORE_INDEX,
    append_non_qwen_coord_note,
    build_mm_debug_record,
    build_regularized_mm_data,
    build_vllm_runtime,
    collect_garbage,
    count_generated_tokens,
    draw_bbox_on_image,
    extract_first_user_assistant_turns,
    flush_batch_predictions,
    format_user_prompt,
    init_token_stats,
    is_model_from_saves,
    is_qwen_template,
    load_auto_incontext_examples,
    load_raw_dataset,
    normalize_image_list,
    normalize_incontext_example_user_text,
    normalize_response_coord_text,
    normalize_user_prompt_for_non_qwen,
    open_prediction_file,
    print_inference_sample_preview,
    print_vllm_token_summary,
    run_with_optional_yaml,
    save_debug_mm_records,
    save_matrix_metrics,
    setup_resume,
    update_input_token_stats,
    update_output_token_stats,
    use_single_incontext_example,
    use_text_only_incontext_examples,
    write_prediction_results,
)


LLAVA_NEXT_GAZE_POINT_FORMAT_NOTE = 'Output format: [{"gaze_point": [x, y]}]'


def append_llava_next_output_format_note(prompt: str | None, template: str, dataset_name: str) -> str | None:
    """Append the llava-next-specific gaze-point format note to gaze-point query prompts only."""
    if not prompt or template.lower() != "llava_next" or not dataset_name.endswith("_gaze_sharegpt"):
        return prompt

    prompt = prompt.strip()
    if LLAVA_NEXT_GAZE_POINT_FORMAT_NOTE in prompt:
        return prompt

    return f"{prompt}\n{LLAVA_NEXT_GAZE_POINT_FORMAT_NOTE}"


def has_adapter_name_or_path(adapter_name_or_path: str | None) -> bool:
    """Return whether an adapter path was explicitly provided."""
    return bool(adapter_name_or_path and adapter_name_or_path.strip())


def vllm_infer_without_system_prompt(
    model_name_or_path: str,
    adapter_name_or_path: str | None = None,
    dataset: str = "gazefollow_test_coord_qwen_gaze_sharegpt",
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
    """Run vLLM inference without a system prompt.

    ``enable_auto_incontext=True`` adds two in-context examples taken from the dataset, for base models only (no
    adapter, model outside ``saves/``). Off by default; the paper's fine-tuned evaluations do not use them.
    """
    auto_incontext = False
    auto_incontext_examples: list[dict[str, Any]] | None = None
    raw_eval_items: list[dict[str, Any]] | None = None
    is_non_qwen = not is_qwen_template(template)
    single_incontext_example = use_single_incontext_example(template)
    text_only_incontext_examples = use_text_only_incontext_examples(template)
    required_num_examples = 1 if single_incontext_example else 2
    if is_non_qwen:
        raw_eval_items = load_raw_dataset(dataset, dataset_dir, max_samples)

    if not enable_auto_incontext:
        print("[Auto in-context] Disabled: enable_auto_incontext is false.")
    elif has_adapter_name_or_path(adapter_name_or_path):
        print("[Auto in-context] Disabled: adapter_name_or_path is set.")
    elif not is_model_from_saves(model_name_or_path):
        auto_incontext_examples = load_auto_incontext_examples(
            dataset,
            dataset_dir,
            num_examples=required_num_examples,
        )
        if len(auto_incontext_examples) >= required_num_examples:
            auto_incontext = True
            if raw_eval_items is None:
                raw_eval_items = load_raw_dataset(dataset, dataset_dir, max_samples)
            print("*" * 70)
            print("[Auto in-context] Enabled (non-./saves model + no system prompt).")
            example1_prompt_preview = auto_incontext_examples[0]["user_text"]
            example1_answer_preview = auto_incontext_examples[0]["assistant_text"]
            if is_non_qwen:
                example1_prompt_preview = normalize_incontext_example_user_text(
                    example1_prompt_preview,
                    auto_incontext_examples[0].get("mode"),
                    auto_incontext_examples[0].get("head_bbox"),
                    auto_incontext_examples[0].get("head_bbox_jittered"),
                    template,
                    text_only=text_only_incontext_examples,
                )
                example1_answer_preview = normalize_response_coord_text(example1_answer_preview) or ""
            print(f"Example 1 prompt: {example1_prompt_preview[:160]}")
            print(f"Example 1 answer: {example1_answer_preview[:160]}")
            if not single_incontext_example:
                example2_prompt_preview = auto_incontext_examples[1]["user_text"]
                example2_answer_preview = auto_incontext_examples[1]["assistant_text"]
                if is_non_qwen:
                    example2_prompt_preview = normalize_incontext_example_user_text(
                        example2_prompt_preview,
                        auto_incontext_examples[1].get("mode"),
                        auto_incontext_examples[1].get("head_bbox"),
                        auto_incontext_examples[1].get("head_bbox_jittered"),
                        template,
                        text_only=text_only_incontext_examples,
                    )
                    example2_answer_preview = normalize_response_coord_text(example2_answer_preview) or ""
                print(f"Example 2 prompt: {example2_prompt_preview[:160]}")
                print(f"Example 2 answer: {example2_answer_preview[:160]}")
            if text_only_incontext_examples:
                print(f"[Auto in-context] Template is {template}, so example images will be omitted.")
            if single_incontext_example:
                print(f"[Auto in-context] Template is {template}, so only one example will be used.")
            print("*" * 70)
        else:
            print("[Auto in-context] Disabled: not enough train examples found.")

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
            metadata = batch.get("metadata", [None] * len(batch["input_ids"]))[batch_offset]
            sample_index = batch_start + batch_offset
            raw_images_for_debug = batch["images"][batch_offset]
            user_prompt_for_debug: str | None = None
            custom_input_ids: list[int] | None = None
            incontext_extra_images: list[Any] = []

            should_draw_bbox = (
                isinstance(metadata, dict) and metadata.get("mode") == "bbox" and "head_bbox" in metadata
            )

            if (
                auto_incontext
                and auto_incontext_examples is not None
                and len(auto_incontext_examples) >= required_num_examples
            ):
                if isinstance(metadata, dict):
                    mode = metadata.get("mode")
                    head_bbox = metadata.get("head_bbox")
                    if mode in {"coord", "bbox"}:
                        actual_user_prompt = ""
                        if raw_eval_items is not None and sample_index < len(raw_eval_items):
                            actual_user_prompt, _ = extract_first_user_assistant_turns(raw_eval_items[sample_index])
                        if not actual_user_prompt:
                            actual_user_prompt = format_user_prompt(mode, head_bbox, template)
                        if is_non_qwen:
                            actual_user_prompt = normalize_user_prompt_for_non_qwen(
                                actual_user_prompt,
                                mode,
                                head_bbox=head_bbox,
                                head_bbox_jittered=(
                                    metadata.get("head_bbox_jittered") if isinstance(metadata, dict) else None
                                ),
                            )
                        actual_user_prompt = append_non_qwen_coord_note(actual_user_prompt, is_non_qwen) or ""
                        actual_user_prompt = (
                            append_llava_next_output_format_note(actual_user_prompt, template, dataset) or ""
                        )
                        user_prompt_for_debug = actual_user_prompt

                        ex1 = auto_incontext_examples[0]
                        ex2 = auto_incontext_examples[1] if len(auto_incontext_examples) > 1 else None
                        ex1_user_text = ex1["user_text"]
                        ex1_answer_text = ex1["assistant_text"]
                        if is_non_qwen:
                            ex1_user_text = normalize_incontext_example_user_text(
                                ex1.get("user_text"),
                                ex1.get("mode"),
                                ex1.get("head_bbox"),
                                ex1.get("head_bbox_jittered"),
                                template,
                                text_only=text_only_incontext_examples,
                            )
                            ex1_answer_text = normalize_response_coord_text(ex1_answer_text) or ""
                        messages = [
                            {"role": "user", "content": ex1_user_text},
                            {"role": "assistant", "content": ex1_answer_text},
                        ]

                        if not single_incontext_example and ex2 is not None:
                            ex2_user_text = ex2["user_text"]
                            ex2_answer_text = ex2["assistant_text"]
                            if is_non_qwen:
                                ex2_user_text = normalize_incontext_example_user_text(
                                    ex2.get("user_text"),
                                    ex2.get("mode"),
                                    ex2.get("head_bbox"),
                                    ex2.get("head_bbox_jittered"),
                                    template,
                                    text_only=text_only_incontext_examples,
                                )
                                ex2_answer_text = normalize_response_coord_text(ex2_answer_text) or ""
                            messages.extend(
                                [
                                    {"role": "user", "content": ex2_user_text},
                                    {"role": "assistant", "content": ex2_answer_text},
                                ]
                            )

                        transition_prompt = (
                            "Example provided. Answer the next query in the same JSON format."
                            if single_incontext_example
                            else "Examples provided. Answer the next query in the same JSON format."
                        )
                        messages.extend(
                            [
                                {"role": "user", "content": transition_prompt},
                                {"role": "user", "content": actual_user_prompt},
                            ]
                        )

                        if not text_only_incontext_examples:
                            if (
                                not single_incontext_example
                                and ex2 is not None
                                and mode == "bbox"
                                and isinstance(ex1.get("head_bbox"), list)
                                and isinstance(ex2.get("head_bbox"), list)
                            ):
                                ex1_img = draw_bbox_on_image(ex1["image_path"], ex1["head_bbox"])
                                ex2_img = draw_bbox_on_image(ex2["image_path"], ex2["head_bbox"])
                                incontext_extra_images = [ex1_img, ex2_img]
                            else:
                                ex1_img = Image.open(ex1["image_path"]).convert("RGB")
                                incontext_extra_images = [ex1_img]
                                if not single_incontext_example and ex2 is not None:
                                    ex2_img = Image.open(ex2["image_path"]).convert("RGB")
                                    incontext_extra_images.append(ex2_img)

                        if incontext_extra_images:
                            all_images_for_processing = incontext_extra_images + normalize_image_list(
                                batch["images"][batch_offset]
                            )
                        else:
                            all_images_for_processing = normalize_image_list(batch["images"][batch_offset])

                        processed_messages = template_obj.mm_plugin.process_messages(
                            messages,
                            all_images_for_processing,
                            batch["videos"][batch_offset] or [],
                            batch["audios"][batch_offset] or [],
                            processor,
                        )
                        processed_messages = processed_messages + [{"role": "assistant", "content": ""}]
                        custom_input_ids, _ = template_obj.encode_oneturn(
                            tokenizer=tokenizer,
                            messages=processed_messages,
                            system=None,
                            tools="",
                        )

            if custom_input_ids is None and is_non_qwen:
                actual_user_prompt = ""
                if raw_eval_items is not None and sample_index < len(raw_eval_items):
                    actual_user_prompt, _ = extract_first_user_assistant_turns(raw_eval_items[sample_index])
                elif isinstance(metadata, dict):
                    mode = metadata.get("mode")
                    head_bbox = metadata.get("head_bbox")
                    if mode in {"coord", "bbox"}:
                        actual_user_prompt = format_user_prompt(mode, head_bbox, template)
                        actual_user_prompt = normalize_user_prompt_for_non_qwen(
                            actual_user_prompt,
                            mode,
                            head_bbox=head_bbox,
                            head_bbox_jittered=metadata.get("head_bbox_jittered"),
                        )

                actual_user_prompt = append_non_qwen_coord_note(actual_user_prompt, is_non_qwen) or ""
                actual_user_prompt = append_llava_next_output_format_note(actual_user_prompt, template, dataset) or ""
                if actual_user_prompt:
                    user_prompt_for_debug = actual_user_prompt
                    messages = [{"role": "user", "content": actual_user_prompt}]
                    processed_messages = template_obj.mm_plugin.process_messages(
                        messages,
                        batch["images"][batch_offset] or [],
                        batch["videos"][batch_offset] or [],
                        batch["audios"][batch_offset] or [],
                        processor,
                    )
                    processed_messages = processed_messages + [{"role": "assistant", "content": ""}]
                    custom_input_ids, _ = template_obj.encode_oneturn(
                        tokenizer=tokenizer,
                        messages=processed_messages,
                        system=None,
                        tools="",
                    )

            video_metadata_kwargs = None
            if batch["images"][batch_offset] is not None:
                image_input = batch["images"][batch_offset]
                if should_draw_bbox:
                    processed_images = []
                    for image_item in normalize_image_list(image_input):
                        if isinstance(image_item, str):
                            processed_images.append(draw_bbox_on_image(image_item, metadata["head_bbox"]))
                        else:
                            processed_images.append(image_item)
                    image_input = processed_images

                if incontext_extra_images:
                    image_input = incontext_extra_images + normalize_image_list(image_input)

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

            input_ids_to_use = custom_input_ids if custom_input_ids is not None else batch["input_ids"][batch_offset]
            update_input_token_stats(
                token_stats,
                len(input_ids_to_use),
                cutoff_len,
                "inference",
                sample_index,
                input_exceed_examples,
            )

            if debug_mm and len(debug_mm_records) < max(debug_mm_samples, 0):
                debug_record = build_mm_debug_record(
                    sample_index=sample_index,
                    model_name_or_path=runtime.model_args.model_name_or_path,
                    template=template,
                    sys_prompt_name=None,
                    use_system_prompt=False,
                    system_prompt=None,
                    user_prompt_for_debug=user_prompt_for_debug,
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
            labels.append(
                tokenizer.decode(
                    [token for token in batch["labels"][batch_offset] if token != IGNORE_INDEX],
                    skip_special_tokens=skip_special_tokens,
                )
            )
            metadatas.append(metadata)

        results = runtime.llm.generate(vllm_inputs, runtime.sampling_params, lora_request=runtime.lora_request)
        preds = []
        for local_idx, result in enumerate(results):
            output = result.outputs[0]
            preds.append(output.text)
            if preview_printed < 3:
                print_inference_sample_preview(
                    stage="Inference",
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
                "inference",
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
        # Resume: keep an already complete file instead of overwriting it
        # with the empty in-memory results.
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
    run_with_optional_yaml(vllm_infer_without_system_prompt)
