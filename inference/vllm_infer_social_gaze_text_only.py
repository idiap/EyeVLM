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

# ruff: noqa: D415, E402, I001, PLR0913

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from inference.common import (
    build_vllm_runtime,
    collect_garbage,
    count_generated_tokens,
    flush_batch_predictions,
    init_token_stats,
    open_prediction_file,
    print_inference_sample_preview,
    print_vllm_token_summary,
    run_with_optional_yaml,
    save_matrix_metrics,
    setup_resume,
    update_input_token_stats,
    update_output_token_stats,
)
from inference.social_gaze_prompts import (
    build_social_user_prompt_from_metadata,
    get_social_gaze_system_prompt,
    validate_bbox_type,
    validate_prompt_name,
    validate_output_mode,
)
from inference.social_gaze_text_only import build_text_only_messages


def vllm_infer_social_gaze_text_only(
    model_name_or_path: str,
    adapter_name_or_path: str | None = None,
    dataset: str = "vat_test_laeo_qwen_sharegpt_meta_text_only",
    dataset_dir: str = "data",
    template: str = "qwen3_vl_nothink",
    cutoff_len: int = 4096,
    max_samples: int | None = None,
    vllm_config: str = "{}",
    save_name: str = "generated_predictions_social_text_only.jsonl",
    matrix_save_name: str | None = None,
    temperature: float = 0.0,
    top_p: float = 0.7,
    top_k: int = 50,
    max_new_tokens: int = 1024,
    repetition_penalty: float = 1.0,
    skip_special_tokens: bool = True,
    default_system: str | None = None,
    enable_thinking: bool = False,
    seed: int | None = 42,
    tensor_parallel_size: int = 1,
    pipeline_parallel_size: int = 1,
    batch_size: int = 256,
    max_num_batched_tokens: int | None = None,
    max_num_seqs: int | None = None,
    social_prompt: str = "PrBase",
    social_bbox_type: str = "coordinates",
    social_output_mode: str = "probability",
    social_task: str | None = None,
    coordinate_format: str | None = None,
    disable_custom_all_reduce: bool = False,
) -> None:
    """Run VAT social gaze PrBase inference without reading images."""
    social_prompt = validate_prompt_name(social_prompt)
    social_bbox_type = validate_bbox_type(social_bbox_type)
    social_output_mode = validate_output_mode(social_output_mode)
    if social_prompt != "PrBase":
        raise ValueError("Text-only blind baseline only supports PrBase (`social_prompt=PrBase`).")
    if social_bbox_type != "coordinates":
        raise ValueError("Text-only blind baseline only supports coordinate head boxes.")

    print("*" * 70)
    print("Using text-only social gaze PrBase inference.")
    print(f"model_name_or_path={model_name_or_path}")
    print(f"dataset={dataset}")
    print(f"template={template}")
    print(f"social_task={social_task}")
    print(f"coordinate_format={coordinate_format or 'auto'}")
    print("multi_modal_input=disabled")
    print("*" * 70)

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
        max_images=0,
        max_num_batched_tokens=max_num_batched_tokens,
        max_num_seqs=max_num_seqs,
        disable_custom_all_reduce=disable_custom_all_reduce,
    )

    tokenizer = runtime.tokenizer
    template_obj = runtime.template_obj
    processor = runtime.tokenizer_module.get("processor")
    train_dataset = runtime.train_dataset
    total_samples = len(train_dataset)
    resume_from = setup_resume(save_name, total_samples)
    if resume_from >= total_samples:
        return

    token_stats = init_token_stats()
    input_exceed_examples: list[dict[str, Any]] = []
    output_exceed_examples: list[dict[str, Any]] = []
    system_prompt_cache: dict[str, str] = {}
    preview_printed = 0
    model_predict_start_time = time.time()
    total_batches = (total_samples + batch_size - 1) // batch_size

    with open_prediction_file(save_name, resume_from=resume_from) as prediction_file:
        for batch_start in tqdm(
            range(resume_from, total_samples, batch_size),
            desc="Processing text-only social gaze inference",
            initial=resume_from // batch_size,
            total=total_batches,
        ):
            batch = train_dataset[batch_start : min(batch_start + batch_size, total_samples)]
            vllm_inputs: list[dict[str, Any]] = []
            prompts: list[str] = []
            labels: list[str] = []
            metadatas: list[dict[str, Any] | None] = []
            sample_indices: list[int] = []

            for batch_offset in range(len(batch["input_ids"])):
                sample_index = batch_start + batch_offset
                metadata = batch.get("metadata", [None] * len(batch["input_ids"]))[batch_offset]
                if not isinstance(metadata, dict):
                    raise ValueError(
                        f"Text-only social gaze inference requires dict metadata at sample {sample_index}."
                    )

                user_prompt, task, resolved_coordinate_format = build_social_user_prompt_from_metadata(
                    metadata,
                    template=template,
                    bbox_type=social_bbox_type,
                    coordinate_format=coordinate_format,
                    social_task=social_task,
                )
                if user_prompt is None:
                    raise ValueError("Text-only coordinate mode must produce a user prompt.")

                system_prompt = system_prompt_cache.get(task)
                if system_prompt is None:
                    system_prompt = get_social_gaze_system_prompt(
                        task=task,
                        prompt_name=social_prompt,
                        bbox=social_bbox_type,
                        output_mode=social_output_mode,
                    )
                    system_prompt_cache[task] = system_prompt
                    print(
                        f"Using PrBase system prompt for task={task}, "
                        f"coordinate_format={resolved_coordinate_format}:\n{system_prompt}"
                    )

                messages = build_text_only_messages(user_prompt)
                processed_messages = template_obj.mm_plugin.process_messages(messages, [], [], [], processor)
                processed_messages.append({"role": "assistant", "content": ""})
                input_ids, _ = template_obj.encode_oneturn(
                    tokenizer=tokenizer,
                    messages=processed_messages,
                    system=system_prompt,
                    tools="",
                )
                update_input_token_stats(
                    token_stats,
                    len(input_ids),
                    cutoff_len,
                    "social_text_only",
                    sample_index,
                    input_exceed_examples,
                )

                vllm_inputs.append({"prompt_token_ids": input_ids})
                prompts.append(tokenizer.decode(input_ids, skip_special_tokens=skip_special_tokens))
                labels.append(f'[{{"label": {metadata["label"]}}}]')
                metadatas.append(metadata)
                sample_indices.append(sample_index)

            results = runtime.llm.generate(vllm_inputs, runtime.sampling_params, lora_request=runtime.lora_request)
            preds: list[str] = []
            for local_index, result in enumerate(results):
                output = result.outputs[0]
                preds.append(output.text)
                if preview_printed < 3:
                    print_inference_sample_preview(
                        stage="Text-only social gaze",
                        sample_index=sample_indices[local_index],
                        prompt=prompts[local_index],
                        answer=output.text,
                    )
                    preview_printed += 1
                update_output_token_stats(
                    token_stats,
                    count_generated_tokens(output, tokenizer),
                    max_new_tokens,
                    "social_text_only",
                    sample_indices[local_index],
                    output_exceed_examples,
                )

            flush_batch_predictions(
                prediction_file,
                prompts=prompts,
                preds=preds,
                labels=labels,
                metadata_list=metadatas,
            )
            collect_garbage()

    predict_time = time.time() - model_predict_start_time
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
            predict_time=predict_time,
            preparation_time=model_predict_start_time - runtime.model_preparation_start_time,
            num_steps=len(range(resume_from, total_samples, batch_size)),
        )


if __name__ == "__main__":
    run_with_optional_yaml(vllm_infer_social_gaze_text_only)
