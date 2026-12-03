# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from PIL import Image


def _load_openai_module_with_stubs(monkeypatch: pytest.MonkeyPatch):
    """Load the OpenAI inference entry point with minimal stubs, without the full training environment."""
    common_module = ModuleType("inference.common")
    common_module.NON_QWEN_COORD_NOTE = "You MUST output normalized coordinates as float values between 0.0 and 1.0."

    def _append_non_qwen_coord_note(prompt: str | None, is_non_qwen: bool) -> str | None:
        """Append the non-Qwen coordinate note to the user prompt when needed."""
        if not prompt or not is_non_qwen:
            return prompt
        if common_module.NON_QWEN_COORD_NOTE in prompt:
            return prompt
        return f"{prompt}\n{common_module.NON_QWEN_COORD_NOTE}"

    written_predictions: dict[str, object] = {}
    common_module.append_non_qwen_coord_note = _append_non_qwen_coord_note
    common_module.draw_bbox_on_image = lambda image_path, bbox: Image.open(image_path).convert("RGB")
    common_module.encode_image_to_base64 = lambda image, image_max_pixels, image_min_pixels: "stub-image"
    common_module.format_openai_messages_for_preview = lambda messages: json.dumps(messages, ensure_ascii=False)
    common_module.is_model_from_saves = lambda model_name_or_path: False
    common_module.is_incontext_prompt = lambda prompt_name: prompt_name == "PrInContext-CoT"
    common_module.load_auto_incontext_examples = lambda *args, **kwargs: []
    common_module.load_incontext_examples = lambda *args, **kwargs: {}
    common_module.load_raw_dataset = lambda *args, **kwargs: []
    common_module.load_system_prompt = lambda *args, **kwargs: "System prompt"
    common_module.normalize_incontext_example_user_text = lambda text, *args, **kwargs: text or ""
    common_module.normalize_response_coord_text = lambda text, scale=1000.0: (
        text.replace("[300, 400]", "[0.3, 0.4]").replace("[500, 600]", "[0.5, 0.6]") if text else text
    )
    common_module.normalize_user_prompt_for_non_qwen = lambda text, *args, **kwargs: text
    common_module.print_inference_sample_preview = lambda **kwargs: None
    common_module.run_with_optional_yaml = lambda func: None
    common_module.save_matrix_metrics = lambda **kwargs: None
    common_module.write_prediction_results = lambda **kwargs: written_predictions.update(kwargs)
    common_module.setup_resume = lambda save_name, total_samples: 0

    def _open_prediction_file(save_name: str, *, resume_from: int):
        mode = "a" if resume_from > 0 else "w"
        return open(save_name, mode, encoding="utf-8")

    def _flush_batch_predictions(
        file_handle,
        *,
        prompts,
        preds,
        labels,
        metadata_list,
        prompt_field_value=None,
    ) -> None:
        for index, prompt in enumerate(prompts):
            result = {
                "prompt": prompt_field_value if prompt_field_value is not None else prompt,
                "predict": preds[index],
                "label": labels[index],
            }
            metadata = metadata_list[index]
            if metadata and "head_bbox" in metadata:
                result["head_bbox"] = metadata["head_bbox"]
            file_handle.write(json.dumps(result, ensure_ascii=False) + "\n")
        file_handle.flush()

    common_module.open_prediction_file = _open_prediction_file
    common_module.flush_batch_predictions = _flush_batch_predictions

    monkeypatch.setitem(sys.modules, "inference.common", common_module)

    module_path = Path(__file__).resolve().parents[1] / "inference" / "openai_infer.py"
    spec = importlib.util.spec_from_file_location("test_openai_infer_stubbed", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "test_openai_infer_stubbed", module)
    spec.loader.exec_module(module)
    return module, written_predictions


def test_openai_infer_supports_explicit_incontext_system_prompt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The OpenAI entry point injects explicit CoT in-context examples like the other inference scripts."""
    module, written_predictions = _load_openai_module_with_stubs(monkeypatch)

    query_image = tmp_path / "query.jpg"
    example1_image = tmp_path / "example1.jpg"
    example2_image = tmp_path / "example2.jpg"
    for image_path in (query_image, example1_image, example2_image):
        Image.new("RGB", (16, 16), color="white").save(image_path)

    module.load_system_prompt = lambda *args, **kwargs: "Follow the in-context examples."
    module.load_incontext_examples = lambda **kwargs: {
        "example_key": "example_gazefollow",
        "example1_image_path": str(example1_image),
        "example1_head_bbox": [0.1, 0.2, 0.3, 0.4],
        "example1_text": '[{"inout": 1.0, "gaze_point": [300, 400]}]',
        "example2_image_path": str(example2_image),
        "example2_head_bbox": [0.5, 0.6, 0.7, 0.8],
        "example2_text": '[{"inout": 0.0, "gaze_point": [500, 600]}]',
        "mode": "coord",
    }
    module.load_raw_dataset = lambda dataset, dataset_dir, max_samples: [
        {
            "images": [str(query_image)],
            "metadata": {"mode": "coord", "head_bbox": [0.21, 0.31, 0.41, 0.51]},
            "conversations": [
                {"from": "human", "value": "<image>What is the gaze point?"},
                {"from": "gpt", "value": '[{"inout": 1.0, "gaze_point": [0.2, 0.3]}]'},
            ],
        }
    ]

    openai_calls: list[dict[str, object]] = []

    class _FakeOpenAI:
        """Minimal OpenAI client stub that records request arguments."""

        def __init__(self, **kwargs) -> None:
            self.chat = SimpleNamespace(completions=self)

        def create(self, **kwargs):
            openai_calls.append(kwargs)
            message = SimpleNamespace(content='[{"inout": 1.0, "gaze_point": [0.2, 0.3]}]')
            return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    openai_module = ModuleType("openai")
    openai_module.OpenAI = _FakeOpenAI
    monkeypatch.setitem(sys.modules, "openai", openai_module)

    module.openai_infer(
        model_name="gpt-4o",
        api_key="test-key",
        dataset="gazefollow_test_coord_qwen_sharegpt",
        dataset_dir="data",
        max_samples=1,
        save_name=str(tmp_path / "predictions.jsonl"),
        temperature=0.0,
        max_new_tokens=2048,
        batch_size=1,
        reasoning_effort="xhigh",
        use_system_prompt=True,
        sys_prompt_name="PrInContext-CoT",
        incontext_file=str(tmp_path / "inContext.json"),
    )

    assert len(openai_calls) == 1
    saved_rows = (tmp_path / "predictions.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(saved_rows) == 1
    saved_row = json.loads(saved_rows[0])
    assert openai_calls[0]["max_tokens"] == 2048
    assert openai_calls[0]["extra_body"] == {"reasoning": {"effort": "xhigh", "exclude": True}}
    messages = openai_calls[0]["messages"]
    assert isinstance(messages, list)
    assert [message["role"] for message in messages] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert module.NON_QWEN_COORD_NOTE in messages[0]["content"]
    assert messages[1]["content"][-1]["text"] == "[0.100, 0.200, 0.300, 0.400]"
    assert messages[2]["content"] == '[{"inout": 1.0, "gaze_point": [0.3, 0.4]}]'
    assert messages[3]["content"][-1]["text"] == "[0.500, 0.600, 0.700, 0.800]"
    assert messages[4]["content"] == '[{"inout": 0.0, "gaze_point": [0.5, 0.6]}]'
    assert messages[5]["content"][-1]["text"] == "[0.210, 0.310, 0.410, 0.510]"
    assert saved_row["prompt"] == "PrInContext-CoT"
    assert saved_row["predict"] == '[{"inout": 1.0, "gaze_point": [0.2, 0.3]}]'


def test_openai_infer_does_not_overwrite_completed_resume_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The OpenAI entry point does not clear a results file that is already complete."""
    module, _ = _load_openai_module_with_stubs(monkeypatch)
    save_path = tmp_path / "predictions.jsonl"
    existing_row = {"prompt": "existing", "predict": "done", "label": "label"}
    save_path.write_text(json.dumps(existing_row, ensure_ascii=False) + "\n", encoding="utf-8")

    module.setup_resume = lambda save_name, total_samples: 1
    module.open_prediction_file = lambda save_name, resume_from: pytest.fail(
        "should not reopen completed prediction file"
    )
    module.load_incontext_examples = lambda **kwargs: {
        "example_key": "example_gazefollow",
        "example1_image_path": str(tmp_path / "example1.jpg"),
        "example1_head_bbox": [0.1, 0.2, 0.3, 0.4],
        "example1_text": '[{"inout": 1.0, "gaze_point": [300, 400]}]',
        "example2_image_path": str(tmp_path / "example2.jpg"),
        "example2_head_bbox": [0.5, 0.6, 0.7, 0.8],
        "example2_text": '[{"inout": 0.0, "gaze_point": [500, 600]}]',
        "mode": "coord",
    }
    module.load_raw_dataset = lambda dataset, dataset_dir, max_samples: [
        {
            "images": [],
            "metadata": {"mode": "coord", "head_bbox": [0.21, 0.31, 0.41, 0.51]},
            "conversations": [
                {"from": "human", "value": "<image>What is the gaze point?"},
                {"from": "gpt", "value": '[{"inout": 1.0, "gaze_point": [0.2, 0.3]}]'},
            ],
        }
    ]

    class _FakeOpenAI:
        def __init__(self, **kwargs) -> None:
            self.chat = SimpleNamespace(completions=self)

        def create(self, **kwargs):
            pytest.fail("should not issue API request when resume is already complete")

    openai_module = ModuleType("openai")
    openai_module.OpenAI = _FakeOpenAI
    monkeypatch.setitem(sys.modules, "openai", openai_module)

    module.openai_infer(
        model_name="gpt-4o",
        api_key="test-key",
        dataset="gazefollow_test_coord_qwen_sharegpt",
        dataset_dir="data",
        max_samples=1,
        save_name=str(save_path),
        temperature=0.0,
        batch_size=1,
        use_system_prompt=True,
        sys_prompt_name="PrInContext-CoT",
        incontext_file=str(tmp_path / "inContext.json"),
    )

    assert save_path.read_text(encoding="utf-8") == json.dumps(existing_row, ensure_ascii=False) + "\n"


def test_openai_infer_uses_openrouter_env_defaults(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Without arguments the OpenRouter model and env var key are used by default."""
    module, _ = _load_openai_module_with_stubs(monkeypatch)
    module.load_raw_dataset = lambda dataset, dataset_dir, max_samples: []

    openai_init_kwargs: list[dict[str, object]] = []

    class _FakeOpenAI:
        """Minimal stub that records client init arguments."""

        def __init__(self, **kwargs) -> None:
            openai_init_kwargs.append(kwargs)
            self.chat = SimpleNamespace(completions=self)

        def create(self, **kwargs):
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="[]"))])

    openai_module = ModuleType("openai")
    openai_module.OpenAI = _FakeOpenAI
    monkeypatch.setitem(sys.modules, "openai", openai_module)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-openrouter-key")

    module.openai_infer(
        api_key=None,
        api_base_url="https://openrouter.ai/api/v1",
        dataset="gazefollow_test_coord_qwen_sharegpt",
        dataset_dir="data",
        max_samples=0,
        save_name=str(tmp_path / "predictions.jsonl"),
    )

    assert openai_init_kwargs == [
        {
            "api_key": "test-openrouter-key",
            "base_url": "https://openrouter.ai/api/v1",
        }
    ]
