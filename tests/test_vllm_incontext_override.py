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
from types import ModuleType

import pytest

from inference.incontext_policy import resolve_incontext_example_policy


def _load_common_module_with_stubs(monkeypatch: pytest.MonkeyPatch):
    """Load inference.common with minimal stubs so the test needs no external system libraries."""
    eval_bleu_rouge = ModuleType("eval_bleu_rouge")
    eval_bleu_rouge.compute_metrics = lambda *args, **kwargs: {}

    datasets_module = ModuleType("datasets")
    datasets_module.load_dataset = lambda *args, **kwargs: None

    transformers_module = ModuleType("transformers")
    transformers_module.Seq2SeqTrainingArguments = object

    class _DummyQwen3VLTextConfig:
        """Minimal Qwen3VLTextConfig stub."""

        def __init__(self, *args, **kwargs) -> None:
            self.tie_word_embeddings = False

    transformers_module.Qwen3VLTextConfig = _DummyQwen3VLTextConfig

    llamafactory_module = ModuleType("llamafactory")
    llamafactory_data = ModuleType("llamafactory.data")
    llamafactory_data.get_dataset = lambda *args, **kwargs: None
    llamafactory_data.get_template_and_fix_tokenizer = lambda *args, **kwargs: None
    llamafactory_extras = ModuleType("llamafactory.extras")
    llamafactory_constants = ModuleType("llamafactory.extras.constants")
    llamafactory_constants.IGNORE_INDEX = -100
    llamafactory_misc = ModuleType("llamafactory.extras.misc")
    llamafactory_misc.get_device_count = lambda: 1
    llamafactory_packages = ModuleType("llamafactory.extras.packages")
    llamafactory_packages.is_vllm_available = lambda: False
    llamafactory_hparams = ModuleType("llamafactory.hparams")
    llamafactory_hparams.get_infer_args = lambda args: (None, None, None, None)
    llamafactory_model = ModuleType("llamafactory.model")
    llamafactory_model.load_tokenizer = lambda *args, **kwargs: {}
    vllm_mig_uuid_patch = ModuleType("vllm_mig_uuid_patch")
    vllm_mig_uuid_patch.maybe_patch_vllm_for_mig_uuid = lambda *args, **kwargs: None

    monkeypatch.setitem(sys.modules, "eval_bleu_rouge", eval_bleu_rouge)
    monkeypatch.setitem(sys.modules, "datasets", datasets_module)
    monkeypatch.setitem(sys.modules, "transformers", transformers_module)
    monkeypatch.setitem(sys.modules, "llamafactory", llamafactory_module)
    monkeypatch.setitem(sys.modules, "llamafactory.data", llamafactory_data)
    monkeypatch.setitem(sys.modules, "llamafactory.extras", llamafactory_extras)
    monkeypatch.setitem(sys.modules, "llamafactory.extras.constants", llamafactory_constants)
    monkeypatch.setitem(sys.modules, "llamafactory.extras.misc", llamafactory_misc)
    monkeypatch.setitem(sys.modules, "llamafactory.extras.packages", llamafactory_packages)
    monkeypatch.setitem(sys.modules, "llamafactory.hparams", llamafactory_hparams)
    monkeypatch.setitem(sys.modules, "llamafactory.model", llamafactory_model)
    monkeypatch.setitem(sys.modules, "vllm_mig_uuid_patch", vllm_mig_uuid_patch)

    module_path = Path(__file__).resolve().parents[1] / "inference" / "common.py"
    spec = importlib.util.spec_from_file_location("test_inference_common_stubbed", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "test_inference_common_stubbed", module)
    spec.loader.exec_module(module)
    return module


def test_default_policy_preserves_template_defaults() -> None:
    """By default each template keeps its in-context behaviour."""
    single_example, text_only, num_examples = resolve_incontext_example_policy("qwen3_vl_nothink")
    assert single_example is False
    assert text_only is False
    assert num_examples == 2

    single_example, text_only, num_examples = resolve_incontext_example_policy("intern_vl")
    assert single_example is False
    assert text_only is True
    assert num_examples == 2

    single_example, text_only, num_examples = resolve_incontext_example_policy("llava_next")
    assert single_example is True
    assert text_only is True
    assert num_examples == 1


def test_force_full_examples_override_template_defaults() -> None:
    """Forcing full examples gives every template 2 image+text examples."""
    for template in ("qwen3_vl_nothink", "intern_vl", "llava_next"):
        single_example, text_only, num_examples = resolve_incontext_example_policy(
            template,
            force_full_incontext_examples=True,
            force_incontext_num_examples=2,
        )
        assert single_example is False
        assert text_only is False
        assert num_examples == 2


def test_force_text_only_examples_preserve_requested_shot_count() -> None:
    """Forcing text-only removes example images only, keeping the explicit example count."""
    single_example, text_only, num_examples = resolve_incontext_example_policy(
        "qwen3_vl_nothink",
        force_text_only_incontext_examples=True,
        force_incontext_num_examples=2,
    )
    assert single_example is False
    assert text_only is True
    assert num_examples == 2


def test_invalid_force_incontext_num_examples_is_rejected() -> None:
    """Only 1 or 2 explicit examples are supported."""
    with pytest.raises(ValueError):
        resolve_incontext_example_policy("qwen3_vl_nothink", force_incontext_num_examples=3)


def test_conflicting_full_and_text_only_overrides_are_rejected() -> None:
    """Full and text-only examples cannot both be requested."""
    with pytest.raises(ValueError):
        resolve_incontext_example_policy(
            "qwen3_vl_nothink",
            force_full_incontext_examples=True,
            force_text_only_incontext_examples=True,
        )


def test_load_incontext_examples_selects_dataset_specific_examples(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The in-context image and text keys are chosen from the test dataset."""
    common_module = _load_common_module_with_stubs(monkeypatch)
    # The example frames are read from the raw datasets; this test only checks the resolved paths.
    monkeypatch.setattr(
        common_module, "resolve_incontext_image", lambda path, source_file: str(common_module.REPO_ROOT / path)
    )
    sys_prompt_path = tmp_path / "sys_prompts.yaml"
    sys_prompt_path.write_text(
        "prompt:\n"
        '  example1_gazefollow: \'[{"inout": 1.0, "gaze_point": [0.1, 0.2]}]\'\n'
        '  example2_gazefollow: \'[{"inout": 0.0, "gaze_point": null}]\'\n'
        '  example1_vat: \'[{"inout": 1.0, "gaze_point": [0.3, 0.4]}]\'\n'
        '  example2_vat: \'[{"inout": 0.0, "gaze_point": [0.5, 0.6]}]\'\n'
        '  example1_childplay: \'[{"inout": 1.0, "gaze_point": [0.7, 0.8]}]\'\n'
        '  example2_childplay: \'[{"inout": 0.0, "gaze_point": [0.9, 1.0]}]\'\n',
        encoding="utf-8",
    )
    incontext_path = tmp_path / "inContext.json"
    incontext_path.write_text(
        json.dumps(
            {
                "example_gazefollow": [
                    {"image": "gf_1.jpg", "head_bbox": [0.1, 0.2, 0.3, 0.4]},
                    {"image": "gf_2.jpg", "head_bbox": [0.2, 0.3, 0.4, 0.5]},
                ],
                "example_vat": [
                    {"image": "vat_1.jpg", "head_bbox": [0.11, 0.21, 0.31, 0.41]},
                    {"image": "vat_2.jpg", "head_bbox": [0.22, 0.32, 0.42, 0.52]},
                ],
                "example_childplay": [
                    {"image": "cp_1.jpg", "head_bbox": [0.12, 0.22, 0.32, 0.42]},
                    {"image": "cp_2.jpg", "head_bbox": [0.23, 0.33, 0.43, 0.53]},
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    loaded = common_module.load_incontext_examples(
        sys_prompt_file=str(sys_prompt_path),
        incontext_file=str(incontext_path),
        template="qwen3_vl_nothink",
        mode="coord",
        dataset_name="vat",
        num_examples=2,
    )

    assert loaded["example_key"] == "example_vat"
    assert loaded["example1_text_key"] == "example1_vat"
    assert loaded["example2_text_key"] == "example2_vat"
    assert loaded["example1_image_path"] == str(common_module.REPO_ROOT / "vat_1.jpg")
    assert loaded["example2_image_path"] == str(common_module.REPO_ROOT / "vat_2.jpg")
    assert '"gaze_point": [300, 400]' in loaded["example1_text"]
    assert '"gaze_point": [500, 600]' in loaded["example2_text"]


def test_user_prompt_template_preserves_default_and_formats_fixed_question(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty question template keeps the dataset question; otherwise the question uses Qwen coordinates."""
    common_module = _load_common_module_with_stubs(monkeypatch)
    head_bbox = [0.183, 0.505, 0.319, 0.687]
    fixed_question = (
        "<image>Where is the person whose head is within the bounding box [{x1}, {y1}, {x2}, {y2}] looking at?"
    )

    assert (
        common_module.format_user_prompt_with_template(
            "coord",
            head_bbox,
            "qwen3_vl_nothink",
            None,
        )
        == "<image>[183, 505, 319, 687]"
    )
    assert (
        common_module.format_user_prompt_with_template(
            "coord",
            head_bbox,
            "qwen3_vl_nothink",
            fixed_question,
        )
        == "<image>Where is the person whose head is within the bounding box [183, 505, 319, 687] looking at?"
    )


def test_user_prompt_template_adds_image_placeholder_when_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A CLI template without <image> still keeps the image input."""
    common_module = _load_common_module_with_stubs(monkeypatch)

    assert (
        common_module.format_user_prompt_with_template(
            "coord",
            [0.1, 0.2, 0.3, 0.4],
            "qwen3_vl_nothink",
            "Where is [{x1}, {y1}, {x2}, {y2}]?",
        )
        == "<image>Where is [100, 200, 300, 400]?"
    )


def test_load_incontext_examples_raises_when_dataset_key_is_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing dataset key raises."""
    common_module = _load_common_module_with_stubs(monkeypatch)
    sys_prompt_path = tmp_path / "sys_prompts.yaml"
    sys_prompt_path.write_text(
        'prompt:\n  example1_gazefollow: \'[{"inout": 1.0, "gaze_point": [0.1, 0.2]}]\'\n',
        encoding="utf-8",
    )
    incontext_path = tmp_path / "inContext.json"
    incontext_path.write_text(
        json.dumps(
            {
                "example_gazefollow": [
                    {"image": "gf_1.jpg", "head_bbox": [0.1, 0.2, 0.3, 0.4]},
                ],
                "inContext": [
                    {"image": "other_1.jpg", "head_bbox": [0.5, 0.6, 0.7, 0.8]},
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="example_vat"):
        common_module.load_incontext_examples(
            sys_prompt_file=str(sys_prompt_path),
            incontext_file=str(incontext_path),
            template="qwen3_vl_nothink",
            mode="coord",
            dataset_name="vat",
            num_examples=1,
        )


def test_load_incontext_examples_raises_when_dataset_text_key_is_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing dataset text key raises; other answer keys in the file are not used."""
    common_module = _load_common_module_with_stubs(monkeypatch)
    sys_prompt_path = tmp_path / "sys_prompts.yaml"
    sys_prompt_path.write_text(
        "prompt:\n"
        '  Example1: \'[{"inout": 1.0, "gaze_point": [0.1, 0.2]}]\'\n'
        '  Example2: \'[{"inout": 0.0, "gaze_point": [0.3, 0.4]}]\'\n'
        '  example1_gazefollow: \'[{"inout": 1.0, "gaze_point": [0.5, 0.6]}]\'\n',
        encoding="utf-8",
    )
    incontext_path = tmp_path / "inContext.json"
    incontext_path.write_text(
        json.dumps(
            {
                "example_vat": [
                    {"image": "vat_1.jpg", "head_bbox": [0.11, 0.21, 0.31, 0.41]},
                    {"image": "vat_2.jpg", "head_bbox": [0.22, 0.32, 0.42, 0.52]},
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="example1_vat"):
        common_module.load_incontext_examples(
            sys_prompt_file=str(sys_prompt_path),
            incontext_file=str(incontext_path),
            template="qwen3_vl_nothink",
            mode="coord",
            dataset_name="vat",
            num_examples=2,
        )


def test_incontext_examples_point_to_raw_dataset_frames() -> None:
    """The example images are not shipped: the example files name frames of the raw datasets under data/raw/."""
    repo_root = Path(__file__).resolve().parents[1]
    config = json.loads((repo_root / "prompts" / "inContext.json").read_text(encoding="utf-8"))
    roots = {
        "example_gazefollow": "data/raw/gazefollow_extended/train/",
        "example_vat": "data/raw/videoattentiontarget/images/",
        "example_childplay": "data/raw/childplay/images/",
    }
    for key, root in roots.items():
        assert len(config[key]) == 2
        for example in config[key]:
            assert example["image"].startswith(root)
    social = sorted((repo_root / "prompts" / "social_incontext_examples" / "metadata").rglob("*.json"))
    assert len(social) == 12
    for path in social:
        metadata = json.loads(path.read_text(encoding="utf-8"))
        root = roots["example_vat"] if metadata["dataset"] == "vat" else roots["example_childplay"]
        assert metadata["image"].startswith(root)
    images = [p for p in (repo_root / "prompts").rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    assert images == []


def test_missing_incontext_image_reports_how_to_get_it(tmp_path: Path) -> None:
    """A missing example frame raises an error that points to the dataset download."""
    from inference.incontext_policy import resolve_incontext_image

    with pytest.raises(FileNotFoundError, match="data/raw"):
        resolve_incontext_image("data/raw/does_not_exist/frame.jpg", "prompts/inContext.json")
    frame = tmp_path / "frame.jpg"
    frame.write_bytes(b"x")
    assert resolve_incontext_image(str(frame), "prompts/inContext.json") == str(frame)
