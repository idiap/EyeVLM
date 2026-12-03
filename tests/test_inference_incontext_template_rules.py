# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for template-specific in-context example rules."""

import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from inference.common import use_single_incontext_example, use_text_only_incontext_examples


def test_llava_next_uses_text_only_and_single_example() -> None:
    """llava_next should omit example images and keep only one example."""
    assert use_text_only_incontext_examples("llava_next") is True
    assert use_single_incontext_example("llava_next") is True


def test_intern_vl_uses_text_only_but_keeps_two_examples() -> None:
    """intern_vl should omit example images without collapsing to one example."""
    assert use_text_only_incontext_examples("intern_vl") is True
    assert use_single_incontext_example("intern_vl") is False


def test_qwen_template_keeps_multimodal_two_example_behavior() -> None:
    """Qwen templates should keep image examples and the default example count."""
    assert use_text_only_incontext_examples("qwen3_vl_nothink") is False
    assert use_single_incontext_example("qwen3_vl_nothink") is False
