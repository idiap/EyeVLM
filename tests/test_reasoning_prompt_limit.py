# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for the runtime prompt limit patch in the thinking + no-CoT setting."""

from inference.system_prompt_runtime import THINKING_RESPONSE_TOKEN_LIMIT_NOTE, maybe_append_reasoning_token_limit_note


def test_append_reasoning_token_limit_for_qwen3_vl_thinking_nocot() -> None:
    """Only the thinking + qwen3_vl + PrBase combination gets the limit appended."""
    prompt = "Base prompt."

    updated = maybe_append_reasoning_token_limit_note(
        prompt,
        template="qwen3_vl",
        sys_prompt_name="PrBase",
        enable_thinking=True,
    )

    assert updated == f"{prompt}\n\n{THINKING_RESPONSE_TOKEN_LIMIT_NOTE}"


def test_skip_reasoning_token_limit_when_enable_thinking_is_disabled() -> None:
    """With thinking off the prompt is unchanged."""
    prompt = "Base prompt."

    updated = maybe_append_reasoning_token_limit_note(
        prompt,
        template="qwen3_vl",
        sys_prompt_name="PrBase",
        enable_thinking=False,
    )

    assert updated == prompt


def test_skip_reasoning_token_limit_for_other_templates_or_prompts() -> None:
    """Other templates or prompts get no limit appended."""
    prompt = "Base prompt."

    updated_for_other_template = maybe_append_reasoning_token_limit_note(
        prompt,
        template="qwen3_vl_nothink",
        sys_prompt_name="PrBase",
        enable_thinking=True,
    )
    updated_for_other_prompt = maybe_append_reasoning_token_limit_note(
        prompt,
        template="qwen3_vl",
        sys_prompt_name="PrCoTStruct",
        enable_thinking=True,
    )

    assert updated_for_other_template == prompt
    assert updated_for_other_prompt == prompt


def test_reasoning_token_limit_note_is_not_duplicated() -> None:
    """The limit is not appended twice."""
    prompt = f"Base prompt.\n\n{THINKING_RESPONSE_TOKEN_LIMIT_NOTE}"

    updated = maybe_append_reasoning_token_limit_note(
        prompt,
        template="qwen3_vl",
        sys_prompt_name="PrBase",
        enable_thinking=True,
    )

    assert updated == prompt
