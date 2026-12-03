# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Runtime system prompt patch helpers."""

# Prompt text, not a password.
THINKING_RESPONSE_TOKEN_LIMIT_NOTE = (  # nosec B105
    "Your entire response, including reasoning and final answer, must not exceed 1000 tokens and avoid repetition."
)


def maybe_append_reasoning_token_limit_note(
    prompt_text: str,
    *,
    template: str,
    sys_prompt_name: str,
    enable_thinking: bool,
) -> str:
    """Append a reasoning-length limit to the system prompt for the given thinking + no-CoT setting."""
    if not enable_thinking:
        return prompt_text

    if template.lower() != "qwen3_vl":
        return prompt_text

    if sys_prompt_name != "PrBase":
        return prompt_text

    if THINKING_RESPONSE_TOKEN_LIMIT_NOTE in prompt_text:
        return prompt_text

    return f"{prompt_text.rstrip()}\n\n{THINKING_RESPONSE_TOKEN_LIMIT_NOTE}"
