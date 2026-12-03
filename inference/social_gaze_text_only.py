# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

from __future__ import annotations

from typing import Final


MEDIA_PLACEHOLDERS: Final = ("<image>", "<video>", "<audio>")


def build_text_only_messages(user_prompt: str) -> list[dict[str, str]]:
    """Wrap a PrBase user prompt into single-turn messages without multimodal input."""
    for placeholder in MEDIA_PLACEHOLDERS:
        if placeholder in user_prompt:
            raise ValueError(f"Text-only social gaze prompt contains media placeholder {placeholder!r}.")
    return [{"role": "user", "content": user_prompt}]
