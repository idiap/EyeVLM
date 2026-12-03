# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

from inference.social_gaze_text_only import build_text_only_messages


def test_build_text_only_messages_preserves_bbox_prompt_without_media_placeholder() -> None:
    # Given: a PrBase user prompt with coordinates only.
    user_prompt = (
        "Analyze the image and determine whether the people with head boxes at "
        "[755, 121, 869, 325] and [257, 120, 339, 268] are looking at each other."
    )

    # When: build the text-only messages for the blind baseline.
    messages = build_text_only_messages(user_prompt)

    # Then: the messages keep the prompt and contain no image placeholder.
    assert messages == [{"role": "user", "content": user_prompt}]
    assert "<image>" not in messages[0]["content"]


def test_build_text_only_messages_rejects_media_placeholder() -> None:
    # Given / When / Then: input with an image placeholder is rejected.
    try:
        build_text_only_messages("<image>Analyze the two head boxes.")
    except ValueError as exc:
        assert "media placeholder" in str(exc)
    else:
        raise AssertionError("Expected a media-placeholder validation error.")
