# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

from __future__ import annotations

import os
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def resolve_incontext_image(path: str, source_file: str | os.PathLike[str]) -> str:
    """Return the path of an in-context example image.

    The example images are frames of the training sets of GazeFollow, VideoAttentionTarget and ChildPlay. They are not
    distributed with this repository: the example files give their path in the raw datasets, relative to the
    repository root (``data/raw/...``, see README > Data).
    """
    resolved = Path(path) if Path(path).is_absolute() else REPO_ROOT / path
    if not resolved.is_file():
        raise FileNotFoundError(
            f"In-context example image not found: {resolved} (listed in {source_file}). The example images are frames "
            "of the raw datasets and are not part of this repository; download the datasets and place or link them "
            "under data/raw/ (README > Data, scripts/setup_site.sh)."
        )
    return str(resolved)


def use_text_only_incontext_examples(template: str) -> bool:
    """Return whether the template omits example images by default."""
    return template.lower() in {"llava_next", "intern_vl"}


def use_single_incontext_example(template: str) -> bool:
    """Return whether the template keeps only one example by default."""
    return template.lower() == "llava_next"


def resolve_incontext_example_policy(
    template: str,
    force_full_incontext_examples: bool = False,
    force_text_only_incontext_examples: bool = False,
    force_incontext_num_examples: int | None = None,
) -> tuple[bool, bool, int]:
    """Resolve the in-context example policy, overriding template defaults if requested."""
    single_incontext_example = use_single_incontext_example(template)
    text_only_incontext_examples = use_text_only_incontext_examples(template)
    num_incontext_examples = 1 if single_incontext_example else 2

    if force_incontext_num_examples is not None and force_incontext_num_examples not in {1, 2}:
        raise ValueError(f"force_incontext_num_examples only supports 1 or 2, got {force_incontext_num_examples}.")

    if force_full_incontext_examples and force_text_only_incontext_examples:
        raise ValueError("force_full_incontext_examples and force_text_only_incontext_examples cannot both be true.")

    # Full image+text examples requested: override the template's text-only / single-example default.
    if force_full_incontext_examples:
        text_only_incontext_examples = False
        single_incontext_example = False
        num_incontext_examples = 2

    # Text-only examples requested: override the template's image+text default.
    if force_text_only_incontext_examples:
        text_only_incontext_examples = True

    if force_incontext_num_examples is not None:
        num_incontext_examples = force_incontext_num_examples
        single_incontext_example = force_incontext_num_examples == 1

    return single_incontext_example, text_only_incontext_examples, num_incontext_examples
