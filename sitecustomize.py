# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

from __future__ import annotations

import os


def is_truthy_env(value: str | None) -> bool:
    """Return whether the opt-in env var is set to a true value."""
    if value is None:
        return False

    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def enable_repo_vllm_mig_uuid_patch() -> bool:
    """Apply the repo's vLLM MIG UUID patch when explicitly enabled."""
    if not is_truthy_env(os.environ.get("EYEVLM_ENABLE_VLLM_MIG_UUID_PATCH")):
        return False

    try:
        from vllm_mig_uuid_patch import maybe_patch_vllm_for_mig_uuid
    except Exception:
        return False

    try:
        return bool(maybe_patch_vllm_for_mig_uuid())
    except Exception:
        return False


# Try to patch at interpreter startup so the parent and vLLM subprocesses behave the same.
PATCH_APPLIED = enable_repo_vllm_mig_uuid_patch()
