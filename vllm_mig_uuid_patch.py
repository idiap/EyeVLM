# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

from __future__ import annotations

import os
from typing import Any


_VLLM_MIG_UUID_PATCH_APPLIED = False


def is_mig_device_identifier(device_identifier: object) -> bool:
    """Return whether a device identifier is a MIG UUID."""
    return isinstance(device_identifier, str) and device_identifier.startswith("MIG-")


def get_visible_device_identifiers(device_control_env_var: str) -> list[str]:
    """Read the visible devices of this process, keeping identifiers as written in the env var."""
    raw_value = os.environ.get(device_control_env_var, "")
    if not raw_value:
        return []

    return [item.strip() for item in raw_value.split(",") if item.strip()]


def has_mig_visible_devices(device_control_env_var: str = "CUDA_VISIBLE_DEVICES") -> bool:
    """Return whether this process sees at least one MIG UUID device."""
    return any(
        is_mig_device_identifier(device_id) for device_id in get_visible_device_identifiers(device_control_env_var)
    )


def resolve_vllm_physical_device_id(device_id: int, device_control_env_var: str) -> int | str:
    """Map a vLLM device index to the real device id; MIG UUIDs stay strings, others stay ints."""
    visible_device_ids = get_visible_device_identifiers(device_control_env_var)
    if visible_device_ids:
        physical_device_id = visible_device_ids[device_id]
        if is_mig_device_identifier(physical_device_id):
            return physical_device_id
        return int(physical_device_id)

    return device_id


def patch_vllm_platforms_for_mig_uuid(
    platform_cls: type[Any],
    nvml_platform_cls: type[Any],
    torch_platform_cls: type[Any],
) -> bool:
    """Patch vLLM's CUDA platform at runtime to fall back to torch queries under MIG UUIDs."""
    device_control_env_var = getattr(nvml_platform_cls, "device_control_env_var", "CUDA_VISIBLE_DEVICES")
    if not has_mig_visible_devices(device_control_env_var):
        return False

    original_device_id_to_physical_device_id = platform_cls.device_id_to_physical_device_id.__func__
    original_get_device_capability = nvml_platform_cls.get_device_capability.__func__
    original_get_device_name = nvml_platform_cls.get_device_name.__func__
    original_get_device_total_memory = nvml_platform_cls.get_device_total_memory.__func__
    original_get_device_uuid = nvml_platform_cls.get_device_uuid.__func__
    original_is_fully_connected = nvml_platform_cls.is_fully_connected.__func__

    def _patched_device_id_to_physical_device_id(cls, device_id: int):
        current_env_var = getattr(cls, "device_control_env_var", device_control_env_var)
        return resolve_vllm_physical_device_id(device_id, current_env_var)

    def _patched_get_device_capability(cls, device_id: int = 0):
        physical_device_id = cls.device_id_to_physical_device_id(device_id)
        if is_mig_device_identifier(physical_device_id):
            return torch_platform_cls.get_device_capability(device_id)
        return original_get_device_capability(cls, device_id)

    def _patched_get_device_name(cls, device_id: int = 0) -> str:
        physical_device_id = cls.device_id_to_physical_device_id(device_id)
        if is_mig_device_identifier(physical_device_id):
            return torch_platform_cls.get_device_name(device_id)
        return original_get_device_name(cls, device_id)

    def _patched_get_device_total_memory(cls, device_id: int = 0) -> int:
        physical_device_id = cls.device_id_to_physical_device_id(device_id)
        if is_mig_device_identifier(physical_device_id):
            return torch_platform_cls.get_device_total_memory(device_id)
        return original_get_device_total_memory(cls, device_id)

    def _patched_get_device_uuid(cls, device_id: int = 0) -> str:
        physical_device_id = cls.device_id_to_physical_device_id(device_id)
        if is_mig_device_identifier(physical_device_id):
            return physical_device_id
        return original_get_device_uuid(cls, device_id)

    def _patched_is_fully_connected(cls, physical_device_ids: list[int | str]) -> bool:
        if any(is_mig_device_identifier(device_id) for device_id in physical_device_ids):
            return False
        return original_is_fully_connected(cls, physical_device_ids)

    # Override vLLM's device mapping in this process only; site-packages is not modified.
    platform_cls.device_id_to_physical_device_id = classmethod(_patched_device_id_to_physical_device_id)
    nvml_platform_cls.get_device_capability = classmethod(_patched_get_device_capability)
    nvml_platform_cls.get_device_name = classmethod(_patched_get_device_name)
    nvml_platform_cls.get_device_total_memory = classmethod(_patched_get_device_total_memory)
    nvml_platform_cls.get_device_uuid = classmethod(_patched_get_device_uuid)
    nvml_platform_cls.is_fully_connected = classmethod(_patched_is_fully_connected)

    # The return value is for tests and run summaries; keeping `original` avoids unused-variable warnings.
    _ = original_device_id_to_physical_device_id
    return True


def maybe_patch_vllm_for_mig_uuid() -> bool:
    """Apply the one-time vLLM compatibility patch when MIG UUIDs are detected."""
    global _VLLM_MIG_UUID_PATCH_APPLIED
    if _VLLM_MIG_UUID_PATCH_APPLIED:
        return True

    if not has_mig_visible_devices():
        return False

    try:
        from vllm.platforms.cuda import NonNvmlCudaPlatform, NvmlCudaPlatform
        from vllm.platforms.interface import Platform
    except Exception:
        return False

    patch_applied = patch_vllm_platforms_for_mig_uuid(
        platform_cls=Platform,
        nvml_platform_cls=NvmlCudaPlatform,
        torch_platform_cls=NonNvmlCudaPlatform,
    )
    if patch_applied:
        print("Applied vLLM MIG UUID compatibility patch with torch fallback.")
        _VLLM_MIG_UUID_PATCH_APPLIED = True

    return patch_applied
