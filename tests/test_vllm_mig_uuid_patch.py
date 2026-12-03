# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

from __future__ import annotations

import importlib
import os
import sys
import types


def load_patch_module():
    """Re-import the MIG patch module so tests do not share global state."""
    sys.modules.pop("vllm_mig_uuid_patch", None)
    return importlib.import_module("vllm_mig_uuid_patch")


def build_fake_vllm_platform_classes():
    """Build fake vLLM platform classes that can be monkey-patched."""

    class FakePlatform:
        """Fake vLLM base platform with minimal device id mapping."""

        device_control_env_var = "CUDA_VISIBLE_DEVICES"

        @classmethod
        def device_id_to_physical_device_id(cls, device_id: int):
            device_ids = [item.strip() for item in os.environ[cls.device_control_env_var].split(",")]
            return int(device_ids[device_id])

    class FakeNvmlCudaPlatform(FakePlatform):
        """Fake default NVML path, to check that the torch fallback takes over under MIG."""

        @classmethod
        def get_device_capability(cls, device_id: int = 0):
            return ("nvml_capability", cls.device_id_to_physical_device_id(device_id))

        @classmethod
        def get_device_name(cls, device_id: int = 0) -> str:
            return f"nvml_name:{cls.device_id_to_physical_device_id(device_id)}"

        @classmethod
        def get_device_total_memory(cls, device_id: int = 0) -> int:
            return 1000 + int(cls.device_id_to_physical_device_id(device_id))

        @classmethod
        def get_device_uuid(cls, device_id: int = 0) -> str:
            return f"nvml_uuid:{cls.device_id_to_physical_device_id(device_id)}"

        @classmethod
        def is_fully_connected(cls, physical_device_ids: list[int | str]) -> bool:
            return all(isinstance(device_id, int) for device_id in physical_device_ids)

    class FakeTorchCudaPlatform:
        """Fake torch fallback path returning recognizable sentinel values."""

        @classmethod
        def get_device_capability(cls, device_id: int = 0):
            return ("torch_capability", device_id)

        @classmethod
        def get_device_name(cls, device_id: int = 0) -> str:
            return f"torch_name:{device_id}"

        @classmethod
        def get_device_total_memory(cls, device_id: int = 0) -> int:
            return 2000 + device_id

    return FakePlatform, FakeNvmlCudaPlatform, FakeTorchCudaPlatform


def test_visible_device_helpers_preserve_mig_uuid(monkeypatch) -> None:
    """MIG UUIDs stay strings and are not converted to ints by the helper."""
    patch_module = load_patch_module()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "MIG-abc123,1")

    assert patch_module.get_visible_device_identifiers("CUDA_VISIBLE_DEVICES") == ["MIG-abc123", "1"]
    assert patch_module.has_mig_visible_devices("CUDA_VISIBLE_DEVICES") is True
    assert patch_module.resolve_vllm_physical_device_id(0, "CUDA_VISIBLE_DEVICES") == "MIG-abc123"
    assert patch_module.resolve_vllm_physical_device_id(1, "CUDA_VISIBLE_DEVICES") == 1


def test_visible_device_helpers_preserve_numeric_gpu_ids(monkeypatch) -> None:
    """Full-GPU setups keep the integer index behaviour."""
    patch_module = load_patch_module()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,3")

    assert patch_module.get_visible_device_identifiers("CUDA_VISIBLE_DEVICES") == ["0", "3"]
    assert patch_module.has_mig_visible_devices("CUDA_VISIBLE_DEVICES") is False
    assert patch_module.resolve_vllm_physical_device_id(0, "CUDA_VISIBLE_DEVICES") == 0
    assert patch_module.resolve_vllm_physical_device_id(1, "CUDA_VISIBLE_DEVICES") == 3


def test_patch_vllm_platforms_for_mig_uuid_routes_nvml_queries_to_torch(monkeypatch) -> None:
    """With MIG UUIDs the NVML path falls back to the torch device query."""
    patch_module = load_patch_module()
    platform_cls, nvml_platform_cls, torch_platform_cls = build_fake_vllm_platform_classes()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "MIG-abc123")

    patched = patch_module.patch_vllm_platforms_for_mig_uuid(
        platform_cls=platform_cls,
        nvml_platform_cls=nvml_platform_cls,
        torch_platform_cls=torch_platform_cls,
    )

    assert patched is True
    assert platform_cls.device_id_to_physical_device_id(0) == "MIG-abc123"
    assert nvml_platform_cls.get_device_capability(0) == ("torch_capability", 0)
    assert nvml_platform_cls.get_device_name(0) == "torch_name:0"
    assert nvml_platform_cls.get_device_total_memory(0) == 2000
    assert nvml_platform_cls.get_device_uuid(0) == "MIG-abc123"
    assert nvml_platform_cls.is_fully_connected(["MIG-abc123"]) is False


def test_patch_vllm_platforms_for_mig_uuid_keeps_numeric_path_unchanged(monkeypatch) -> None:
    """Without MIG UUIDs the NVML path is unchanged."""
    patch_module = load_patch_module()
    platform_cls, nvml_platform_cls, torch_platform_cls = build_fake_vllm_platform_classes()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")

    patched = patch_module.patch_vllm_platforms_for_mig_uuid(
        platform_cls=platform_cls,
        nvml_platform_cls=nvml_platform_cls,
        torch_platform_cls=torch_platform_cls,
    )

    assert patched is False
    assert platform_cls.device_id_to_physical_device_id(0) == 0
    assert nvml_platform_cls.get_device_capability(0) == ("nvml_capability", 0)


def test_sitecustomize_uses_env_flag_to_trigger_patch(monkeypatch) -> None:
    """`sitecustomize.py` calls the patch only when the opt-in switch is set."""
    patch_calls: list[str] = []
    fake_patch_module = types.ModuleType("vllm_mig_uuid_patch")

    def fake_maybe_patch_vllm_for_mig_uuid() -> bool:
        patch_calls.append("called")
        return True

    fake_patch_module.maybe_patch_vllm_for_mig_uuid = fake_maybe_patch_vllm_for_mig_uuid
    monkeypatch.setitem(sys.modules, "vllm_mig_uuid_patch", fake_patch_module)
    monkeypatch.setenv("EYEVLM_ENABLE_VLLM_MIG_UUID_PATCH", "1")
    sys.modules.pop("sitecustomize", None)

    sitecustomize = importlib.import_module("sitecustomize")

    assert patch_calls == ["called"]
    assert sitecustomize.PATCH_APPLIED is True


def test_sitecustomize_skips_patch_when_env_flag_is_absent(monkeypatch) -> None:
    """Without the env var, `sitecustomize.py` does not apply the patch."""
    patch_calls: list[str] = []
    fake_patch_module = types.ModuleType("vllm_mig_uuid_patch")

    def fake_maybe_patch_vllm_for_mig_uuid() -> bool:
        patch_calls.append("called")
        return True

    fake_patch_module.maybe_patch_vllm_for_mig_uuid = fake_maybe_patch_vllm_for_mig_uuid
    monkeypatch.setitem(sys.modules, "vllm_mig_uuid_patch", fake_patch_module)
    monkeypatch.delenv("EYEVLM_ENABLE_VLLM_MIG_UUID_PATCH", raising=False)
    sys.modules.pop("sitecustomize", None)

    sitecustomize = importlib.import_module("sitecustomize")

    assert patch_calls == []
    assert sitecustomize.PATCH_APPLIED is False
