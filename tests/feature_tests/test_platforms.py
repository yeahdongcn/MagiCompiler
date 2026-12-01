# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for ``magi_compiler.platforms`` and platform-gated compiler hooks."""

from __future__ import annotations

import pytest
import torch
import torch.fx as fx
import torch.nn as nn

from magi_compiler.config import CudaGraphMode, FSDPConfig, OffloadConfig
from magi_compiler.magi_backend.magi_backend import fix_graph_device_placement
from magi_compiler.magi_backend.weight_transfer_pipeline import _validate_weight_transfer_config
from magi_compiler.platforms import (
    DeviceCapability,
    Platform,
    PlatformEnum,
    current_platform,
    get_current_platform,
    reset_current_platform,
    resolve_current_platform,
)
from magi_compiler.platforms.cpu import CpuPlatform
from magi_compiler.platforms.cuda import CudaPlatform
from magi_compiler.platforms.musa import _normalize_pci_address, _translate_dist_backend


@pytest.fixture(autouse=True)
def _restore_platform():
    original = get_current_platform()
    try:
        yield
    finally:
        reset_current_platform(original)


def test_device_capability_comparisons_and_formatting():
    cap = DeviceCapability(9, 0)
    assert cap == (9, 0)
    assert cap >= DeviceCapability(8, 0)
    assert cap.as_version_str() == "9.0"
    assert cap.to_int() == 90


def test_env_override_resolves_cpu_and_cuda_platforms(monkeypatch):
    monkeypatch.setenv("MAGI_PLATFORM", "cpu")
    cpu_plat = resolve_current_platform()
    assert isinstance(cpu_plat, CpuPlatform)
    assert cpu_plat.is_cpu()
    assert not cpu_plat.is_cuda()
    assert not cpu_plat.is_musa()
    assert not cpu_plat.is_cuda_alike()
    assert not cpu_plat.is_available()
    assert cpu_plat.get_torch_device() == torch.device("cpu")
    assert cpu_plat.get_device_capability() == (0, 0)
    assert not cpu_plat.supports_cutlass_evt()
    assert not cpu_plat.supports_symm_mem

    monkeypatch.setenv("MAGI_PLATFORM", "cuda")
    cuda_plat = resolve_current_platform()
    assert isinstance(cuda_plat, CudaPlatform)
    assert cuda_plat.is_cuda()
    assert cuda_plat.is_cuda_alike()
    assert cuda_plat.supports_symm_mem

    monkeypatch.setenv("MAGI_PLATFORM", "invalid_backend")
    with pytest.raises(ValueError, match="Unsupported MAGI_PLATFORM"):
        resolve_current_platform()


def test_current_platform_proxy_tracks_reset():
    reset_current_platform(CpuPlatform())
    assert current_platform.is_cpu()
    reset_current_platform(CudaPlatform())
    assert current_platform.is_cuda()


def test_copy_engine_transport_requires_symm_mem_support():
    reset_current_platform(CpuPlatform())
    with pytest.raises(AssertionError, match="copy_engine"):
        _validate_weight_transfer_config(
            fsdp_config=FSDPConfig(enable_fsdp=True, transport="copy_engine"),
            offload_config=OffloadConfig(),
            cudagraph_mode=CudaGraphMode.NONE,
        )


def test_pin_memory_in_place_skips_unavailable_or_already_pinned_tensors():
    calls: list[tuple[int, int]] = []

    class DummyPlatform(Platform):
        _enum = PlatformEnum.MUSA
        device_type = "musa"

        def is_available(self) -> bool:
            return True

        def host_register(self, ptr: int, nbytes: int) -> None:
            calls.append((ptr, nbytes))

    plat = DummyPlatform()
    cpu_tensor = torch.ones(16, dtype=torch.float32)
    plat.pin_memory_in_place(cpu_tensor)
    assert len(calls) == 1 and calls[0][1] == 64

    # Unavailable platform is a safe no-op.
    assert CpuPlatform().pin_memory_in_place(cpu_tensor) is cpu_tensor


def test_fix_graph_device_placement_rewrites_orig_to_for_musa():
    class FakeMusaPlatform(Platform):
        _enum = PlatformEnum.MUSA
        device_name = "musa"
        device_type = "musa"
        tensor_to_method_names = ("to", "orig_to")

        def get_torch_device(self, index: int | None = None) -> torch.device:
            # Use meta in CPU-only unit tests so example_value.to(target_device) needs no hardware.
            return torch.device("meta")

    reset_current_platform(FakeMusaPlatform())

    graph = fx.Graph()
    x = graph.placeholder("x")
    to_node = graph.call_method("orig_to", args=(x,), kwargs={"device": "cpu"})
    graph.output(to_node)
    gm = fx.GraphModule(nn.Module(), graph)
    x.meta["example_value"] = torch.randn(4, 8)
    to_node.meta["example_value"] = torch.randn(4, 8)

    fix_graph_device_placement(gm)

    assert to_node.kwargs["device"] == torch.device("meta")
    assert x.meta["example_value"].device.type == "meta"


def test_normalize_pci_address_handles_eight_digit_domain():
    assert _normalize_pci_address(b"00000000:1a:00.0\x00") == "0000:1a:00.0"
    assert _normalize_pci_address("0001:02:00.0") == "0001:02:00.0"


def test_translate_dist_backend_handles_composite_specs():
    assert _translate_dist_backend(None) is None
    assert _translate_dist_backend("gloo") == "gloo"
    assert _translate_dist_backend("nccl") == "mccl"
    assert _translate_dist_backend("NCCL") == "mccl"
    assert _translate_dist_backend("cuda:nccl") == "musa:mccl"
    assert _translate_dist_backend("cpu:gloo,cuda:nccl") == "cpu:gloo,musa:mccl"
    assert _translate_dist_backend("cpu:gloo, musa:mccl") == "cpu:gloo, musa:mccl"
