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

"""NVIDIA CUDA platform implementation."""

from __future__ import annotations

import contextlib

import torch

from .interface import DeviceCapability, Platform, PlatformEnum, read_pci_numa_node

_CUDA_ERROR_ALREADY_MAPPED = 712


class CudaPlatform(Platform):
    """NVIDIA CUDA accelerator platform."""

    _enum = PlatformEnum.CUDA
    device_name = "cuda"
    device_type = "cuda"
    supports_symm_mem = True
    supports_coalesced_all_gather = True
    supports_concurrent_collectives = True
    runtime_pointwise_autotune = True

    def is_available(self) -> bool:
        return bool(torch.cuda.is_available())

    def current_device(self) -> int:
        return torch.cuda.current_device()

    def synchronize(self) -> None:
        if self.is_available():
            torch.cuda.synchronize()

    def get_torch_device(self, index: int | None = None) -> torch.device:
        device_idx = self.current_device() if index is None else index
        return torch.device("cuda", device_idx)

    def get_device_capability(self, device_id: int | None = None) -> DeviceCapability:
        try:
            if torch.cuda.is_available():
                cap = torch.cuda.get_device_capability() if device_id is None else torch.cuda.get_device_capability(device_id)
                return DeviceCapability(int(cap[0]), int(cap[1]))
        except Exception:
            pass
        return DeviceCapability(0, 0)

    def supports_cutlass_evt(self, device_id: int | None = None) -> bool:
        major = self.get_device_capability(device_id).major
        return major == 9 or major >= 12

    def is_sm90(self, device_id: int | None = None) -> bool:
        return self.get_device_capability(device_id) == (9, 0)

    def has_active_nvlink(self, device_id: int) -> bool | None:
        """Whether NVML reports an active NVLink on this CUDA device; None when NVML cannot tell."""
        try:
            import pynvml

            props = torch.cuda.get_device_properties(device_id)
            pci_bus_id = f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
            pynvml.nvmlInit()
        except Exception:
            return None
        try:
            handle = pynvml.nvmlDeviceGetHandleByPciBusId(pci_bus_id)
            for link in range(pynvml.NVML_NVLINK_MAX_LINKS):
                try:
                    if pynvml.nvmlDeviceGetNvLinkState(handle, link) == pynvml.NVML_FEATURE_ENABLED:
                        return True
                except pynvml.NVMLError:
                    return False
            return False
        except pynvml.NVMLError:
            return None
        finally:
            pynvml.nvmlShutdown()

    def get_device_numa_node(self, device_id: int) -> int | None:
        try:
            props = torch.cuda.get_device_properties(device_id)
            pci_address = f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
        except Exception:
            return None
        return read_pci_numa_node(pci_address)

    def host_register(self, ptr: int, nbytes: int) -> None:
        cudart = torch.cuda.cudart()
        error = cudart.cudaHostRegister(ptr, nbytes, 0)
        if int(error) not in (int(cudart.cudaError.success), _CUDA_ERROR_ALREADY_MAPPED):
            raise RuntimeError(
                f"cudaHostRegister of a {nbytes / 2**20:.1f} MiB host region failed with error code {int(error)}"
            )

    def host_unregister(self, ptr: int) -> None:
        torch.cuda.cudart().cudaHostUnregister(ptr)

    def empty_host_cache(self) -> None:
        if torch.cuda.is_available():
            torch._C._host_emptyCache()

    def emit_nvtx(self, record_shapes: bool = False) -> contextlib.AbstractContextManager:
        return torch.autograd.profiler.emit_nvtx(record_shapes=record_shapes)

    def profiler_start(self) -> None:
        torch.cuda.cudart().cudaProfilerStart()

    def profiler_stop(self) -> None:
        torch.cuda.cudart().cudaProfilerStop()
