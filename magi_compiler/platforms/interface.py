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

"""Accelerator platform interface for MagiCompiler."""

from __future__ import annotations

import contextlib
import enum
from typing import NamedTuple

import torch


class PlatformEnum(enum.Enum):
    """Supported accelerator platforms."""

    CUDA = "cuda"
    MUSA = "musa"
    CPU = "cpu"
    UNSPECIFIED = "unspecified"


class DeviceCapability(NamedTuple):
    """Device compute capability ``(major, minor)``."""

    major: int
    minor: int

    def as_version_str(self) -> str:
        return f"{self.major}.{self.minor}"

    def to_int(self) -> int:
        return self.major * 10 + self.minor


class Platform:
    """Base platform interface capturing accelerator-specific capabilities and hooks.

    Standard ``torch.cuda.*`` streams, events, graphs, device constructors, and
    custom-op dispatch keys remain untouched in caller modules: on MUSA,
    ``torchada`` redirects those surfaces transparently, while genuine hardware
    and runtime differences live on ``Platform`` subclasses.
    """

    _enum: PlatformEnum = PlatformEnum.UNSPECIFIED
    device_name: str = "cpu"
    device_type: str = "cpu"

    # Graph capture error mode passed to ``torch.cuda.graph(...)``.
    graph_capture_error_mode: str = "global"

    # Method names Dynamo records on FX ``call_method`` nodes for ``Tensor.to``.
    tensor_to_method_names: tuple[str, ...] = ("to",)

    # Capability flags for optional compiler passes, collective scheduling, and Inductor codegen.
    supports_symm_mem: bool = False
    supports_coalesced_all_gather: bool = True
    supports_concurrent_collectives: bool = True
    runtime_pointwise_autotune: bool = True

    def cache_config_factors(self) -> tuple[object, ...]:
        """Return platform capability flags that affect compiled IR, scheduling, or Inductor codegen."""
        return (
            self.device_type,
            self.supports_symm_mem,
            self.supports_coalesced_all_gather,
            self.supports_concurrent_collectives,
            self.runtime_pointwise_autotune,
        )

    def is_cuda(self) -> bool:
        return self._enum == PlatformEnum.CUDA

    def is_musa(self) -> bool:
        return self._enum == PlatformEnum.MUSA

    def is_cpu(self) -> bool:
        return self._enum == PlatformEnum.CPU

    def is_cuda_alike(self) -> bool:
        return self._enum in (PlatformEnum.CUDA, PlatformEnum.MUSA)

    def is_available(self) -> bool:
        return False

    def current_device(self) -> int:
        return 0

    def synchronize(self) -> None:
        return None

    def get_torch_device(self, index: int | None = None) -> torch.device:
        return torch.device("cpu")

    def get_device_capability(self, device_id: int | None = None) -> DeviceCapability:
        return DeviceCapability(0, 0)

    def supports_cutlass_evt(self, device_id: int | None = None) -> bool:
        return False

    def is_sm90(self, device_id: int | None = None) -> bool:
        return False

    def has_active_nvlink(self, device_id: int) -> bool | None:
        return None

    def get_device_numa_node(self, device_id: int) -> int | None:
        return None

    def host_register(self, ptr: int, nbytes: int) -> None:
        raise NotImplementedError(f"{type(self).__name__} does not support host_register")

    def host_unregister(self, ptr: int) -> None:
        return None

    def pin_memory_in_place(self, tensor: torch.Tensor) -> torch.Tensor:
        """Page-lock a CPU tensor's storage in place, skipping already-pinned or device tensors."""
        if tensor.device.type != "cpu" or tensor.is_pinned():
            return tensor
        if not self.is_available():
            return tensor
        self.host_register(tensor.data_ptr(), tensor.numel() * tensor.element_size())
        return tensor

    def empty_host_cache(self) -> None:
        return None

    def emit_nvtx(self, record_shapes: bool = False) -> contextlib.AbstractContextManager:
        return contextlib.nullcontext()

    def profiler_start(self) -> None:
        return None

    def profiler_stop(self) -> None:
        return None

    def __repr__(self) -> str:
        return f"{type(self).__name__}(device_type={self.device_type!r})"


def read_pci_numa_node(pci_address: str) -> int | None:
    """Read Linux sysfs NUMA node affinity for ``pci_address`` (``dddd:bb:dd.f``)."""
    try:
        with open(f"/sys/bus/pci/devices/{pci_address}/numa_node") as numa_node_file:
            numa_node = int(numa_node_file.read())
    except (OSError, ValueError):
        return None
    return numa_node if numa_node >= 0 else None
