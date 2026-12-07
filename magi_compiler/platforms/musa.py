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

"""Moore Threads MUSA platform implementation."""

from __future__ import annotations

import functools
import importlib
import os

import torch

from .interface import DeviceCapability, Platform, PlatformEnum, read_pci_numa_node

_SUPPLEMENTS_APPLIED = False


def _musa_env_flag(env_name: str, default: bool) -> bool:
    """Parse a boolean environment override without importing downstream MagiCompiler modules."""
    raw = os.environ.get(env_name)
    if raw is None:
        return default
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on", "enabled"}:
        return True
    if normalized in {"0", "false", "no", "n", "off", "disabled"}:
        return False
    return default


def _configure_musa_inductor_defaults(autotune_pointwise: bool | None = None) -> bool:
    """Configure process-wide Inductor defaults on MUSA before any cache hash is computed."""
    enabled = _musa_env_flag("MAGI_MUSA_POINTWISE_AUTOTUNE", default=False) if autotune_pointwise is None else autotune_pointwise
    try:
        import torch._inductor.config as inductor_config

        inductor_config.triton.autotune_pointwise = enabled
        # Inductor's default SubprocPool forks worker processes after MUSA context init,
        # raising RuntimeError("Cannot re-initialize MUSA in forked subprocess") on triton_musa.
        # Set both TORCHINDUCTOR_COMPILE_THREADS and inductor_config.compile_threads so
        # standalone_compile config resets also inherit single-process compilation.
        if not os.environ.get("TORCH_COMPILE_THREADS") and not os.environ.get("TORCHINDUCTOR_COMPILE_THREADS"):
            os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
            inductor_config.compile_threads = 1
    except Exception:
        pass
    return enabled


def _translate_dist_backend(backend: str | None) -> str | None:
    """Translate ``nccl`` and composite ``cuda:nccl`` backend specs to MUSA ``mccl``."""
    if not isinstance(backend, str):
        return backend
    if backend.lower() == "nccl":
        return "mccl"
    parts = [part.strip() for part in backend.split(",")]
    if len(parts) <= 1 and ":" not in backend:
        return backend
    translated: list[str] = []
    changed = False
    for part in parts:
        dev, sep, name = part.partition(":")
        if sep and dev.strip().lower() == "cuda" and name.strip().lower() == "nccl":
            translated.append("musa:mccl")
            changed = True
        elif not sep and part.lower() == "nccl":
            translated.append("mccl")
            changed = True
        else:
            translated.append(part)
    return ",".join(translated) if changed else backend


def _patch_cudart_for_musa() -> None:
    """Expose ``cudaError`` on ``torchada``'s cudart wrapper and ensure MUSA context init."""
    try:
        from torchada._patch import _CudartWrapper

        _CudartWrapper._CUDA_TO_MUSA.setdefault("cudaError", "musaError")
    except Exception:
        pass

    orig_cudart = getattr(torch.cuda, "cudart", None)
    if callable(orig_cudart) and not getattr(orig_cudart, "_magi_musa_wrapped", False):

        @functools.wraps(orig_cudart)
        def _cudart_with_context(*args, **kwargs):
            if hasattr(torch, "musa") and torch.musa.is_available():
                torch.musa.current_stream()
            return orig_cudart(*args, **kwargs)

        _cudart_with_context._magi_musa_wrapped = True  # type: ignore[attr-defined]
        torch.cuda.cudart = _cudart_with_context  # type: ignore[attr-defined]


def _patch_distributed_for_musa() -> None:
    """Supplement ``torchada`` distributed patching with composite backend translation."""
    import torch.distributed as dist

    orig_init = dist.init_process_group
    if not getattr(orig_init, "_magi_musa_wrapped", False):

        @functools.wraps(orig_init)
        def _wrapped_init_process_group(backend=None, *args, **kwargs):
            return orig_init(_translate_dist_backend(backend), *args, **kwargs)

        _wrapped_init_process_group._magi_musa_wrapped = True  # type: ignore[attr-defined]
        dist.init_process_group = _wrapped_init_process_group

    orig_new_group = dist.new_group
    if not getattr(orig_new_group, "_magi_musa_wrapped", False):

        @functools.wraps(orig_new_group)
        def _wrapped_new_group(ranks=None, timeout=None, backend=None, *args, **kwargs):
            if timeout is None:
                return orig_new_group(ranks=ranks, backend=_translate_dist_backend(backend), *args, **kwargs)
            return orig_new_group(ranks=ranks, timeout=timeout, backend=_translate_dist_backend(backend), *args, **kwargs)

        _wrapped_new_group._magi_musa_wrapped = True  # type: ignore[attr-defined]
        dist.new_group = _wrapped_new_group


def _patch_device_mesh_for_musa() -> None:
    """Translate ``DeviceMesh("cuda", ...)`` to ``"musa"`` and attach MCCL when default PG is CPU-only."""
    import torch.distributed as dist
    from torch.distributed.device_mesh import DeviceMesh

    orig_mesh_init = DeviceMesh.__init__
    if getattr(orig_mesh_init, "_magi_musa_wrapped", False):
        return

    @functools.wraps(orig_mesh_init)
    def _wrapped_mesh_init(self, *args, **kwargs):
        if args and args[0] == "cuda":
            args = ("musa", *args[1:])
        elif kwargs.get("device_type") == "cuda":
            kwargs["device_type"] = "musa"

        effective_device_type = args[0] if args else kwargs.get("device_type")
        if (
            effective_device_type == "musa"
            and kwargs.get("_init_backend", True)
            and kwargs.get("backend_override") is None
            and hasattr(torch, "musa")
            and torch.musa.is_available()
            and dist.is_initialized()
            and dist.get_backend() != "fake"
        ):
            default_pg = dist.distributed_c10d._get_default_group()
            try:
                backend_obj = default_pg._get_backend(torch.device("musa"))
                has_musa_backend = backend_obj is not None and backend_obj.name().lower() == "mccl"
            except Exception:
                has_musa_backend = False
            if not has_musa_backend:
                layout = kwargs.get("_layout")
                if layout is not None:
                    ndim = len(layout)
                else:
                    mesh_arg = args[1] if len(args) > 1 else kwargs.get("mesh")
                    ndim = mesh_arg.ndim if isinstance(mesh_arg, torch.Tensor) else torch.as_tensor(mesh_arg).ndim
                kwargs["backend_override"] = (("mccl", None),) * ndim

        return orig_mesh_init(self, *args, **kwargs)

    _wrapped_mesh_init._magi_musa_wrapped = True  # type: ignore[attr-defined]
    DeviceMesh.__init__ = _wrapped_mesh_init  # type: ignore[method-assign]


def _apply_musa_supplements() -> None:
    """Apply narrow, idempotent supplements for surfaces ``torchada`` does not yet cover."""
    global _SUPPLEMENTS_APPLIED
    _configure_musa_inductor_defaults()
    if _SUPPLEMENTS_APPLIED:
        return
    _patch_cudart_for_musa()
    _patch_distributed_for_musa()
    _patch_device_mesh_for_musa()
    _SUPPLEMENTS_APPLIED = True


def _resolve_pymtml_handle(pynvml, device_id: int):
    """Resolve an MTML handle for logical MUSA ``device_id`` via UUID, PCI bus ID, or index."""
    props = torch.musa.get_device_properties(device_id)
    uuid_val = getattr(props, "uuid", None)
    if uuid_val is not None:
        uuid_str = str(uuid_val)
        if not uuid_str.startswith(("GPU-", "MUSA-")):
            for prefix in ("GPU-", ""):
                try:
                    return pynvml.nvmlDeviceGetHandleByUuid(f"{prefix}{uuid_str}")
                except Exception:
                    continue
        else:
            try:
                return pynvml.nvmlDeviceGetHandleByUuid(uuid_str)
            except Exception:
                pass
    if all(hasattr(props, attr) for attr in ("pci_domain_id", "pci_bus_id", "pci_device_id")):
        pci_bus_id = f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
        try:
            return pynvml.nvmlDeviceGetHandleByPciBusId(pci_bus_id)
        except Exception:
            pass
    return pynvml.nvmlDeviceGetHandleByIndex(device_id)


def _normalize_pci_address(raw_bus_id: str | bytes) -> str:
    """Normalize an 8-digit domain SBDF (``00000000:bb:dd.f``) to Linux sysfs ``0000:bb:dd.f``."""
    text = raw_bus_id.decode("utf-8", errors="ignore") if isinstance(raw_bus_id, bytes) else str(raw_bus_id)
    text = text.strip("\x00").strip().lower()
    domain, sep, rest = text.partition(":")
    if not sep:
        return text
    return f"{int(domain, 16):04x}:{rest}"


class MusaPlatform(Platform):
    """Moore Threads MUSA accelerator platform backed by ``torchada`` and ``torch_musa``."""

    _enum = PlatformEnum.MUSA
    device_name = "musa"
    device_type = "musa"

    # MUSA graph capture fails under default "global" capture_error_mode.
    graph_capture_error_mode = "relaxed"

    # torch_musa wraps Tensor.to as orig_to, which Dynamo records in FX call_method nodes.
    tensor_to_method_names = ("to", "orig_to")

    supports_symm_mem = False
    supports_coalesced_all_gather = False
    supports_concurrent_collectives = False
    runtime_pointwise_autotune = False

    def __init__(self) -> None:
        try:
            importlib.import_module("torchada")
        except ImportError:
            pass
        importlib.import_module("torch_musa")
        self.supports_coalesced_all_gather = _musa_env_flag("MAGI_MUSA_COALESCED_ALL_GATHER", default=False)
        self.supports_concurrent_collectives = _musa_env_flag("MAGI_MUSA_CONCURRENT_COLLECTIVES", default=False)
        self.runtime_pointwise_autotune = _configure_musa_inductor_defaults()
        _apply_musa_supplements()

    def is_available(self) -> bool:
        return bool(hasattr(torch, "musa") and torch.musa.is_available())

    def current_device(self) -> int:
        return torch.musa.current_device()

    def synchronize(self) -> None:
        if self.is_available():
            torch.musa.synchronize()

    def get_torch_device(self, index: int | None = None) -> torch.device:
        device_idx = self.current_device() if index is None else index
        return torch.device("musa", device_idx)

    def get_device_capability(self, device_id: int | None = None) -> DeviceCapability:
        try:
            if self.is_available():
                cap = torch.musa.get_device_capability() if device_id is None else torch.musa.get_device_capability(device_id)
                return DeviceCapability(int(cap[0]), int(cap[1]))
        except Exception:
            pass
        return DeviceCapability(0, 0)

    def has_active_nvlink(self, device_id: int) -> bool | None:
        """Query MTLink interconnect status via ``pymtml``; returns None if unavailable."""
        try:
            import pymtml as pynvml

            pynvml.nvmlInit()
        except Exception:
            return None
        try:
            handle = _resolve_pymtml_handle(pynvml, device_id)
            max_links = getattr(pynvml, "NVML_NVLINK_MAX_LINKS", 18)
            enabled_flag = getattr(pynvml, "NVML_FEATURE_ENABLED", 1)
            for link in range(max_links):
                try:
                    if pynvml.nvmlDeviceGetNvLinkState(handle, link) == enabled_flag:
                        return True
                except pynvml.NVMLError:
                    return False
            return False
        except Exception:
            return None
        finally:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass

    def get_device_numa_node(self, device_id: int) -> int | None:
        try:
            props = torch.musa.get_device_properties(device_id)
            if all(hasattr(props, attr) for attr in ("pci_domain_id", "pci_bus_id", "pci_device_id")):
                pci_address = f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
                return read_pci_numa_node(pci_address)
        except Exception:
            pass
        try:
            import pymtml as pynvml

            pynvml.nvmlInit()
            try:
                handle = _resolve_pymtml_handle(pynvml, device_id)
                pci_info = pynvml.nvmlDeviceGetPciInfo(handle)
                raw_bus_id = getattr(pci_info, "busId", None) or getattr(pci_info, "sbdf", None)
                if raw_bus_id is None:
                    return None
                return read_pci_numa_node(_normalize_pci_address(raw_bus_id))
            finally:
                pynvml.nvmlShutdown()
        except Exception:
            return None

    def host_register(self, ptr: int, nbytes: int) -> None:
        cudart = torch.cuda.cudart()
        err = int(cudart.cudaHostRegister(ptr, nbytes, 0))
        if err not in (0, 712):
            raise RuntimeError(f"cudaHostRegister of a {nbytes / 2**20:.1f} MiB host region failed with error code {err}")

    def host_unregister(self, ptr: int) -> None:
        torch.cuda.cudart().cudaHostUnregister(ptr)

    def empty_host_cache(self) -> None:
        if not self.is_available():
            return
        empty_fn = getattr(torch.musa, "empty_host_cache", None)
        if callable(empty_fn):
            empty_fn()
            return
        host_empty = getattr(torch._C, "_host_emptyCache", None)
        if callable(host_empty):
            try:
                host_empty()
            except Exception:
                pass
