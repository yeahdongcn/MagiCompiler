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

"""Platform discovery and lazy singleton initialization for MagiCompiler.

Modeled after the platform abstraction in ``vllm-omni`` and ``sglang``:
* ``bootstrap_platform()`` activates ``torchada`` early on MUSA before any
  downstream module binds ``torch.cuda`` / ``torch._C`` / ``torch.library`` symbols.
* ``current_platform`` lazily resolves to ``MusaPlatform``, ``CudaPlatform``, or
  ``CpuPlatform`` without initializing a device context at import time (fork-safe).
"""

from __future__ import annotations

import importlib
import importlib.util
import os
from typing import TYPE_CHECKING

from .interface import DeviceCapability, Platform, PlatformEnum

if TYPE_CHECKING:
    current_platform: Platform

_current_platform: Platform | None = None


def bootstrap_platform() -> None:
    """Import ``torchada`` and MUSA supplements early when running on MUSA."""
    if importlib.util.find_spec("torchada") is not None:
        try:
            torchada = importlib.import_module("torchada")
            if getattr(torchada, "is_musa_platform", lambda: False)():
                from .musa import _apply_musa_supplements

                _apply_musa_supplements()
        except ImportError:
            pass


def _is_musa_installed() -> bool:
    if importlib.util.find_spec("torchada") is not None:
        try:
            import torchada

            if torchada.is_musa_platform():
                return True
        except Exception:
            pass
    if importlib.util.find_spec("torch_musa") is not None:
        return True
    try:
        import torch

        return bool(hasattr(torch.version, "musa") and torch.version.musa is not None)
    except Exception:
        return False


def _is_cuda_installed() -> bool:
    try:
        import torch

        return getattr(torch.version, "cuda", None) is not None
    except Exception:
        return False


def resolve_current_platform() -> Platform:
    """Resolve and instantiate the active ``Platform`` without touching device contexts."""
    forced = os.environ.get("MAGI_PLATFORM", "").strip().lower()
    if forced:
        if forced == "musa":
            from .musa import MusaPlatform

            return MusaPlatform()
        if forced == "cuda":
            from .cuda import CudaPlatform

            return CudaPlatform()
        if forced == "cpu":
            from .cpu import CpuPlatform

            return CpuPlatform()
        raise ValueError(f"Unsupported MAGI_PLATFORM={forced!r}; expected 'cuda', 'musa', or 'cpu'")

    if _is_musa_installed():
        from .musa import MusaPlatform

        return MusaPlatform()

    if _is_cuda_installed():
        from .cuda import CudaPlatform

        return CudaPlatform()

    from .cpu import CpuPlatform

    return CpuPlatform()


def get_current_platform() -> Platform:
    """Return the cached process-wide ``Platform`` singleton."""
    global _current_platform
    if _current_platform is None:
        _current_platform = resolve_current_platform()
    return _current_platform


def reset_current_platform(platform: Platform | None = None) -> None:
    """Reset or override the cached ``Platform`` singleton (primarily for testing)."""
    global _current_platform
    _current_platform = platform


class _CurrentPlatformProxy:
    """Lazy proxy forwarding attribute access to ``get_current_platform()``."""

    def __getattr__(self, name: str):
        return getattr(get_current_platform(), name)

    def __repr__(self) -> str:
        return repr(get_current_platform())


if not TYPE_CHECKING:
    current_platform = _CurrentPlatformProxy()


__all__ = [
    "DeviceCapability",
    "Platform",
    "PlatformEnum",
    "bootstrap_platform",
    "current_platform",
    "get_current_platform",
    "reset_current_platform",
    "resolve_current_platform",
]
