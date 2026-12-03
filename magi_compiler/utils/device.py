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

"""GPU device introspection helpers delegating to ``magi_compiler.platforms``."""

from typing import Optional, Tuple

from magi_compiler.platforms import current_platform


def device_capability(device: int = 0) -> Tuple[int, int]:
    """Return ``(major, minor)`` for the given accelerator device, or ``(0, 0)`` if unavailable."""
    cap = current_platform.get_device_capability(device)
    return (cap.major, cap.minor)


def device_capability_major(device: int = 0) -> int:
    """Convenience wrapper: just the major-capability int (0 if unavailable)."""
    return device_capability(device)[0]


def has_active_nvlink(device: int) -> Optional[bool]:
    """Whether the platform reports an active high-speed GPU interconnect (NVLink / MTLink)."""
    return current_platform.has_active_nvlink(device)
