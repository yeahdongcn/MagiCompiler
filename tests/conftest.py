# Copyright (c) 2025 SandAI. All Rights Reserved.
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

import shutil
from pathlib import Path

import pytest
import torch

from magi_compiler.config import get_compile_config
from magi_compiler.platforms import bootstrap_platform, current_platform

bootstrap_platform()

from .model_definition import MLPConfig, RMSNormConfig

_SYMM_MEM_TEST_FILES = frozenset(
    {"test_symm_bind.py", "test_ce_all_gather.py", "test_copy_engine.py", "test_symm_e2e.py", "test_uneven_shard_transport.py"}
)
_CUTLASS_EVT_TEST_FILES = frozenset({"test_matmul_epilogue_fusion.py"})


def _is_generic_gpu_availability_skip(mark: pytest.Mark) -> bool:
    if mark.name != "skipif" or not mark.args or mark.args[0] is not True:
        return False
    reason = str(mark.kwargs.get("reason", "")).lower()
    if "cuda" not in reason:
        return False
    if any(excl in reason for excl in (">=2", "two ", "2 gpu", "sm80", "sm90", "hopper", "cutlass", "symmetric")):
        return False
    return True


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:  # noqa: ARG001
    """Allow generic GPU tests to run on MUSA while keeping ``torch.cuda.is_available()`` False."""
    if not (current_platform.is_musa() and current_platform.is_available()):
        return

    for item in items:
        filename = Path(str(item.fspath)).name
        if filename in _SYMM_MEM_TEST_FILES and not current_platform.supports_symm_mem:
            item.add_marker(pytest.mark.skip(reason="Symmetric memory transport is not supported on this platform"))
            continue
        if filename in _CUTLASS_EVT_TEST_FILES and not current_platform.supports_cutlass_evt():
            item.add_marker(pytest.mark.skip(reason="CUTLASS EVT epilogue fusion is not supported on this platform"))
            continue
        node: pytest.Node | None = item
        while node is not None:
            node.own_markers = [mark for mark in node.own_markers if not _is_generic_gpu_availability_skip(mark)]
            node = node.parent


@pytest.fixture(scope="function")
def device():
    """Device fixture"""
    return current_platform.get_torch_device() if current_platform.is_available() else torch.device("cpu")


@pytest.fixture(scope="function")
def mlp_config():
    """MLP configuration fixture"""
    return MLPConfig(hidden_size=8, intermediate_size=32, params_dtype=torch.bfloat16)


@pytest.fixture(scope="function")
def rms_norm_config():
    """RMSNorm configuration fixture"""
    return RMSNormConfig(hidden_size=8, eps=1e-6)


@pytest.fixture(scope="function", autouse=True)
def cleanup_cache():
    """Auto cleanup cache fixture, executed before and after each test"""
    shutil.rmtree(get_compile_config().cache_root_dir, ignore_errors=True)
    yield
    shutil.rmtree(get_compile_config().cache_root_dir, ignore_errors=True)
