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

import sys
import types
from types import SimpleNamespace

import pytest
import torch
import torch._inductor.config as inductor_config
import torch.distributed as dist
import torch.fx as fx
import torch.nn as nn
from torch._inductor import ir
from torch._inductor.utils import contains_collective, contains_wait

from magi_compiler.config import CompileConfig, CudaGraphMode, FSDPConfig, OffloadConfig
from magi_compiler.magi_backend.magi_backend import MagiBackend, fix_graph_device_placement
from magi_compiler.magi_backend.magi_compiler_base import MagiCompileState
from magi_compiler.magi_backend.weight_transfer_pipeline import (
    WeightTransferPipeline,
    _validate_weight_transfer_config,
    build_transfer_overlap_passes,
)
from magi_compiler.passes import snode_utils
from magi_compiler.passes.fsdp_overlap import FsdpAutoBucket, FsdpOverlapReorder
from magi_compiler.passes.snode_cost import SnodeCostProfile
from magi_compiler.passes.snode_utils import schedule_waits_after_collectives
from magi_compiler.passes.weight_offload.weight_lifecycle import _collect_cpu_parameters_to_park, _select_meta_weight_names
from magi_compiler.platforms import (
    DeviceCapability,
    Platform,
    PlatformEnum,
    current_platform,
    get_current_platform,
    reset_current_platform,
    resolve_current_platform,
)
from magi_compiler.platforms import musa as musa_platform_mod
from magi_compiler.platforms.cpu import CpuPlatform
from magi_compiler.platforms.cuda import CudaPlatform
from magi_compiler.platforms.musa import MusaPlatform, _normalize_pci_address, _translate_dist_backend
from magi_compiler.utils import OrderedSet


@pytest.fixture(autouse=True)
def _restore_platform():
    import os

    original_platform = get_current_platform()
    original_autotune = inductor_config.triton.autotune_pointwise
    original_threads = inductor_config.compile_threads
    original_env_threads = os.environ.get("TORCHINDUCTOR_COMPILE_THREADS")
    try:
        yield
    finally:
        inductor_config.triton.autotune_pointwise = original_autotune
        inductor_config.compile_threads = original_threads
        if original_env_threads is None:
            os.environ.pop("TORCHINDUCTOR_COMPILE_THREADS", None)
        else:
            os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = original_env_threads
        reset_current_platform(original_platform)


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


@pytest.fixture
def stub_torch_musa(monkeypatch):
    """Provide a lightweight ``torch_musa`` stub so ``MusaPlatform`` can instantiate on CPU."""
    if "torch_musa" not in sys.modules:
        monkeypatch.setitem(sys.modules, "torch_musa", types.ModuleType("torch_musa"))
    monkeypatch.setattr(musa_platform_mod, "_SUPPLEMENTS_APPLIED", True)


def test_musa_platform_capability_defaults_and_env_overrides(monkeypatch, stub_torch_musa):
    cuda_plat = CudaPlatform()
    assert cuda_plat.supports_coalesced_all_gather is True
    assert cuda_plat.supports_concurrent_collectives is True
    assert cuda_plat.runtime_pointwise_autotune is True

    monkeypatch.delenv("MAGI_MUSA_COALESCED_ALL_GATHER", raising=False)
    monkeypatch.delenv("MAGI_MUSA_CONCURRENT_COLLECTIVES", raising=False)
    monkeypatch.delenv("MAGI_MUSA_POINTWISE_AUTOTUNE", raising=False)
    inductor_config.triton.autotune_pointwise = True

    musa_default = MusaPlatform()
    assert musa_default.is_musa()
    assert musa_default.is_cuda_alike()
    assert musa_default.supports_symm_mem is False
    assert musa_default.supports_coalesced_all_gather is False
    assert musa_default.supports_concurrent_collectives is False
    assert musa_default.runtime_pointwise_autotune is False
    assert inductor_config.triton.autotune_pointwise is False

    monkeypatch.setenv("MAGI_MUSA_COALESCED_ALL_GATHER", "1")
    monkeypatch.setenv("MAGI_MUSA_CONCURRENT_COLLECTIVES", "true")
    monkeypatch.setenv("MAGI_MUSA_POINTWISE_AUTOTUNE", "1")
    musa_overridden = MusaPlatform()
    assert musa_overridden.supports_coalesced_all_gather is True
    assert musa_overridden.supports_concurrent_collectives is True
    assert musa_overridden.runtime_pointwise_autotune is True
    assert inductor_config.triton.autotune_pointwise is True

    monkeypatch.setenv("MAGI_MUSA_POINTWISE_AUTOTUNE", "0")
    musa_autotune_off = MusaPlatform()
    assert musa_autotune_off.runtime_pointwise_autotune is False
    assert inductor_config.triton.autotune_pointwise is False


def test_fsdp_auto_bucket_gated_on_supports_coalesced_all_gather(monkeypatch, stub_torch_musa):
    fsdp_cfg = FSDPConfig(enable_fsdp=True, bucket_mode="auto", cost_mode="analytical")

    monkeypatch.delenv("MAGI_MUSA_COALESCED_ALL_GATHER", raising=False)
    reset_current_platform(MusaPlatform())
    musa_passes = build_transfer_overlap_passes(
        fsdp_config=fsdp_cfg,
        offload_config=OffloadConfig(),
        transfer_link_sharing="off",
        loads_inserted=False,
        default_passes=None,
    )
    assert [type(p) for p in musa_passes] == [SnodeCostProfile, FsdpOverlapReorder]

    monkeypatch.setenv("MAGI_MUSA_COALESCED_ALL_GATHER", "1")
    reset_current_platform(MusaPlatform())
    musa_enabled_passes = build_transfer_overlap_passes(
        fsdp_config=fsdp_cfg,
        offload_config=OffloadConfig(),
        transfer_link_sharing="off",
        loads_inserted=False,
        default_passes=None,
    )
    assert [type(p) for p in musa_enabled_passes] == [SnodeCostProfile, FsdpAutoBucket, FsdpOverlapReorder]

    reset_current_platform(CudaPlatform())
    cuda_passes = build_transfer_overlap_passes(
        fsdp_config=fsdp_cfg,
        offload_config=OffloadConfig(),
        transfer_link_sharing="off",
        loads_inserted=False,
        default_passes=None,
    )
    assert [type(p) for p in cuda_passes] == [SnodeCostProfile, FsdpAutoBucket, FsdpOverlapReorder]


def test_musa_pointwise_autotune_cache_hash_invariance(monkeypatch, stub_torch_musa, tmp_path):
    monkeypatch.setenv("MAGI_PLATFORM", "musa")
    monkeypatch.setenv("MAGI_MUSA_POINTWISE_AUTOTUNE", "0")
    monkeypatch.delenv("MAGI_MUSA_COALESCED_ALL_GATHER", raising=False)
    monkeypatch.delenv("MAGI_MUSA_CONCURRENT_COLLECTIVES", raising=False)

    # Start from uninitialized platform singleton with PyTorch default autotune_pointwise=True
    # to verify that lazy resolution on first MagiBackend init sets autotune_pointwise BEFORE hashing.
    inductor_config.triton.autotune_pointwise = True
    reset_current_platform(None)

    conf = CompileConfig(cache_root_dir=str(tmp_path), disable_cache=True)

    def _dummy_fn(x: torch.Tensor) -> torch.Tensor:
        return x + 1.0

    state1 = MagiCompileState(obj=_dummy_fn, compile_config=conf, model_tag="hash_test", dynamic_arg_dims={})
    aot_path_before = state1.aot_compilation_path

    reset_current_platform(None)
    inductor_config.triton.autotune_pointwise = True
    backend1 = MagiBackend(conf, "hash_test", OrderedSet(), {})
    assert inductor_config.triton.autotune_pointwise is False
    inductor_cfg_before = inductor_config.save_config()
    inductor_hash_1 = backend1._inductor_compile_config_hash
    compiler_hash_1 = backend1.compiler_manager.hash
    pass_mgr_uuid_1 = backend1.inductor_compile_config[conf.post_grad_pass].uuid()

    # Compile a tiny CPU FX graph through InductorStandaloneAdaptor to confirm compile()
    # never mutates autotune_pointwise or drifts hashes for subsequent RestartAnalysis retries.
    graph = fx.Graph()
    x_node = graph.placeholder("x")
    out_node = graph.call_function(torch.ops.aten.add.Tensor, args=(x_node, 1.0))
    graph.output((out_node,))
    gm = fx.GraphModule(nn.Module(), graph)
    sample_x = torch.ones(4, 4)
    x_node.meta["example_value"] = sample_x
    out_node.meta["example_value"] = sample_x + 1.0

    compiled_fn = backend1.compiler_manager.compile(
        gm, (sample_x,), dict(backend1.inductor_compile_config), graph_index=0, num_graphs=1, runtime_shape=4
    )
    assert compiled_fn is not None
    assert inductor_config.triton.autotune_pointwise is False
    assert inductor_config.save_config() == inductor_cfg_before

    backend2 = MagiBackend(conf, "hash_test", OrderedSet(), {})
    assert backend2._inductor_compile_config_hash == inductor_hash_1
    assert backend2.compiler_manager.hash == compiler_hash_1
    assert backend2.inductor_compile_config[conf.post_grad_pass].uuid() == pass_mgr_uuid_1
    assert state1.aot_compilation_path == aot_path_before

    # Toggling MAGI_MUSA_POINTWISE_AUTOTUNE=1 in a new session produces a distinct cache key.
    monkeypatch.setenv("MAGI_MUSA_POINTWISE_AUTOTUNE", "1")
    reset_current_platform(None)
    backend_autotune_on = MagiBackend(conf, "hash_test", OrderedSet(), {})
    assert inductor_config.triton.autotune_pointwise is True
    assert backend_autotune_on.compiler_manager.hash != compiler_hash_1
    assert state1.aot_compilation_path != aot_path_before


def test_schedule_waits_after_collectives_synthetic_snodes(monkeypatch):
    class _FakeSnode:
        def __init__(self, name: str, kind: str, reads: tuple[str, ...] = (), multi_output: bool = False):
            self.name = name
            self.kind = kind
            self.node = object.__new__(ir.MultiOutput) if multi_output else None
            self.read_writes = SimpleNamespace(reads=[SimpleNamespace(name=r) for r in reads])

        def get_buffer_names(self) -> set[str]:
            return {self.name}

    monkeypatch.setattr(snode_utils, "contains_collective", lambda s: s.kind == "comm")
    monkeypatch.setattr(snode_utils, "contains_wait", lambda s: s.kind == "wait")

    ag_coal = _FakeSnode("ag_coal", "comm")
    unpack0 = _FakeSnode("ag_u0", "unpack", reads=("ag_coal",), multi_output=True)
    unpack1 = _FakeSnode("ag_u1", "unpack", reads=("ag_coal",), multi_output=True)
    a2a = _FakeSnode("a2a", "comm")
    mm = _FakeSnode("mm", "compute")
    upstream_wait = _FakeSnode("upstream_wait", "wait", reads=("external_input",))
    wait_u0 = _FakeSnode("wait_u0", "wait", reads=("ag_u0",))
    wait_u1 = _FakeSnode("wait_u1", "wait", reads=("ag_u1",))
    wait_a2a = _FakeSnode("wait_a2a", "wait", reads=("a2a",))

    snodes = [ag_coal, a2a, unpack0, unpack1, mm, upstream_wait, wait_a2a, wait_u0, wait_u1]
    reordered = schedule_waits_after_collectives(snodes)
    assert [s.name for s in reordered] == [
        "ag_coal",
        "ag_u0",
        "ag_u1",
        "wait_u0",
        "wait_u1",
        "a2a",
        "wait_a2a",
        "mm",
        "upstream_wait",
    ]


def test_concurrent_collectives_gate_on_inductor_fx_graph(monkeypatch, stub_torch_musa):
    from torch.testing._internal.distributed.fake_pg import FakeStore

    assert not dist.is_initialized(), "expected standalone process without active default process group"
    store = FakeStore()
    dist.init_process_group(backend="fake", rank=0, world_size=2, store=store)
    try:
        pg_fsdp = dist.new_group([0, 1], backend="fake")
        pg_cp = dist.new_group([0, 1], backend="fake")

        def multi_comm_fn(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            ag = torch.ops._c10d_functional.all_gather_into_tensor(w, 2, pg_fsdp.group_name)
            a2a = torch.ops._c10d_functional.all_to_all_single(x, [2, 2], [2, 2], pg_cp.group_name)
            scaled = x * 2.0
            w_full = torch.ops._c10d_functional.wait_tensor(ag)
            x_a2a = torch.ops._c10d_functional.wait_tensor(a2a)
            return scaled + x_a2a @ w_full[:4]

        def _compile_and_record_ops(platform_obj: Platform) -> tuple[list | None, list[str]]:
            reset_current_platform(platform_obj)
            torch._dynamo.reset()
            dummy_gm = fx.GraphModule(nn.Module(), fx.Graph())
            pipeline = WeightTransferPipeline(
                fsdp_config=FSDPConfig(enable_fsdp=False),
                offload_config=OffloadConfig(graph_weight_offload=False),
                transfer_link_sharing="off",
                cudagraph_mode=CudaGraphMode.NONE,
                disable_graph_split=True,
            )
            passes = pipeline.rewrite_graph_and_build_scheduler_passes(dummy_gm, (), default_passes=None)
            recorded_ops: list[str] = []

            def _spy_pass(snodes):
                if passes is not None:
                    for p in passes:
                        snodes = p(snodes)
                for s in snodes:
                    if contains_collective(s) or contains_wait(s):
                        recorded_ops.append(str(getattr(s.node, "op_overload", type(s.node).__name__)))
                return snodes

            with inductor_config.patch(
                {
                    "reorder_for_compute_comm_overlap": True,
                    "reorder_for_compute_comm_overlap_passes": [_spy_pass],
                }
            ):
                compiled = torch.compile(multi_comm_fn, fullgraph=True)
                out = compiled(torch.ones(4, 4), torch.ones(2, 4))
                assert out.shape == (4, 4)
            return passes, recorded_ops

        monkeypatch.delenv("MAGI_MUSA_CONCURRENT_COLLECTIVES", raising=False)
        musa_passes, musa_ops = _compile_and_record_ops(MusaPlatform())
        assert musa_passes == [schedule_waits_after_collectives]
        assert musa_ops == [
            "_c10d_functional.all_gather_into_tensor.default",
            "_c10d_functional.wait_tensor.default",
            "_c10d_functional.all_to_all_single.default",
            "_c10d_functional.wait_tensor.default",
        ]

        cuda_passes, cuda_ops = _compile_and_record_ops(CudaPlatform())
        assert cuda_passes is None
        assert cuda_ops[:2] == [
            "_c10d_functional.all_gather_into_tensor.default",
            "_c10d_functional.all_to_all_single.default",
        ]

        # Explicit FSDP transfer pipeline keeps its own overlap passes intact on MUSA.
        reset_current_platform(MusaPlatform())
        fsdp_pipeline = WeightTransferPipeline(
            fsdp_config=FSDPConfig(enable_fsdp=True, bucket_mode="none", cost_mode="analytical"),
            offload_config=OffloadConfig(graph_weight_offload=False),
            transfer_link_sharing="off",
            cudagraph_mode=CudaGraphMode.NONE,
            disable_graph_split=True,
        )
        explicit_passes = fsdp_pipeline.rewrite_graph_and_build_scheduler_passes(
            fx.GraphModule(nn.Module(), fx.Graph()), (), default_passes=None
        )
        assert [type(p) for p in explicit_passes] == [SnodeCostProfile, FsdpOverlapReorder]
    finally:
        dist.destroy_process_group()


def test_offload_keep_on_device_mib_prefix_budget():
    cfg = OffloadConfig(offload_keep_on_device_mib=128)
    assert cfg.offload_keep_on_device_mib == 128

    class _ThreeLinearModule(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.l1 = nn.Linear(16, 16, bias=False)  # 1024 bytes (fp32)
            self.l2 = nn.Linear(16, 32, bias=False)  # 2048 bytes (fp32)
            self.l3 = nn.Linear(16, 8, bias=False)  # 512 bytes (fp32)

    cpu_mod = _ThreeLinearModule()
    # Budget = 1500 bytes: l1 (1024 B) fits and stays on device; l2 (2048 B) exceeds remaining 476 B,
    # stopping the prefix so both l2 and l3 are parked even though l3 is only 512 B.
    parked = _collect_cpu_parameters_to_park(cpu_mod, min_weight_bytes=0, keep_on_device_bytes=1500)
    assert [names for names, _ in parked] == [["l2.weight"], ["l3.weight"]]

    with torch.device("meta"):
        meta_mod = _ThreeLinearModule()
    selected = _select_meta_weight_names(meta_mod, recurse=True, min_weight_bytes=0, keep_on_device_bytes=1500)
    assert list(selected.values()) == ["l2.weight", "l3.weight"]


def test_cudagraph_distributed_rank_sync_and_static_buffer_isolation(monkeypatch):
    from magi_compiler.magi_backend import cuda_graph_mgr as cgm

    assert callable(getattr(Platform, "synchronize", None))
    assert callable(getattr(CudaPlatform, "synchronize", None))
    assert callable(getattr(MusaPlatform, "synchronize", None))

    events: list[str] = []

    class _SyncPlatform(Platform):
        _enum = PlatformEnum.MUSA
        device_type = "musa"

        def is_available(self) -> bool:
            return True

        def synchronize(self) -> None:
            events.append("sync")

    reset_current_platform(_SyncPlatform())
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 8)
    monkeypatch.setattr(dist, "barrier", lambda: events.append("barrier"))

    monkeypatch.delenv("MAGI_CUDAGRAPH_SYNC_RANKS", raising=False)
    cgm._sync_distributed_cudagraph_ranks(sync_ranks=True)
    assert events == ["sync", "barrier"]

    events.clear()
    cgm._sync_distributed_cudagraph_ranks(sync_ranks=False)
    assert events == []

    monkeypatch.setenv("MAGI_CUDAGRAPH_SYNC_RANKS", "0")
    cgm._sync_distributed_cudagraph_ranks(sync_ranks=True)
    assert events == []

    # Verify FULL mode enables rank sync on cold capture while PIECEWISE leaves it off by default,
    # and dedicated static buffers do not alias caller inputs/outputs.
    monkeypatch.delenv("MAGI_CUDAGRAPH_SYNC_RANKS", raising=False)
    mgr = cgm.CudaGraphMgr()

    class _DummyGraph:
        def __init__(self) -> None:
            self.replays = 0

        def replay(self) -> None:
            self.replays += 1
            events.append("replay")

    dummy_graph = _DummyGraph()
    monkeypatch.setattr(mgr, "warmup_run", lambda fn, *a, **kw: (events.append("warmup") or fn(*a, **kw)))

    def _fake_capture(func, input_obj, static_input_tensors, static_output_tensors, *, sync_ranks=False):
        cgm._sync_distributed_cudagraph_ranks(sync_ranks)
        events.append("capture")
        out = func(*input_obj["args"], **input_obj["kwargs"])
        cgm.ArgsUtils.replace_sliced_with_static(out, static_output_tensors)
        cgm._sync_distributed_cudagraph_ranks(sync_ranks)
        return dummy_graph

    monkeypatch.setattr(mgr, "wrapped_graph_capture", _fake_capture)
    monkeypatch.setattr(cgm, "cuda_graph_mgr", lambda: mgr)

    def _step(x: torch.Tensor) -> torch.Tensor:
        return x * 2.0

    wrapped_full = cgm.gen_wrap_func_for_cudagraph(_step, mode_prefix="full")
    x0 = torch.tensor([[1.0, 2.0]])
    y0 = wrapped_full(x0)
    assert torch.equal(y0, torch.tensor([[2.0, 4.0]]))
    assert events == ["sync", "barrier", "warmup", "sync", "barrier", "capture", "sync", "barrier"]

    # Replay path must not invoke barriers and must not overwrite x0 or y0 in place.
    events.clear()
    x1 = torch.tensor([[10.0, 20.0]])
    y1 = wrapped_full(x1)
    assert events == ["replay"]
    assert torch.equal(x0, torch.tensor([[1.0, 2.0]]))
    assert torch.equal(y0, torch.tensor([[2.0, 4.0]]))
    assert y1.data_ptr() != y0.data_ptr()


def test_mark_static_shapes_snapshots_dicts_and_skips_callables(monkeypatch):
    import inspect
    import weakref
    from magi_compiler._api import _mark_static_shapes

    marked: list[tuple[int, int]] = []

    class _MutatingCarrier:
        def __init__(self, tensor: torch.Tensor) -> None:
            self.tensor = tensor

    param = torch.randn(4, 8)
    unreached_global = torch.randn(2, 2)
    carrier = _MutatingCarrier(param)

    def _fake_mark_static(t: torch.Tensor, dim_idx: int) -> None:
        # Simulate concurrent/side-effect dict mutation during traversal.
        carrier.__dict__[f"extra_{dim_idx}"] = dim_idx
        marked.append((id(t), dim_idx))

    monkeypatch.setattr(torch._dynamo, "mark_static", _fake_mark_static)

    class _Owner(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.carrier = carrier
            self.callback = lambda: unreached_global
            self.mod_ref = types
            self.weak = weakref.ref(unreached_global)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    owner = _Owner()
    x = torch.randn(3, 5)
    bound = inspect.signature(owner.forward).bind(x)
    _mark_static_shapes(bound, {id(x): {0}}, owner=owner)

    assert (id(x), 1) in marked
    assert (id(x), 0) not in marked
    assert (id(param), 0) in marked and (id(param), 1) in marked
    assert all(tid != id(unreached_global) for tid, _ in marked)


