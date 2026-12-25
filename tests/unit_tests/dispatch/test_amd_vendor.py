# Copyright 2026 FlagOS Contributors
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

# Tests for the AMD ROCm vendor backend and its fused-MoE and PP receive patches.
# Only the hardware layer (torch.version.hip, torch.cuda, current_platform) and
# sglang / FlagGems / FlagCX modules are mocked; the PP receive tests use sglang's
# real hook_registry and parallel_state modules.

import logging
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

AMD_OPS = {
    "fused_moe",
    "chunk_gated_delta_rule",
    "fused_recurrent_gated_delta_rule",
    "fused_recurrent_gated_delta_rule_packed_decode",
}


def _platform_modules(vendor_name):
    return {
        "sglang.srt.platforms": MagicMock(
            current_platform=SimpleNamespace(_vendor_name=vendor_name)
        )
    }


@pytest.fixture
def amd_backend_cls():
    from sglang_fl.dispatch.backends.vendor.amd.amd import AmdBackend

    AmdBackend._available = None
    yield AmdBackend
    AmdBackend._available = None


@pytest.mark.parametrize(
    "hip, vendor, expected",
    [("7.2", "amd", True), ("7.2", "hygon", False), (None, "amd", False)],
)
def test_amd_backend_availability(amd_backend_cls, hip, vendor, expected):
    with patch.object(torch.version, "hip", hip), patch(
        "torch.cuda.is_available", return_value=True
    ), patch.dict("sys.modules", _platform_modules(vendor)):
        assert amd_backend_cls().is_available() is expected


def test_register_builtins_wires_availability(amd_backend_cls):
    from sglang_fl.dispatch.backends.vendor.amd.register_ops import register_builtins

    registry = MagicMock()
    register_builtins(registry)
    impls = registry.register_many.call_args.args[0]

    assert {impl.op_name for impl in impls} == AMD_OPS
    assert all(impl.impl_id == "vendor.amd" and impl.vendor == "amd" for impl in impls)
    for available in (True, False):
        amd_backend_cls._available = available
        assert all(impl.is_available() is available for impl in impls)


# ---------------------------------------------------------------- patch.py


class _StubLike:
    """Mimics an import-only stub: every attribute lookup returns a truthy object."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _StubLike()

    def __call__(self, *args, **kwargs):
        raise RuntimeError("stub called")


def _import_amd_patch():
    # Import with HIP hidden: on a ROCm host the module-level patch() would
    # otherwise import and patch the real sglang (which needs a GPU), wrap
    # CommunicatorFL.recv_tensor_dict and register a hook for the whole session.
    with patch.object(torch.version, "hip", None):
        from sglang_fl.dispatch.backends.vendor.amd import patch as amd_patch
    return amd_patch


@pytest.fixture
def amd_patch(monkeypatch):
    amd_patch = _import_amd_patch()
    monkeypatch.setattr(amd_patch, "_use_flaggems_cache", {})
    # The PP receive patch needs sglang; amd_pp_patch covers it.
    monkeypatch.setattr(amd_patch, "_patch_pp_recv_all_gather", lambda: None)
    return amd_patch


@pytest.fixture
def amd_pp_patch(monkeypatch):
    hook_registry = pytest.importorskip("sglang.srt.plugins.hook_registry")
    from sglang_fl.distributed.communicator import CommunicatorFL

    amd_patch = _import_amd_patch()
    # patch() wraps CommunicatorFL.recv_tensor_dict and registers a hook; keep
    # both inside the test.
    monkeypatch.setattr(amd_patch, "_pp_recv_patched", False)
    monkeypatch.setattr(
        CommunicatorFL, "recv_tensor_dict", CommunicatorFL.recv_tensor_dict
    )
    monkeypatch.setattr(hook_registry.HookRegistry, "register", MagicMock())
    return amd_patch


@pytest.fixture
def fake_triton_utils(monkeypatch):
    pkg = "sglang.srt.layers.moe.moe_runner.triton_utils"
    align = types.ModuleType(f"{pkg}.moe_align_block_size")
    align.sgl_moe_align_block_size = _StubLike()
    fused = types.ModuleType(f"{pkg}.fused_moe")
    fused.silu_and_mul = MagicMock(name="sgl_silu_and_mul")
    fused.gelu_and_mul = MagicMock(name="sgl_gelu_and_mul")
    monkeypatch.setitem(sys.modules, align.__name__, align)
    monkeypatch.setitem(sys.modules, fused.__name__, fused)
    monkeypatch.setattr(torch.version, "hip", "7.2")
    return align, fused


def test_patch_wraps_stub_like_originals_once(amd_patch, fake_triton_utils):
    align, fused = fake_triton_utils
    originals = (align.sgl_moe_align_block_size, fused.silu_and_mul, fused.gelu_and_mul)

    amd_patch.patch()
    wrapped = (align.sgl_moe_align_block_size, fused.silu_and_mul, fused.gelu_and_mul)
    amd_patch.patch()

    assert all(w is not o for w, o in zip(wrapped, originals))
    assert all(getattr(w, "_flagos_amd_patched", False) is True for w in wrapped)
    assert (
        align.sgl_moe_align_block_size,
        fused.silu_and_mul,
        fused.gelu_and_mul,
    ) == wrapped


def test_patch_is_noop_without_hip(amd_patch, fake_triton_utils):
    _align, fused = fake_triton_utils
    original = fused.silu_and_mul
    with patch.object(torch.version, "hip", None):
        amd_patch.patch()
    assert fused.silu_and_mul is original


@pytest.mark.parametrize(
    "arch, expected",
    [("gfx1201", True), ("gfx942:sramecc+:xnack-", False), ("gfx950", False)],
)
def test_use_flaggems_by_arch(amd_patch, arch, expected):
    props = SimpleNamespace(gcnArchName=arch)
    with patch("torch.cuda.get_device_properties", return_value=props):
        assert amd_patch._use_flaggems(torch.device("cuda", 0)) is expected


def test_moe_align_routes_by_arch(amd_patch, monkeypatch):
    gems = MagicMock()
    monkeypatch.setitem(
        sys.modules,
        "flag_gems.fused.moe_align_block_size",
        SimpleNamespace(moe_align_block_size_triton=gems),
    )
    original = MagicMock()
    wrapped = amd_patch._wrap_moe_align_block_size(original)
    topk_ids = SimpleNamespace(device=torch.device("cuda", 0))
    args = (topk_ids, 257, 16, "sorted", "experts", "ntp")

    monkeypatch.setattr(amd_patch, "_use_flaggems", lambda device: True)
    wrapped(*args, "cumsum", True)
    gems.assert_called_once_with(*args)
    original.assert_not_called()

    monkeypatch.setattr(amd_patch, "_use_flaggems", lambda device: False)
    wrapped(*args, "cumsum", True)
    original.assert_called_once_with(*args, "cumsum", True)


def test_silu_and_mul_splits_gate_and_up(amd_patch, monkeypatch):
    gems_out = MagicMock(side_effect=lambda a, b, out: out.copy_(a * b))
    monkeypatch.setitem(
        sys.modules,
        "flag_gems.fused.silu_and_mul",
        SimpleNamespace(silu_and_mul_out=gems_out),
    )
    monkeypatch.setattr(amd_patch, "_use_flaggems", lambda device: True)
    original = MagicMock()
    wrapped = amd_patch._wrap_silu_and_mul(original)

    x = torch.arange(8.0).view(2, 4)
    out = torch.empty(2, 2)
    wrapped(x, out)
    assert torch.equal(out, x[:, :2] * x[:, 2:])

    wrapped(x, out, expert_ids=None)
    original.assert_called_once()


# ------------------------------------------------ patch.py: PP receive all_gather


class _FakeFlagCX:
    disabled = False


def _pp_group(unique_name="pp:0", world_size=2):
    return SimpleNamespace(unique_name=unique_name, world_size=world_size)


def _attn_tp_group(flagcx):
    return SimpleNamespace(
        world_size=2,
        rank_in_group=0,
        cpu_group="attn-tp-cpu-group",
        device=torch.device("cpu"),
        fl_communicator=SimpleNamespace(_flagcx_comm=flagcx),
    )


def _all_gather_group():
    return SimpleNamespace(
        world_size=2, rank_in_group=0, _all_gather_into_tensor=MagicMock()
    )


def _pp_comm():
    from sglang_fl.distributed.communicator import CommunicatorFL

    comm = CommunicatorFL.__new__(CommunicatorFL)
    comm.cpu_group = "cpu-group"
    comm.device_group = "device-group"
    comm.ranks = [10, 11]
    comm._flagcx_comm = None
    return comm


def _pp_recv_metadata(src):
    from sglang_fl.distributed.communicator import TensorMetadata

    return [
        ("hidden_states", TensorMetadata("cpu", torch.float32, torch.Size([4]))),
        ("__msg_type__", "proxy"),
    ]


@pytest.fixture
def flagcx_ctor(monkeypatch):
    import sglang_fl.distributed.device_communicators.flagcx as flagcx_mod

    ctor = MagicMock(return_value=SimpleNamespace(available=True))
    monkeypatch.setattr(flagcx_mod, "FlagCXCommunicator", ctor)
    return ctor


@pytest.fixture
def recv_tensor_dict(amd_patch, monkeypatch):
    from sglang_fl.distributed import communicator as comm_mod

    monkeypatch.setattr(comm_mod.dist, "irecv", MagicMock())
    return amd_patch._wrap_recv_tensor_dict(comm_mod.CommunicatorFL.recv_tensor_dict)


def test_recv_all_gather_uses_pp_recv_comm(amd_patch, recv_tensor_dict):
    group = _all_gather_group()
    recv_comm = MagicMock()
    setattr(group, amd_patch._PP_RECV_COMM, recv_comm)

    out = recv_tensor_dict(
        _pp_comm(), src=0, recv_object_fn=_pp_recv_metadata, all_gather_group=group
    )

    full, part = recv_comm.all_gather.call_args.args
    assert (full.shape, part.shape) == (torch.Size([4]), torch.Size([2]))
    group._all_gather_into_tensor.assert_not_called()
    assert out["hidden_states"] is full
    assert out["__msg_type__"] == "proxy"


def test_recv_all_gather_without_pp_recv_comm_uses_group(recv_tensor_dict):
    group = _all_gather_group()

    recv_tensor_dict(
        _pp_comm(), src=0, recv_object_fn=_pp_recv_metadata, all_gather_group=group
    )

    group._all_gather_into_tensor.assert_called_once()


def test_pp_group_init_creates_recv_comm_once(amd_pp_patch, monkeypatch, flagcx_ctor):
    from sglang.srt.distributed import parallel_state

    attn_tp = _attn_tp_group(_FakeFlagCX())
    monkeypatch.setattr(parallel_state, "get_attn_tp_group", lambda: attn_tp)

    amd_pp_patch._create_pp_recv_comm(None, _pp_group())
    amd_pp_patch._create_pp_recv_comm(None, _pp_group())

    flagcx_ctor.assert_called_once_with(
        group="attn-tp-cpu-group", device=torch.device("cpu")
    )
    assert getattr(attn_tp, amd_pp_patch._PP_RECV_COMM) is flagcx_ctor.return_value


@pytest.mark.parametrize(
    "pp_group, attn_tp",
    [
        (_pp_group(unique_name="tp:0"), _attn_tp_group(_FakeFlagCX())),
        (_pp_group(world_size=1), _attn_tp_group(_FakeFlagCX())),
        (_pp_group(), _attn_tp_group(None)),
        (_pp_group(), _attn_tp_group(SimpleNamespace(disabled=True))),
        (_pp_group(), SimpleNamespace(fl_communicator=None)),
    ],
    ids=[
        "not-pp-group",
        "pp-size-1",
        "tp-without-flagcx",
        "tp-flagcx-disabled",
        "tp-size-1",
    ],
)
def test_pp_recv_comm_skipped(amd_pp_patch, monkeypatch, flagcx_ctor, pp_group, attn_tp):
    from sglang.srt.distributed import parallel_state

    monkeypatch.setattr(parallel_state, "get_attn_tp_group", lambda: attn_tp)

    amd_pp_patch._create_pp_recv_comm(None, pp_group)

    flagcx_ctor.assert_not_called()
    assert getattr(attn_tp, amd_pp_patch._PP_RECV_COMM, None) is None


def test_pp_recv_comm_init_failure_raises(amd_pp_patch, monkeypatch, flagcx_ctor):
    from sglang.srt.distributed import parallel_state

    flagcx_ctor.return_value = SimpleNamespace(available=False)
    monkeypatch.setattr(
        parallel_state, "get_attn_tp_group", lambda: _attn_tp_group(_FakeFlagCX())
    )

    with pytest.raises(RuntimeError):
        amd_pp_patch._create_pp_recv_comm(None, _pp_group())


def test_pp_recv_comm_without_attention_tp_group_warns(
    amd_pp_patch, monkeypatch, flagcx_ctor, caplog
):
    from sglang.srt.distributed import parallel_state

    def _missing():
        raise AssertionError("attention tensor model parallel group is not initialized")

    monkeypatch.setattr(parallel_state, "get_attn_tp_group", _missing)
    with caplog.at_level(logging.WARNING, logger=amd_pp_patch.__name__):
        amd_pp_patch._create_pp_recv_comm(None, _pp_group())

    flagcx_ctor.assert_not_called()
    assert "attention-TP group not initialized" in caplog.text


def test_patch_registers_pp_recv_hook_once(amd_pp_patch, fake_triton_utils):
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    from sglang_fl.distributed.communicator import CommunicatorFL

    original = CommunicatorFL.recv_tensor_dict
    amd_pp_patch.patch()
    amd_pp_patch.patch()

    HookRegistry.register.assert_called_once_with(
        f"{amd_pp_patch._GC_TARGET}.__init__",
        amd_pp_patch._create_pp_recv_comm,
        HookType.AFTER,
    )
    assert CommunicatorFL.recv_tensor_dict.__wrapped__ is original


def test_patch_without_hip_leaves_pp_recv_alone(amd_pp_patch, fake_triton_utils):
    from sglang.srt.plugins.hook_registry import HookRegistry

    from sglang_fl.distributed.communicator import CommunicatorFL

    original = CommunicatorFL.recv_tensor_dict
    with patch.object(torch.version, "hip", None):
        amd_pp_patch.patch()

    HookRegistry.register.assert_not_called()
    assert CommunicatorFL.recv_tensor_dict is original


def test_pp_recv_hook_in_group_coordinator_init_chain(
    amd_pp_patch, monkeypatch, flagcx_ctor
):
    # The chain HookRegistry builds for GroupCoordinator.__init__: sglang_fl's
    # AROUND hook (registered first), then this AFTER hook.
    from sglang.srt.distributed import parallel_state
    from sglang.srt.plugins.hook_registry import HookType, _wrap_fn

    attn_tp = _attn_tp_group(_FakeFlagCX())
    monkeypatch.setattr(parallel_state, "get_attn_tp_group", lambda: attn_tp)

    class Group:
        def __init__(self, group_name, world_size):
            self.unique_name = f"{group_name}:0"
            self.world_size = world_size

    def attach_fl_communicator(original_fn, self, *args, **kwargs):
        original_fn(self, *args, **kwargs)
        self.fl_communicator = SimpleNamespace(_flagcx_comm=_FakeFlagCX())

    init = _wrap_fn(Group.__init__, attach_fl_communicator, HookType.AROUND)
    monkeypatch.setattr(
        Group,
        "__init__",
        _wrap_fn(init, amd_pp_patch._create_pp_recv_comm, HookType.AFTER),
    )

    Group(group_name="tp", world_size=2)
    flagcx_ctor.assert_not_called()
    Group(group_name="pp", world_size=2)

    assert getattr(attn_tp, amd_pp_patch._PP_RECV_COMM) is flagcx_ctor.return_value
