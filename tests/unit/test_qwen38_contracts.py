# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""CPU regressions for S5000 policies, without a running cluster."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import sglang_fl
import sglang_fl.utils
from sglang_fl.dispatch.backends.vendor.mthreads import qwen38 as vendor
from sglang_fl.distributed.communicator import CommunicatorFL
from sglang_fl.models import qwen4_prefill as coalesce


@pytest.mark.parametrize(
    "allow,deny", [("sign", ""), ("", "abs"), ("", ""), ("index_fill_", "")]
)
def test_aten_precedence(monkeypatch, allow, deny):
    api = Mock()
    monkeypatch.setitem(sys.modules, "flag_gems", api)
    monkeypatch.setattr(
        sglang_fl.utils,
        "get_device_info",
        lambda: SimpleNamespace(vendor_name="mthreads"),
    )
    monkeypatch.setenv("USE_FLAGGEMS", "1")
    monkeypatch.setenv("SGLANG_FL_FLAGOS_WHITELIST", allow)
    monkeypatch.setenv("SGLANG_FL_FLAGOS_BLACKLIST", deny)
    config = {"flagos_blacklist": ["neg"]}
    sglang_fl._setup_flaggems(config)
    assert config["flagos_blacklist"] == ["neg"]
    if allow:
        api.enable.assert_not_called()
        if allow == "sign":
            assert api.only_enable.call_args.kwargs["include"] == ["sign"]
        else:
            api.only_enable.assert_not_called()
    else:
        api.only_enable.assert_not_called()
        blocked = api.enable.call_args.kwargs["unused"]
        assert {"index_fill_", "clamp_max", deny or "neg"} <= set(blocked)
        if deny:
            assert "neg" not in blocked


def test_conflicting_aten_config(monkeypatch):
    monkeypatch.setitem(sys.modules, "flag_gems", Mock())
    monkeypatch.setenv("USE_FLAGGEMS", "1")
    for kind in ("WHITE", "BLACK"):
        monkeypatch.setenv(f"SGLANG_FL_FLAGOS_{kind}LIST", "sign")
    with pytest.raises(ValueError):
        sglang_fl._setup_flaggems({})


def test_burst_timeout_mixed_and_repeat(monkeypatch):
    monkeypatch.setenv("SGLANG_DP_IDLE_PREFILL_WAIT_S", "0.50")
    clock = Mock(return_value=0.0)
    monkeypatch.setattr(coalesce, "time", SimpleNamespace(monotonic=clock))
    siblings = [(False, False, False)] * 3
    monkeypatch.setattr(coalesce, "_exchange", lambda row: [row, *siblings])
    waiting = [SimpleNamespace(origin_input_ids=range(4096))]
    scheduler = SimpleNamespace(
        last_batch=None, require_mlp_sync=True, waiting_queue=waiting
    )
    running = SimpleNamespace(is_empty=lambda: True)

    def check():
        return coalesce.defer_long_prefill(scheduler, running)

    assert check()
    clock.return_value = 0.499
    assert check()
    clock.return_value = 0.5
    assert not check()
    assert check()
    siblings[:] = [(False, True, False)] * 3
    assert not check()
    siblings[0] = (False, False, False)
    assert check()
    waiting.append(SimpleNamespace(origin_input_ids=range(4095)))
    assert not check()
    waiting.pop()
    running.is_empty = lambda: False
    assert not check()
    running.is_empty = lambda: True
    siblings[1] = (False, True, True)
    assert not check()
    siblings[1] = (True, False, False)
    assert not check()
    scheduler.prefill_delayer = object()
    with pytest.raises(ValueError):
        check()
    monkeypatch.delenv("SGLANG_DP_IDLE_PREFILL_WAIT_S")
    assert not check()


def test_wave_prefill_coalescing_lockstep(monkeypatch):
    monkeypatch.delenv("SGLANG_DP_WAVE_COALESCE_STEPS", raising=False)
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.runtime_context",
        SimpleNamespace(get_parallel=lambda: SimpleNamespace(attn_dp_rank=0)),
    )
    peers = [
        (1, 16, 0, 0, 0, 1, 0),
        (2, 16, 0, 0, 0, 1, 0),
        (3, 16, 0, 0, 0, 1, 0),
    ]
    monkeypatch.setattr(coalesce, "_exchange", lambda row: [row, *peers])
    waiting = [
        SimpleNamespace(origin_input_ids=range(4096)),
        SimpleNamespace(origin_input_ids=range(4096)),
    ]
    scheduler = SimpleNamespace(
        chunked_req=None,
        waiting_queue=waiting,
        max_running_requests=16,
        prefill_decode_interval_min_bs=6,
        _prefill_decode_interval_remaining=2,
        _fl_wave_defer_steps=0,
    )
    running = SimpleNamespace(is_empty=lambda: False, batch_size=lambda: 15)

    # Default (SGLANG_DP_WAVE_COALESCE_STEPS=0) enforces synchronized interval
    # countdown and then immediately admits waiting requests without starving slots.
    peers[:] = [(d, 16, 0, 0, 0, 0, 0) for d in (1, 2, 3)]
    assert coalesce.should_defer_wave_prefill(scheduler, running)
    assert scheduler._prefill_decode_interval_remaining == 1
    assert coalesce.should_defer_wave_prefill(scheduler, running)
    assert scheduler._prefill_decode_interval_remaining == 0
    peers[:] = [(d, 16, 0, 0, 0, 1, 0) for d in (1, 2, 3)]
    assert not coalesce.should_defer_wave_prefill(scheduler, running)

    # Optional explicit SGLANG_DP_WAVE_COALESCE_STEPS coalesces across DP groups.
    monkeypatch.setenv("SGLANG_DP_WAVE_COALESCE_STEPS", "32")
    assert coalesce.should_defer_wave_prefill(scheduler, running)
    assert scheduler._fl_wave_defer_steps == 1

    # Once all 4 DP groups free 4 slots each (16 x 4096 == 65536 admissible tokens),
    # all ranks release immediately in lockstep.
    running.batch_size = lambda: 12
    waiting.extend(SimpleNamespace(origin_input_ids=range(4096)) for _ in range(2))
    peers[:] = [(d, 12, 0, 4, 16384, 1, 0) for d in (1, 2, 3)]
    assert not coalesce.should_defer_wave_prefill(scheduler, running)
    assert scheduler._fl_wave_defer_steps == 0
    del waiting[2:]

    # Bounded step cap releases a single trailing request without deadlock.
    monkeypatch.setenv("SGLANG_DP_WAVE_COALESCE_STEPS", "2")
    running.batch_size = lambda: 15
    peers[:] = [(d, 16, 0, 0, 0, 1, 0) for d in (1, 2, 3)]
    assert coalesce.should_defer_wave_prefill(scheduler, running)
    assert coalesce.should_defer_wave_prefill(scheduler, running)
    assert not coalesce.should_defer_wave_prefill(scheduler, running)
    assert scheduler._fl_wave_defer_steps == 0


def test_burst_full_chunk_readiness(monkeypatch):
    monkeypatch.setenv("SGLANG_DP_IDLE_PREFILL_WAIT_S", "0.50")
    clock = Mock(return_value=0.0)
    monkeypatch.setattr(coalesce, "time", SimpleNamespace(monotonic=clock))
    siblings = [(False, 1, False)] * 3
    monkeypatch.setattr(coalesce, "_exchange", lambda row: [row, *siblings])
    waiting = [SimpleNamespace(origin_input_ids=range(16384))]
    scheduler = SimpleNamespace(
        last_batch=None,
        require_mlp_sync=True,
        waiting_queue=waiting,
        chunked_prefill_size=32768,
    )
    running = SimpleNamespace(is_empty=lambda: True)
    # 1 x 16K per DP rank (ready_level=1) arms deadline instead of firing a half-chunk.
    assert coalesce.defer_long_prefill(scheduler, running)
    # Once all DP ranks accumulate >= 64K queued tokens (ready_level=2), release early.
    waiting.extend(SimpleNamespace(origin_input_ids=range(16384)) for _ in range(3))
    siblings[:] = [(False, 2, False)] * 3
    assert not coalesce.defer_long_prefill(scheduler, running)


@pytest.mark.parametrize("size", [32767, 32768, 32769, 65537, 131073])
@pytest.mark.parametrize("inplace", [False, True])
def test_chunking(monkeypatch, size, inplace):
    data = torch.arange(size).view(-1, 1)
    calls = []

    class Input:
        device = SimpleNamespace(type="musa")
        dtype = torch.bfloat16
        shape = data.shape

        def __getitem__(self, index):
            return data[index]

    x = Input()

    def original(
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        b1=None,
        b2=None,
        inplace=False,
        no_combine=False,
        defer_sum=False,
        a1_q=None,
    ):
        if defer_sum or no_combine or a1_q is not None:
            assert hidden_states is x
            return "original"
        y = data if hidden_states is x else hidden_states
        calls.append(y.shape[0])
        if inplace:
            y.add_(2)
            return hidden_states
        return y + 2

    monkeypatch.setattr(
        torch, "empty_like", lambda x: torch.empty(data.shape, dtype=data.dtype)
    )
    monkeypatch.setattr(vendor, "_active", SimpleNamespace(get=lambda: True))
    params = (original, x, None, None, data, data)
    fn = vendor._fused_experts_impl_chunked_musa
    assert fn(*params, None, None, False, True) == "original"
    assert fn(*params, defer_sum=True) == "original"
    assert fn(*params, a1_q=data) == "original"
    expected = data + 2
    result = fn(*params, None, None, inplace)
    assert (result is x) == inplace
    torch.testing.assert_close(data if inplace else result, expected)
    expected_calls = []
    for offset in range(0, size, 32768):
        expected_calls.append(min(32768, size - offset))
    assert calls == (expected_calls if size > 32768 else [size])


def test_scope_and_failing_dispatch(monkeypatch):
    op = Mock(side_effect=RuntimeError("launch"))
    monkeypatch.setattr(
        vendor, "resolve_op", lambda name: op if name == "moe_sum_reduce" else None
    )
    x = SimpleNamespace(
        device=SimpleNamespace(type="musa"),
        ndim=3,
        shape=(1024, 8, 1),
        stride=lambda _: 1,
    )
    fallback = Mock()

    def invoke(model):
        vendor._moe_sum_reduce_musa(fallback, x, x, 0.5)

    with pytest.raises(RuntimeError, match="launch"):
        vendor._forward(invoke, SimpleNamespace(_fl_qwen38=True))
    fallback.assert_not_called()
    invoke(None)
    fallback.assert_called_once()
    op.assert_called_once()


def test_gatherv_preflight_and_cleanup():
    comm = CommunicatorFL.__new__(CommunicatorFL)
    comm.world_size, comm.rank_in_group = 2, 0
    cx = comm._flagcx_comm = Mock(disabled=False)
    x = torch.ones(2, 3)
    dest = torch.empty(5, 3)
    for inputs, sizes, out in [
        ([x], [2, 3], dest),
        (x, [2, 3], x),
        (x, [1, 4], dest),
        ([x, x[:1]], [2, 3], None),
    ]:
        with pytest.raises(ValueError):
            comm.all_gatherv(inputs, sizes, out)
    cx.group_start.assert_not_called()
    assert comm.all_gatherv(x, [2, 3], dest)[0] is dest
    cx.all_gatherv.assert_called_once()
    assert len(comm.all_gatherv([x, x], [2, 2])) == 2
    cx.all_gather.side_effect = RuntimeError("collective")
    with pytest.raises(RuntimeError, match="collective"):
        comm.all_gatherv(x)
    assert cx.group_end.call_count == 2
    comm._flagcx_comm = None
    with pytest.raises(NotImplementedError):
        comm.all_gatherv(x, [2, 3])


def test_draft_parameter_guard(monkeypatch):
    from sglang_fl.models import qwen4_metadata as metadata

    spec = SimpleNamespace(speculative_num_draft_tokens=4)
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.runtime_context",
        SimpleNamespace(get_spec=lambda: spec),
    )
    original = Mock()
    for steps, topk, count in ((2, 1, 4), (3, 2, 4), (3, 1, 5)):
        spec.speculative_num_draft_tokens = count
        with pytest.raises(NotImplementedError):
            metadata._init_multistep(original, None, None, topk, steps)
    original.assert_not_called()
    spec.speculative_num_draft_tokens = 4
    metadata._init_multistep(original, None, None, 1, 3)
    original.assert_called_once()


def test_draft_rebuild_on_new_pool(monkeypatch):
    from sglang_fl.models import qwen4_metadata as metadata

    launch = Mock()
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.layers.attention.qsa.graph_metadata",
        SimpleNamespace(
            launch_draft_graph_metadata=launch,
            prepare_draft_graph_metadata=lambda items, table, pool: (table, pool),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.model_executor.forward_batch_info",
        SimpleNamespace(ForwardMode=SimpleNamespace(DECODE="decode")),
    )
    batch = SimpleNamespace(
        batch_size=2,
        seq_lens=SimpleNamespace(device=SimpleNamespace(type="musa")),
        req_pool_indices=object(),
    )
    backend = SimpleNamespace(_can_replay_with_gpu_kernels=lambda *_: True)
    draft = SimpleNamespace(attn_backends=[backend])
    original = Mock()
    for padding in (0, 1):
        pool = object()
        backend.req_to_token = object()
        backend.token_to_kv_pool = pool
        indexer = SimpleNamespace(
            token_to_kv_pool=pool, graph_compressed_page_table=torch.empty(2, 8)
        )
        item = SimpleNamespace(sequence_lengths=torch.ones(2), indexer_metadata=indexer)
        backend._cuda_graph_metadata = {("decode", 2): item}
        batch.num_padding = padding
        metadata._replay_multistep_draft_metadata(original, draft, batch)
        launch.assert_called_with(
            (backend.req_to_token, pool),
            batch.seq_lens,
            batch.req_pool_indices,
            2,
            padding,
        )
        assert backend.forward_metadata is item
    original.assert_not_called()
    metadata._replay_multistep_draft_metadata(original, draft, batch, in_capture=True)
    original.assert_called_once()


def test_empty_peer_gdn_and_padding(monkeypatch):
    from sglang_fl.models.qwen4_qsa import _valid_indices

    monkeypatch.setattr(vendor, "_active", SimpleNamespace(get=lambda: True))
    original = Mock()
    layer = SimpleNamespace(num_v_heads=8, head_v_dim=128)
    empty = torch.empty(0, 2560, dtype=torch.bfloat16)
    out = vendor._extend_gdn(original, None, layer, None, empty, None, None)
    assert out.shape == (1, 0, 8, 128) and out.dtype == empty.dtype
    original.assert_not_called()
    m = SimpleNamespace(is_cuda_graph=False, token_to_batch_idx=torch.zeros(3))
    mode = SimpleNamespace(
        is_extend_without_speculative=lambda: True, is_decode=lambda: False
    )
    batch = SimpleNamespace(forward_mode=mode, extend_seq_lens_cpu=[1, 2])
    indices = torch.arange(8).view(4, 2)
    assert torch.equal(_valid_indices(indices, m, batch, 4), indices[:3])
    batch.extend_seq_lens_cpu = [2, 2]
    with pytest.raises(ValueError, match="row mismatch"):
        _valid_indices(indices, m, batch, 4)


def test_draft_pool_ids_follow_logical_rows_only():
    from sglang_fl.models.qwen4_qsa import _lookup_draft_indices

    pools = torch.arange(16)
    batch = SimpleNamespace(
        _original_batch_size=15,
        req_pool_indices=pools,
        forward_mode=SimpleNamespace(is_decode=lambda: True),
        dp_padding_mode=object(),
    )
    state = SimpleNamespace(is_cuda_graph=False)
    index = SimpleNamespace(decode_logical_positions=torch.arange(15))
    backend = SimpleNamespace(
        forward_metadata=state, get_indexer_metadata=lambda *_: index
    )

    def lookup(_self, view, _layer):
        return view.req_pool_indices

    assert _lookup_draft_indices(lookup, backend, batch, 2).shape == (15,)
    assert batch.req_pool_indices is pools
    state.is_cuda_graph = True
    assert _lookup_draft_indices(lookup, backend, batch, 2) is pools


def test_empty_attention_returns_zero_rows_before_qkv():
    from sglang_fl.models.qwen4_qsa import _self_attention

    original = Mock()
    x = torch.empty(0, 2560, dtype=torch.bfloat16)
    model = SimpleNamespace(_fl_qwen38=True)
    batch = SimpleNamespace(attn_cp_metadata=None)
    result = _self_attention(original, model, None, x, batch)
    assert result.shape == x.shape and result.dtype == x.dtype
    original.assert_not_called()


@pytest.mark.parametrize("inplace", [True, False])
def test_nonempty_gdn_preserves_upstream_outputs_and_state(monkeypatch, inplace):
    """A and h belong to the upstream FLA API. Do not substitute final_state."""
    monkeypatch.setattr(vendor, "_active", SimpleNamespace(get=lambda: True))
    data = torch.ones(3, 2)
    state = torch.zeros(1)
    chunks = torch.empty(1, 1, 2, 4, 4)

    def upstream(backend, layer, batch, mixed, a, b, **kw):
        assert kw["inplace_update"] == inplace
        if inplace:
            state.add_(1)
        return mixed, chunks

    for _ in range(2):
        output, h = vendor._extend_gdn(
            upstream, None, None, None, data, None, None, inplace_update=inplace
        )
        assert h is chunks and output is data
    assert state.item() == (2 if inplace else 0)


def test_untargeted_model_retains_upstream_tuning():
    original = Mock(return_value=(32, 1))
    result = vendor._select_recurrent_launch_config_musa(
        original, 8, 2, 4, 128, 128, False
    )
    assert result == (32, 1)
    original.assert_called_once()


def test_gdn_kernel_launcher_is_scoped_without_mutating_autotuner():
    class Autotuner:
        def __init__(self, configs):
            self.configs = list(configs)
            self.cache = {"existing": object()}

        def __getitem__(self, grid):
            return lambda *args, **kwargs: (self.configs[0], grid, kwargs)

    class Heuristics:
        def __init__(self, fn):
            self.fn = fn

        def __getitem__(self, grid):
            return self.fn[grid]

    original_auto = Autotuner(["original", "other"])
    original_cache = dict(original_auto.cache)
    original = Heuristics(original_auto)
    pinned_class = vendor._kernel_launcher(
        original, "pinned", lambda kwargs: kwargs.get("eligible", False)
    )
    token = vendor._active.set(False)
    try:
        assert pinned_class[("grid",)](eligible=True)[0] == "original"
        token2 = vendor._active.set(True)
        try:
            assert pinned_class[("grid",)](eligible=False)[0] == "original"
            assert pinned_class[("grid",)](eligible=True)[0] == "pinned"
        finally:
            vendor._active.reset(token2)
    finally:
        vendor._active.reset(token)
    assert original_auto.configs == ["original", "other"]
    assert original_auto.cache == original_cache

    direct = Autotuner(["original", "other"])
    pinned_direct = vendor._kernel_launcher(
        direct, "pinned", lambda kwargs: kwargs.get("eligible", False)
    )
    token = vendor._active.set(True)
    try:
        assert pinned_direct[("grid",)](eligible=True)[0] == "pinned"
    finally:
        vendor._active.reset(token)
    assert direct.configs == ["original", "other"]


def test_gdn_pin_guards_match_qwen38_shapes():
    bf16 = torch.empty(1, dtype=torch.bfloat16)
    kkt = {
        "k": bf16,
        "H": 24,
        "Hg": 8,
        "K": 128,
        "BT": 64,
        "BC": 16,
    }
    assert vendor._gdn_kkt_eligible(kkt)
    for key, value in (
        ("k", torch.empty(1)),
        ("H", 16),
        ("Hg", 4),
        ("K", 64),
        ("BT", 128),
        ("BC", 32),
    ):
        modified = dict(kkt)
        modified[key] = value
        assert not vendor._gdn_kkt_eligible(modified)

    chunk_h = {
        "k": bf16,
        "v": bf16,
        "H": 24,
        "Hg": 8,
        "K": 128,
        "V": 128,
        "BT": 64,
        "USE_GK": False,
    }
    assert vendor._gdn_chunk_h_eligible(chunk_h)
    for key, value in (
        ("v", torch.empty(1)),
        ("H", 16),
        ("Hg", 4),
        ("K", 64),
        ("V", 64),
        ("BT", 128),
        ("USE_GK", True),
    ):
        modified = dict(chunk_h)
        modified[key] = value
        assert not vendor._gdn_chunk_h_eligible(modified)


@pytest.mark.parametrize(
    "rows",
    [1, 512, 513, 1024, 2048, 4095, 4096, 16384, 32768, 65536, 131070],
)
def test_moe_tile_policy_is_scoped(monkeypatch, rows):
    original = Mock(return_value="upstream")
    monkeypatch.setattr(
        vendor.torch,
        "musa",
        SimpleNamespace(is_available=lambda: True),
        raising=False,
    )
    token = vendor._active.set(True)
    try:
        cfg, down = vendor._try_get_optimal_moe_config_musa(
            original,
            (512, 160, 2560),
            (512, 2560, 80),
            10,
            None,
            rows,
            return_down_config=True,
        )
    finally:
        vendor._active.reset(token)
    assert cfg == {
        "BLOCK_SIZE_M": 16 if rows <= 512 else 64,
        "BLOCK_SIZE_N": 128 if rows >= 4096 else 64,
        "BLOCK_SIZE_K": 64,
        "GROUP_SIZE_M": 8 if 512 < rows < 4096 else 1,
        "num_warps": 8 if rows >= 4096 else 4,
        "num_stages": 1,
    }
    assert down == (None, None)
    original.assert_not_called()

    vendor._try_get_optimal_moe_config_musa(
        original,
        (512, 160, 2560),
        (512, 2560, 80),
        10,
        None,
        65536,
    )
    original.assert_called_once()


@pytest.mark.parametrize(
    "config, padded, mapping",
    [
        ({"use_grouped_topk": True}, False, False),
        ({"scoring_func": "sqrtsoftplus"}, False, False),
        ({"routed_scaling_factor": 1.25}, False, False),
        (
            {
                "routed_scaling_factor": 1.25,
                "apply_routed_scaling_factor_on_output": True,
            },
            False,
            False,
        ),
        ({}, True, False),
        ({}, False, True),
    ],
)
def test_router_delegates_before_launch_without_mutating_config(
    monkeypatch, config, padded, mapping
):
    from sglang_fl.dispatch.backends.vendor.mthreads.impl.topk import topk_musa

    upstream = Mock()
    kernels = Mock()
    monkeypatch.setitem(sys.modules, "sglang.srt.layers.moe.topk", upstream)
    monkeypatch.setitem(
        sys.modules, "sglang.srt.hardware_backend.musa.kernels.topk", kernels
    )
    cfg = SimpleNamespace(
        **{"scoring_func": "softmax", "torch_native": False, **config}
    )
    obj = SimpleNamespace(layer_id=3, topk_config=cfg)
    locations = object() if mapping else None
    n = torch.tensor(1) if padded else None
    x = torch.ones((3, 4))
    logits = torch.ones((3, 8))
    assert (
        topk_musa(
            obj,
            x,
            logits,
            num_token_non_padded=n,
            expert_location_dispatch_info=locations,
        )
        is upstream.select_experts.return_value
    )
    args = upstream.select_experts.call_args.kwargs
    assert args["topk_config"] is not cfg and args["topk_config"].torch_native
    assert not cfg.torch_native
    assert args["expert_location_dispatch_info"] is locations
    assert args["num_token_non_padded"] is n
    kernels.topk_softmax.assert_not_called()
    kernels.topk_sigmoid.assert_not_called()


def test_flagos_qwen4_registers_prefill_moe_and_kkt_ops():
    from sglang_fl.dispatch.backends.flagos.qwen4 import OP_NAMES

    for op_name in (
        "qwen4_gdn_kkt_solve",
        "qwen4_hc_down_inject_silu",
        "qwen4_moe_decode_g1_silu",
        "qwen4_moe_decode_g2",
        "qwen4_moe_prefill_g1_silu",
        "qwen4_moe_prefill_g1_silu_packed",
        "qwen4_moe_unperm_sum",
    ):
        assert op_name in OP_NAMES


def test_musa_yaml_blacklists_foreach_copy_and_max():
    from pathlib import Path

    import yaml

    import sglang_fl

    cfg_path = (
        Path(sglang_fl.__file__).resolve().parent / "dispatch" / "config" / "musa.yaml"
    )
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    blacklist = set(data.get("flagos_blacklist", ()))
    assert "_foreach_copy_" in blacklist
    assert "max" in blacklist


def test_gdn_target_verify_musa_contract_guards(monkeypatch):
    from sglang_fl.dispatch.backends.vendor.mthreads import qwen38 as vendor

    calls = []

    def fake_mate_decode(**kw):
        calls.append(kw)
        b, t = kw["q"].shape[:2]
        hv = kw["v"].shape[2]
        return torch.ones((b, t, hv, 128), dtype=torch.bfloat16), kw["state"]

    monkeypatch.setattr(vendor, "_get_mate_gdn_decode", lambda: fake_mate_decode)

    def make_inputs(B=4, T=4, device_type="musa", cache_steps=4):
        class FakeTensor(torch.Tensor):
            @property
            def device(self):
                return SimpleNamespace(type=device_type)

        def wrap(t):
            return t.as_subclass(FakeTensor)

        q = wrap(torch.zeros((1, B * T, 8, 128), dtype=torch.bfloat16))
        k = wrap(torch.zeros((1, B * T, 8, 128), dtype=torch.bfloat16))
        v = wrap(torch.zeros((1, B * T, 24, 128), dtype=torch.bfloat16))
        a = wrap(torch.zeros((B * T, 24), dtype=torch.bfloat16))
        b = wrap(torch.zeros((B * T, 24), dtype=torch.bfloat16))
        a_log = wrap(torch.zeros((24,), dtype=torch.float32))
        dt_bias = wrap(torch.zeros((24,), dtype=torch.float32))
        ssm = wrap(torch.zeros((16, 24, 128, 128), dtype=torch.float32))
        idx = wrap(torch.arange(B, dtype=torch.int32))
        cu = wrap(torch.arange(0, (B + 1) * T, T, dtype=torch.int32))
        inter = wrap(torch.zeros((16, cache_steps, 24, 128, 128), dtype=torch.float32))
        inter_idx = wrap(torch.arange(B, dtype=torch.int32))
        return dict(
            A_log=a_log,
            dt_bias=dt_bias,
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            ssm_states=ssm,
            cache_indices=idx,
            query_start_loc=cu,
            intermediate_states_buffer=inter,
            intermediate_state_indices=inter_idx,
            cache_steps=cache_steps,
            retrieve_parent_token=None,
        )

    original = Mock(return_value="fallback")
    inp = make_inputs()

    # Outside Qwen3.8 forward context -> must fall back.
    assert vendor._gdn_target_verify_musa(original, object(), **inp) == "fallback"
    assert len(calls) == 0
    assert original.call_count == 1

    tok = vendor._active.set(True)
    try:
        # Eligible linear MTP verify -> routes to MATE.
        out = vendor._gdn_target_verify_musa(original, object(), **inp)
        assert tuple(out.shape) == (1, 16, 24, 128)
        assert len(calls) == 1
        assert calls[0]["state_layout"] == "VK"
        assert calls[0]["disable_state_update"] is True
        assert calls[0]["use_qk_l2norm"] is True

        # Tree verify (retrieve_parent_token != None) -> falls back.
        inp_tree = dict(
            inp, retrieve_parent_token=torch.zeros((4, 4), dtype=torch.int32)
        )
        assert (
            vendor._gdn_target_verify_musa(original, object(), **inp_tree) == "fallback"
        )
        assert original.call_count == 2

        # stable_rows=True -> falls back.
        assert (
            vendor._gdn_target_verify_musa(original, object(), stable_rows=True, **inp)
            == "fallback"
        )
        assert original.call_count == 3

        # cache_steps=1 -> falls back.
        inp_t1 = make_inputs(B=4, T=1, cache_steps=1)
        assert (
            vendor._gdn_target_verify_musa(original, object(), **inp_t1) == "fallback"
        )
        assert original.call_count == 4
    finally:
        vendor._active.reset(tok)


def test_flagcx_all_to_all_validation():
    from sglang_fl.distributed.device_communicators.flagcx import FlagCXCommunicator

    comm = FlagCXCommunicator.__new__(FlagCXCommunicator)
    comm.world_size = 4
    comm.rank = 0
    comm.device = torch.device("cpu")
    comm.device_group = None
    comm.flagcx = None

    msg = "FlagCX all_to_all requires contiguous same-dtype tensors"
    with pytest.raises(ValueError, match=msg):
        comm.all_to_all(
            torch.empty(4, dtype=torch.float32),
            torch.empty(4, dtype=torch.bfloat16),
        )
    with pytest.raises(ValueError, match=msg):
        comm.all_to_all(
            torch.empty((4, 2), dtype=torch.bfloat16),
            torch.empty((8, 2), dtype=torch.bfloat16),
        )
    with pytest.raises(ValueError, match=msg):
        comm.all_to_all(
            torch.empty(6, dtype=torch.bfloat16),
            torch.empty(6, dtype=torch.bfloat16),
        )
    with pytest.raises(ValueError, match=msg):
        x = torch.empty((4, 4), dtype=torch.bfloat16).t()
        comm.all_to_all(x, x)


def test_hybrid_prefill_moe_chunk_prefers_packed(monkeypatch):
    from sglang_fl.dispatch.backends.vendor.mthreads import qwen38 as vendor

    calls = []

    def fake_g1_packed(x, w1, topk_ids, block_m=64):
        calls.append(("g1_packed", tuple(x.shape), block_m))
        n = topk_ids.numel()
        return (
            torch.zeros((n, 80), dtype=torch.bfloat16),
            torch.arange(n, dtype=torch.int32),
            torch.zeros((w1.shape[0],), dtype=torch.int32),
        )

    def fake_ragged(d1, w2, counts, out, gemm_mode="per_expert"):
        calls.append(("ragged", tuple(d1.shape), gemm_mode))
        out.zero_()

    def fake_unperm(d2, inv, tw, out=None):
        calls.append(("unperm", tuple(d2.shape)))
        out.fill_(1.0)
        return out

    ops = {
        "qwen4_moe_prefill_g1_silu_packed": fake_g1_packed,
        "qwen4_moe_unperm_sum": fake_unperm,
    }
    monkeypatch.setattr(vendor, "resolve_op", lambda name: ops[name])
    monkeypatch.setattr(vendor, "_get_mate_ragged_moe_gemm", lambda: fake_ragged)

    x = torch.zeros((16, 256), dtype=torch.bfloat16)
    w1 = torch.zeros((8, 160, 256), dtype=torch.bfloat16)
    w2 = torch.zeros((8, 256, 80), dtype=torch.bfloat16)
    tw = torch.ones((16, 4), dtype=torch.float32)
    ids = torch.zeros((16, 4), dtype=torch.int32)
    out = torch.empty_like(x)

    vendor._run_hybrid_prefill_moe_chunk(x, w1, w2, tw, ids, out)
    assert [c[0] for c in calls] == ["g1_packed", "ragged", "unperm"]
    assert calls[1][2] == "per_expert"
    assert float(out.min().item()) == 1.0


def test_copy_result_to_cpu_musa_contract(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from sglang_fl.dispatch.backends.vendor.mthreads import qwen38 as vendor

    calls = []
    batch_result = SimpleNamespace(
        copy_to_cpu=lambda return_logprob, return_hidden_states: calls.append(
            ("direct", return_logprob, return_hidden_states)
        )
    )
    batch = SimpleNamespace(return_logprob=True, return_hidden_states=False)
    orig = MagicMock(side_effect=lambda *a, **kw: calls.append(("orig",)))

    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_available=lambda: True), raising=False
    )
    sched_sync = SimpleNamespace(enable_async_d2h_copy=False)
    vendor._copy_result_to_cpu_musa(orig, sched_sync, batch_result, batch)
    assert calls == [("direct", True, False)]
    assert orig.call_count == 0

    sched_async = SimpleNamespace(enable_async_d2h_copy=True)
    vendor._copy_result_to_cpu_musa(orig, sched_async, batch_result, batch)
    assert calls[-1] == ("orig",)
    assert orig.call_count == 1


def test_should_defer_prefill_lockstep_single_exchange(monkeypatch):
    import sys
    from types import SimpleNamespace

    from sglang_fl.models import qwen4_prefill as coalesce

    monkeypatch.setenv("SGLANG_DP_IDLE_PREFILL_WAIT_S", "0.5")
    monkeypatch.setenv("SGLANG_DP_WAVE_COALESCE_STEPS", "32")
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.runtime_context",
        SimpleNamespace(get_parallel=lambda: SimpleNamespace(attn_dp_rank=0)),
    )

    exchanges = []

    def fake_exchange(state):
        exchanges.append(state)
        return [
            list(state),
            [1, 0, 0, 1, 16, 0, 0, 0, 1, 0],
        ]

    monkeypatch.setattr(coalesce, "_exchange", fake_exchange)

    running = SimpleNamespace(is_empty=lambda: False, batch_size=lambda: 16)
    sched = SimpleNamespace(
        require_mlp_sync=True,
        prefill_delayer=None,
        prefill_decode_interval=20,
        chunked_prefill_size=131072,
        waiting_queue=[],
        last_batch=object(),
        chunked_req=None,
        max_running_requests=16,
        _prefill_decode_interval_remaining=0,
        _fl_wave_defer_steps=0,
        prefill_decode_interval_min_bs=6,
    )
    assert coalesce.should_defer_prefill_lockstep(sched, running) is True
    assert len(exchanges) == 1
