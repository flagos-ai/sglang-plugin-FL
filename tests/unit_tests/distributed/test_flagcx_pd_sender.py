"""Verify FlagCX's disaggregated rank and state transfer contracts."""

import inspect
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest


@pytest.mark.parametrize("routed_rank", (False, True))
def test_prefill_sender_preserves_explicit_dp_route(monkeypatch, routed_rank):
    from sglang.srt.disaggregation.common import conn as common

    if "req_has_disagg_prefill_dp_rank" not in inspect.signature(
        common.CommonKVSender.__init__
    ).parameters:
        pytest.skip("The installed SGLang uses the original sender ABI")
    from sglang_fl.disaggregation.conn import FlagcxKVSender, KVPoll

    monkeypatch.setattr(
        common,
        "get_parallel",
        lambda: SimpleNamespace(
            dp_size=2, num_dp_ranks=2, load_balance_method="round_robin"
        ),
    )
    register = Mock()
    monkeypatch.setattr(common.CommonKVSender, "_register_prefill_dp_rank", register)
    manager = SimpleNamespace(
        sender_trace_module=None, deferred_bootstrap=None, is_dummy_cp_rank=False,
        update_status=Mock(),
    )
    sender = FlagcxKVSender(
        mgr=manager, bootstrap_addr="127.0.0.1:9000", bootstrap_room=21,
        dest_tp_ranks=[0], pp_rank=0,
        req_has_disagg_prefill_dp_rank=routed_rank,
    )
    assert register.call_count == int(not routed_rank)
    manager.update_status.assert_called_once_with(21, KVPoll.Bootstrapping)
    assert sender.bootstrap_room == 21 and sender.init_time is not None


def test_flagcx_matches_official_pd_keyword_contracts():
    from sglang.srt.disaggregation.base.conn import BaseKVReceiver, BaseKVSender
    from sglang_fl.disaggregation.conn import FlagcxKVReceiver, FlagcxKVSender

    for base, provider in ((BaseKVSender, FlagcxKVSender), (BaseKVReceiver, FlagcxKVReceiver)):
        for name in base.__abstractmethods__:
            contract = inspect.signature(getattr(base, name))
            implementation = inspect.signature(getattr(provider, name))
            positional = [object()]
            keywords = {}
            for parameter in tuple(contract.parameters.values())[1:]:
                if parameter.kind is inspect.Parameter.POSITIONAL_ONLY:
                    positional.append(object())
                elif parameter.kind in (
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    inspect.Parameter.KEYWORD_ONLY,
                ):
                    keywords[parameter.name] = object()
            implementation.bind(*positional, **keywords)


def test_flagcx_sends_partial_token_tail_as_last_physical_page():
    from sglang_fl.disaggregation.conn import FlagcxKVSender

    sender = object.__new__(FlagcxKVSender)
    sender.kv_mgr = SimpleNamespace(
        add_transfer_request=Mock(),
        enable_all_cp_ranks_for_transfer=False,
        is_dummy_cp_rank=False,
    )
    sender.bootstrap_room, sender.aux_index = 21, 37
    sender.curr_idx, sender.num_kv_indices = 0, 2
    sender._record_transfer_indices = Mock()
    first, last = np.array([10], dtype=np.int32), np.array([11], dtype=np.int32)
    states = [[3]]

    sender.send(first, num_kv_tokens=256)
    sender.send(last, states, num_kv_tokens=17)

    assert sender.kv_mgr.add_transfer_request.call_args_list == [
        call(21, first, slice(0, 1), False),
        call(21, last, slice(1, 2), True, aux_index=37, state_indices=states),
    ]
    assert sender.curr_idx == 2


def test_flagcx_transfers_hybrid_dsa_pages_and_live_ring_slots():
    from sglang_fl.disaggregation.conn import FlagcxKVManager, StateType

    if "DSA_TAIL" not in StateType.__members__:
        pytest.skip("The installed SGLang does not expose the DSA tail state")

    manager = object.__new__(FlagcxKVManager)
    manager.is_mla_backend, manager.is_hybrid_mla_backend = False, True
    manager.attn_tp_size = 8
    manager.kv_args = SimpleNamespace(
        state_types=[StateType.DSA, StateType.DSA_TAIL],
        state_data_ptrs=[[2000], [1000]],
        state_item_lens=[[16], [40]],
        state_dim_per_tensor=[[], []],
        prefill_start_layer=0,
        prefill_end_layer=1,
    )
    manager.get_mla_kv_ptrs_with_pp = lambda src, dst: (src, dst, len(src))
    manager._transfer_data = Mock(return_value=0)
    manager.record_failure = Mock()
    request = SimpleNamespace(
        room=21,
        flagcx_session_id="decode",
        dst_state_indices=[[11, 12], [3, 1, 3, 0, 0, 6]],
    )
    destination = SimpleNamespace(
        dst_state_data_ptrs=[[6000], [4000]],
        dst_state_item_lens=[[16], [60]],
        dst_state_dim_per_tensor=[[], []],
        dst_attn_tp_size=1,
    )

    assert manager.maybe_send_extra(
        request, [[7, 8], [2, 3, 1, 0, 2, 4]], None, destination
    ) == 0
    assert manager._transfer_data.call_args_list == [
        call("decode", [(2112, 6176, 32)]),
        call("decode", [(1110, 4190, 10), (1080, 4200, 20)]),
    ]
    manager.record_failure.assert_not_called()

    manager._transfer_data.reset_mock()
    assert manager._send_dsa_tail_state(
        request, [1000], [40], [4000], [60], [2, 3, 1, 0, 2, 4], []
    ) == -1
    manager._transfer_data.assert_not_called()
    assert manager.record_failure.call_args.args[0] == 21


def test_flagcx_slices_grouped_mamba_convolution_state():
    from sglang_fl.disaggregation import conn

    if conn._MAMBA_SLICE_BYTE_BLOCKS is None:
        pytest.skip("The installed SGLang does not expose grouped state slicing")

    manager = object.__new__(conn.FlagcxKVManager)
    manager.attn_tp_size = manager.state_tp_size = 2
    manager.kv_args = SimpleNamespace(engine_rank=1)
    manager._transfer_data = Mock(return_value=0)
    request = SimpleNamespace(flagcx_session_id="decode")

    assert manager._send_mamba_state_slice(
        request, [2], [100], [12], [6], [1000], [3], [24], [12], 0, 1,
        conv_shard_groups=[[4, 4, 4]], slice_outer_counts=[2],
    ) == 0
    manager._transfer_data.assert_called_once_with(
        "decode",
        [(124, 1074, 2), (126, 1078, 2), (128, 1082, 2),
         (130, 1086, 2), (132, 1090, 2), (134, 1094, 2)],
    )
