import struct
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

sglang = pytest.importorskip("sglang")


def _registration_message(staging_base_ptr=b"", staging_total_size=b""):
    return [
        b"room",
        b"127.0.0.1",
        b"12345",
        b"session",
        struct.pack("2Q", 100, 200),
        struct.pack("Q", 300),
        b"",
        b"0",
        b"1",
        b"128",
        b"",
        b"",
        b"0",
        staging_base_ptr,
        staging_total_size,
    ]


def test_registration_parses_sglang_0518_staging_frames():
    if not sglang.__version__.startswith("0.5."):
        pytest.skip("0.5 registration format")
    from sglang_fl.disaggregation.conn import KVArgsRegisterInfo

    info = KVArgsRegisterInfo.from_zmq(
        _registration_message(struct.pack("Q", 0x1234), b"4096")
    )

    assert info.staging is not None
    assert info.staging.base_ptr == 0x1234
    assert info.staging.total_size == 4096


def test_registration_without_staging_frames_uses_none():
    if not sglang.__version__.startswith("0.5."):
        pytest.skip("0.5 registration format")
    from sglang_fl.disaggregation.conn import KVArgsRegisterInfo

    info = KVArgsRegisterInfo.from_zmq(_registration_message())

    assert info.staging is None


@pytest.mark.skipif(sglang.__version__.startswith("0.5."), reason="1.0 PD protocol")
def test_v1_registration_uses_flagcx_host_api_and_deduplicates(monkeypatch):
    from sglang_fl.disaggregation import FlagcxKVManager, conn_v1

    monkeypatch.setattr(conn_v1, "is_npu", lambda: False)
    manager = object.__new__(FlagcxKVManager)
    manager.engine = Mock()
    manager.engine.batch_register.return_value = 0
    manager.engine.batch_register_host.return_value = 0
    manager.kv_args = SimpleNamespace(
        kv_data_ptrs=[1, 2],
        kv_data_lens=[8, 0],
        aux_data_ptrs=[3],
        aux_data_lens=[4],
        state_data_ptrs=[[1, 4]],
        state_data_lens=[[8, 16]],
    )
    manager.register_buffer_to_engine()
    manager.engine.batch_register.assert_called_once_with([1, 4], [8, 16])
    manager.engine.batch_register_host.assert_called_once_with([3], [4])

    manager.engine.batch_register.return_value = -1
    with pytest.raises(RuntimeError, match="register FlagCX PD memory"):
        manager.register_buffer_to_engine()
