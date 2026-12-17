"""Use the SGLang 1.0 PD control protocol with FlagCX one-sided writes.

The upstream manager owns wire frames, staging, abort acknowledgments, and
KV layout validation. Do not duplicate those protocols in the transport.
"""

import os
import time

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.mooncake.conn import (
    MooncakeKVBootstrapServer as FlagcxKVBootstrapServer,
    MooncakeKVManager,
    MooncakeKVReceiver,
    MooncakeKVSender,
)
from sglang.srt.disaggregation.mooncake.utils import (
    check_mooncake_custom_mem_pool_enabled,
)
from sglang.srt.utils import is_npu
from sglang.srt.runtime_context import get_serving

from . import stats
from .transfer_engine import init_flagcx_transfer_engine

__all__ = [
    "FlagcxKVBootstrapServer",
    "FlagcxKVManager",
    "FlagcxKVReceiver",
    "FlagcxKVSender",
]


class FlagcxKVManager(MooncakeKVManager):
    # FlagCX cannot deregister old KV buffers when changing roles in-process.
    supports_role_switch = False

    def init_engine(self):
        self._metric_labels = {
            "model_name": get_serving().served_model_name,
            "engine_type": self.disaggregation_mode.value,
            "tp_rank": str(self.attn_tp_rank),
            "pp_rank": str(self.pp_rank),
        }
        if check_mooncake_custom_mem_pool_enabled()[0]:
            raise ValueError(
                "Mooncake custom memory pools are not supported with FlagCX"
            )
        ib_device = self.kv_args.ib_device
        if ib_device:
            os.environ.setdefault("FLAGCX_IB_HCA", ib_device)
        self.engine = init_flagcx_transfer_engine(
            self.local_ip, self.kv_args.gpu_id, ib_device
        )

    def register_buffer_to_engine(self):
        # MetadataBuffers are host-resident on NVIDIA. Registering those via
        # the GPU path probes CUDA IPC on a host pointer and poisons CUDA state.
        host_ptrs = set() if is_npu() else set(self.kv_args.aux_data_ptrs or ())
        # Upstream deduplicates the regions and skips empty entries.
        regions = self._registerable_regions()
        for use_host, register in (
            (False, self.engine.batch_register),
            (True, self.engine.batch_register_host),
        ):
            batch = [
                (ptr, size) for ptr, size in regions if (ptr in host_ptrs) == use_host
            ]
            if batch:
                ptrs, sizes = zip(*batch)
                if register(list(ptrs), list(sizes)) != 0:
                    raise RuntimeError("Failed to register FlagCX PD memory")

    def _register_staging_memory(self, ptr, size):
        if self.engine.batch_register([ptr], [size]) != 0:
            raise RuntimeError("Failed to register FlagCX PD staging memory")

    def parse_kv_status_message(self, msg):
        status = super().parse_kv_status_message(msg)
        if status is not None and status[1] == KVPoll.Failed:
            stats.record_failed_recv(self._metric_labels)
        return status

    def _transfer_data(self, session_id, transfer_blocks):
        start = time.perf_counter()
        result = super()._transfer_data(session_id, transfer_blocks)
        if result:
            stats.record_failed_transfer(self._metric_labels)
        elif transfer_blocks:
            stats.record_transfer(
                time.perf_counter() - start,
                sum(size for _, _, size in transfer_blocks),
                len(transfer_blocks),
                self._metric_labels,
            )
        return result


class FlagcxKVSender(MooncakeKVSender):
    def _check_bootstrap_timeout(self):
        status = super()._check_bootstrap_timeout()
        if status is not None:
            stats.record_kv_expired_req(self.kv_mgr._metric_labels)
        return status


class FlagcxKVReceiver(MooncakeKVReceiver):
    def _check_waiting_timeout(self):
        status = super()._check_waiting_timeout()
        if status is not None:
            stats.record_kv_expired_req(self.kv_mgr._metric_labels)
        return status
