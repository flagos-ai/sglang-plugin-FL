# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

from sglang_fl.dispatch.types import BackendImplKind, BackendPriority, OpImpl


def register_builtins(registry) -> None:
    from .impl.dsv4_prefill_topk import try_dsv4_prefill_topk

    registry.register_impl(
        OpImpl(
            op_name="dsv4_prefill_topk",
            impl_id="vendor.thead",
            kind=BackendImplKind.VENDOR,
            fn=try_dsv4_prefill_topk,
            vendor="thead",
            priority=BackendPriority.VENDOR,
        )
    )
