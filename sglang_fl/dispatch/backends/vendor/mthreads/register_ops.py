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

# MUSA (Moore Threads) backend operator registrations.

from __future__ import annotations

import functools

from sglang_fl.dispatch.types import BackendImplKind, BackendPriority, OpImpl


def _bind_is_available(fn, is_available_fn):
    """Wrap a function and bind _is_available attribute."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return fn(*args, **kwargs)

    wrapper._is_available = is_available_fn
    return wrapper


@functools.lru_cache(maxsize=None)
def _flaggems_sglang_operator(name):
    try:
        from flaggems_sglang import get_op
    except ImportError:
        return None
    return get_op(name)


def _flaggems_sglang_impl(name, is_available):
    operator = functools.partial(_flaggems_sglang_operator, name)

    def run(*args, **kwargs):
        return operator()(*args, **kwargs)

    return OpImpl(
        op_name=name,
        impl_id="vendor.musa",
        kind=BackendImplKind.VENDOR,
        fn=_bind_is_available(run, lambda: is_available() and operator() is not None),
        vendor="mthreads",
        priority=BackendPriority.VENDOR,
    )


def register_builtins(registry) -> None:
    """Register all MUSA (VENDOR) operator implementations."""
    from .impl.activation import silu_and_mul_clamp_musa
    from .musa import MusaBackend

    backend = MusaBackend()
    is_avail = backend.is_available

    impls = [
        OpImpl(
            op_name="silu_and_mul_clamp",
            impl_id="vendor.musa",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(silu_and_mul_clamp_musa, is_avail),
            vendor="mthreads",
            priority=BackendPriority.VENDOR,
        ),
        _flaggems_sglang_impl("eagle_greedy_verify", is_avail),
        _flaggems_sglang_impl("draft_topk1_inplace", is_avail),
        _flaggems_sglang_impl("dequantize_dsa_fa3_kv", is_avail),
        _flaggems_sglang_impl("masked_swiglu_fp8", is_avail),
        _flaggems_sglang_impl("masked_swiglu_fp8_from_bounded_dispatch", is_avail),
        _flaggems_sglang_impl("mhc_post_four_streams", is_avail),
        _flaggems_sglang_impl("moe_topk_from_router_logits", is_avail),
        _flaggems_sglang_impl("moe_topk_from_sigmoid_scores", is_avail),
        _flaggems_sglang_impl("per_token_group_quant_fp8_row_major", is_avail),
        _flaggems_sglang_impl("pcp_reorder_rows", is_avail),
        _flaggems_sglang_impl("make_fp8_eager_prefill_moe_workspace", is_avail),
        _flaggems_sglang_impl("fp8_eager_prefill_moe", is_avail),
        _flaggems_sglang_impl("compact_fp8_verify_moe_routing", is_avail),
        _flaggems_sglang_impl("fp8_verify_moe_projection", is_avail),
        _flaggems_sglang_impl("fp8_prefill_moe_plan", is_avail),
        _flaggems_sglang_impl("run_fp8_prefill_moe_plan", is_avail),
        OpImpl(
            op_name="silu_and_mul",
            impl_id="vendor.musa",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.silu_and_mul, is_avail),
            vendor="mthreads",
            priority=BackendPriority.VENDOR,
        ),
        OpImpl(
            op_name="rms_norm",
            impl_id="vendor.musa",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.rms_norm, is_avail),
            vendor="mthreads",
            priority=BackendPriority.VENDOR,
        ),
        OpImpl(
            op_name="rotary_embedding",
            impl_id="vendor.musa",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.rotary_embedding, is_avail),
            vendor="mthreads",
            priority=BackendPriority.VENDOR,
        ),
        OpImpl(
            op_name="topk",
            impl_id="vendor.musa",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.topk, is_avail),
            vendor="mthreads",
            priority=BackendPriority.VENDOR,
        ),
        OpImpl(
            op_name="gemma_rms_norm",
            impl_id="vendor.musa",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.gemma_rms_norm, is_avail),
            vendor="mthreads",
            priority=BackendPriority.VENDOR,
        ),
        OpImpl(
            op_name="mrotary_embedding",
            impl_id="vendor.musa",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.mrotary_embedding, is_avail),
            vendor="mthreads",
            priority=BackendPriority.VENDOR,
        ),
        OpImpl(
            op_name="fused_moe",
            impl_id="vendor.musa",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.fused_moe, is_avail),
            vendor="mthreads",
            priority=BackendPriority.VENDOR,
        ),
        OpImpl(
            op_name="chunk_gated_delta_rule",
            impl_id="vendor.musa",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.chunk_gated_delta_rule, is_avail),
            vendor="mthreads",
            priority=BackendPriority.VENDOR,
        ),
        OpImpl(
            op_name="fused_recurrent_gated_delta_rule",
            impl_id="vendor.musa",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.fused_recurrent_gated_delta_rule, is_avail),
            vendor="mthreads",
            priority=BackendPriority.VENDOR,
        ),
        OpImpl(
            op_name="fused_recurrent_gated_delta_rule_packed_decode",
            impl_id="vendor.musa",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(
                backend.fused_recurrent_gated_delta_rule_packed_decode, is_avail
            ),
            vendor="mthreads",
            priority=BackendPriority.VENDOR,
        ),
    ]

    registry.register_many(impls)
