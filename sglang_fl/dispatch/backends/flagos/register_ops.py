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

# FlagOS backend operator registrations.

from __future__ import annotations

import functools
from importlib import import_module

from sglang_fl.dispatch.types import OpImpl, BackendImplKind, BackendPriority


def _bind_is_available(fn, is_available_fn):
    """Wrap a function and bind _is_available attribute."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return fn(*args, **kwargs)

    wrapper._is_available = is_available_fn
    return wrapper


@functools.lru_cache(maxsize=None)
def _get_public_operator(module, name):
    try:
        return getattr(import_module(module), name, None)
    except ImportError:
        return None


def _public_operator(name, module):
    operator = functools.partial(_get_public_operator, module, name)

    def run(*args, **kwargs):
        return operator()(*args, **kwargs)

    return OpImpl(
        op_name=name,
        impl_id="default.flagos",
        kind=BackendImplKind.DEFAULT,
        fn=_bind_is_available(run, lambda: operator() is not None),
        vendor=None,
        priority=BackendPriority.DEFAULT,
    )


def register_builtins(registry) -> None:
    """Register all FlagOS (DEFAULT) operator implementations."""
    from .flagos import FlagOSBackend

    backend = FlagOSBackend()
    is_avail = backend.is_available

    impls = [
        _public_operator("hadamard_transform", "flag_gems"),
        _public_operator("kpool_topk_transform", "flag_gems.fused"),
        OpImpl(
            op_name="silu_and_mul",
            impl_id="default.flagos",
            kind=BackendImplKind.DEFAULT,
            fn=_bind_is_available(backend.silu_and_mul, is_avail),
            vendor=None,
            priority=BackendPriority.DEFAULT,
        ),
        OpImpl(
            op_name="rms_norm",
            impl_id="default.flagos",
            kind=BackendImplKind.DEFAULT,
            fn=_bind_is_available(backend.rms_norm, is_avail),
            vendor=None,
            priority=BackendPriority.DEFAULT,
        ),
        OpImpl(
            op_name="rotary_embedding",
            impl_id="default.flagos",
            kind=BackendImplKind.DEFAULT,
            fn=_bind_is_available(backend.rotary_embedding, is_avail),
            vendor=None,
            priority=BackendPriority.DEFAULT,
        ),
        OpImpl(
            op_name="topk",
            impl_id="default.flagos",
            kind=BackendImplKind.DEFAULT,
            fn=_bind_is_available(backend.topk, is_avail),
            vendor=None,
            priority=BackendPriority.DEFAULT,
        ),
        OpImpl(
            op_name="mrotary_embedding",
            impl_id="default.flagos",
            kind=BackendImplKind.DEFAULT,
            fn=_bind_is_available(backend.mrotary_embedding, is_avail),
            vendor=None,
            priority=BackendPriority.DEFAULT,
        ),
        OpImpl(
            op_name="fused_recurrent_gated_delta_rule",
            impl_id="default.flagos",
            kind=BackendImplKind.DEFAULT,
            fn=_bind_is_available(
                backend.fused_recurrent_gated_delta_rule,
                functools.partial(
                    backend.is_op_available, "fused_recurrent_gated_delta_rule"
                ),
            ),
            vendor=None,
            priority=BackendPriority.DEFAULT,
        ),
    ]

    for op_name in (
        "chunk_gated_delta_rule",
        "fused_recurrent_gated_delta_rule_packed_decode",
        "fused_moe",
    ):
        impls.append(
            OpImpl(
                op_name=op_name,
                impl_id="default.flagos",
                kind=BackendImplKind.DEFAULT,
                fn=_bind_is_available(
                    getattr(backend, op_name),
                    functools.partial(backend.is_op_available, op_name),
                ),
                vendor=None,
                priority=BackendPriority.DEFAULT,
            )
        )

    registry.register_many(impls)
