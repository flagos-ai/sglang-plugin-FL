# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from contextvars import ContextVar

prefill_capture_runner = ContextVar("sglang_fl_musa_prefill_capture_runner", default=None)


def _scope_prefill_capture(original, runner, *args, **kwargs):
    token = prefill_capture_runner.set(runner)
    try:
        return original(runner, *args, **kwargs)
    finally:
        prefill_capture_runner.reset(token)


def setup_prefill_capture_scope() -> None:
    from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
        PrefillCudaGraphRunner,
    )
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    from sglang.srt.utils import is_musa

    if is_musa() and hasattr(PrefillCudaGraphRunner, "capture_one_shape"):
        HookRegistry.register(
            "sglang.srt.model_executor.runner.prefill_cuda_graph_runner."
            "PrefillCudaGraphRunner.capture_one_shape",
            _scope_prefill_capture,
            HookType.AROUND,
        )
