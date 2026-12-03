# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


def _prepare_decode_buffer(result, dispatcher, *args, **kwargs):
    from sglang.srt.runtime_context import get_disagg

    if get_disagg().disaggregation_mode == "decode":
        dispatcher._get_buffer()


def setup_deepep_init() -> None:
    from sglang.srt.layers.moe.token_dispatcher import deepep
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    from sglang.srt.utils import is_musa

    if not is_musa():
        return
    target = getattr(deepep, "_DeepEPDispatcherImplLowLatency", None)
    if target is None or not callable(getattr(target, "_get_buffer", None)):
        return
    # Initialize the stock process-owned buffer before the first graph capture.
    HookRegistry.register(
        "sglang.srt.layers.moe.token_dispatcher.deepep._DeepEPDispatcherImplLowLatency.__init__",
        _prepare_decode_buffer,
        HookType.AFTER,
    )
