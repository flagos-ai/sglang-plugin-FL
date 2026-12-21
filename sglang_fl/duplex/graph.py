# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


"""TP1 graph integration, local to the serialized decoder execution context."""

from contextlib import contextmanager
from sglang.srt.platforms.interface import PlatformCapabilities

from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import (
    FullCudaGraphBackend,
)
from sglang.srt.platforms import current_platform


class _MusaCapture:
    """Wrap only this backend's module, never torch or another graph runner."""

    def __init__(self, device_module):
        self.module = device_module

    def __getattr__(self, name):
        return getattr(self.module, name)

    def graph(self, **kwargs):
        # torch_musa 2.9.0 raises on even empty_like in global and thread_local
        # mode when growing the graph-private arena. Only capture before the
        # server starts; no other stream may issue work during construction.
        return self.module.graph(**kwargs, capture_error_mode="relaxed")


class MusaFullGraphBackend(FullCudaGraphBackend):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._device_module = _MusaCapture(self._device_module)


@contextmanager
def duplex_graphs(enabled):
    """SRT reads advertised graph support before constructing its runner."""
    if not enabled or not current_platform.is_out_of_tree():
        yield
        return
    if not current_platform.support_cuda_graph():
        raise RuntimeError("platform does not provide device graphs")
    previous = current_platform.capabilities
    active = getattr(current_platform, "_duplex_graph_active", False)
    current_platform.capabilities = PlatformCapabilities(
        supports_triton=True, graph_capture=True
    )
    current_platform._duplex_graph_active = True
    try:
        yield
    finally:
        current_platform.capabilities = previous
        current_platform._duplex_graph_active = active
