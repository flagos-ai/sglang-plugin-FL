# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from functools import cached_property, partial
from importlib.util import find_spec
from inspect import signature, unwrap


def apply_inductor_bench_patch() -> None:
    """Adapt torch_musa's legacy Inductor benchmark loader to FlagTree."""
    legacy_name = "triton.backends.mtgpu.musa_testing"
    try:
        if find_spec(legacy_name) is not None:
            return
    except ModuleNotFoundError as exc:
        if exc.name not in {"triton", "triton.backends", "triton.backends.mtgpu"}:
            raise

    try:
        from torch_musa._inductor.utils import TritonBenchmarker, time_and_count
        from triton.testing import do_bench
    except ImportError as exc:
        if exc.name not in {"torch_musa._inductor.utils", "triton.testing", "triton"}:
            raise
        return

    original = vars(TritonBenchmarker).get("triton_do_bench")
    if not isinstance(original, cached_property):
        return
    implementation = unwrap(original.func)
    if (
        legacy_name not in implementation.__code__.co_names
        or "device_type" not in signature(do_bench).parameters
    ):
        return

    @cached_property
    @time_and_count
    def triton_do_bench(self):
        return partial(do_bench, device_type="musa")

    triton_do_bench.__set_name__(TritonBenchmarker, "triton_do_bench")
    TritonBenchmarker.triton_do_bench = triton_do_bench
