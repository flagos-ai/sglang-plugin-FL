"""Resolve a route before executing either the FlagGems or TorchMUSA kernel."""

from contextvars import ContextVar
from functools import partial
from hashlib import sha256
from inspect import getsourcefile
import logging
import os
from pathlib import Path

import torch

from .policy import (
    CALLSITE_REQUIRED, DIAGNOSTIC_ENV, F1_REMOVED_IMPLEMENTATIONS,
    GROUP_ENV, ROUTES,
    selected_cases, selected_groups,
)


LOG = logging.getLogger(__name__)
KEY = "PrivateUse1"
_library = None
_inside_candidate = ContextVar("sglang_fl_ocr_inside_candidate", default=False)


def matches_visual_outer_add(left, right, alpha):
    return (
        isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor)
        and left.device.type == "musa" and right.device == left.device
        and left.dtype == right.dtype == torch.bfloat16
        and left.ndim == right.ndim == 5
        and type(alpha) in (int, float) and alpha == 1
        and left.shape[1:] == (12, 196, 14, 1)
        and right.shape[1:] == (12, 196, 1, 14)
        and left.size(0) == right.size(0)
        and left.is_contiguous() and right.is_contiguous()
        and 0 < left.numel() * right.size(4) <= 2**31 - 1024
    )


def compile_argument(example):
    if isinstance(example, dict):
        if set(example) not in ({"dtype", "shape", "stride"}, {"dtype", "shape", "stride", "device"}):
            raise ValueError("Tensor case arguments require dtype, shape and stride")
        dtype = getattr(torch, example["dtype"], None)
        shape, stride = tuple(example["shape"]), tuple(example["stride"])
        on_cpu = example.get("device") == "cpu"
        if "device" in example and not on_cpu:
            raise ValueError("An explicit tensor device must be cpu")
        if not isinstance(dtype, torch.dtype) or len(shape) != len(stride) or any(
            type(n) is not int or n < 0 for n in (*shape, *stride)
        ):
            raise ValueError(f"Invalid tensor metadata in case: {example}")

        def match_tensor(value, device):
            return (isinstance(value, torch.Tensor)
                    and (value.device.type == "cpu" if on_cpu else value.device == device)
                    and value.dtype == dtype and value.shape == shape and value.stride() == stride)

        return match_tensor
    if isinstance(example, list):
        checks = tuple(map(compile_argument, example))

        def match_sequence(value, device):
            return (isinstance(value, (tuple, list)) and len(value) == len(checks)
                    and all(check(item, device) for check, item in zip(checks, value)))

        return match_sequence

    return lambda value, _: type(value) is type(example) and value == example


def arguments_of(schema):
    name, _, overload = schema.partition(".")
    packet = getattr(torch.ops.aten, name)
    return tuple(getattr(packet, overload or "default")._schema.arguments)


def bind(arguments, args, kwargs):
    return (*args, *(kwargs.get(arg.name, arg.default_value) for arg in arguments[len(args):]))


def signature(value):
    if isinstance(value, torch.Tensor):
        return str(value.dtype), list(value.shape), list(value.stride()), value.device.type
    if isinstance(value, (tuple, list)):
        return [signature(item) for item in value]
    return value


def generic_allowed(schema, values):
    target = values[0]
    if schema in ("add.Tensor", "add_.Tensor"):
        other = values[1]
        if not isinstance(other, torch.Tensor):
            return (schema == "add_.Tensor" and type(other) is int
                    and target.dtype == torch.int64 and target.is_contiguous())
        if target.ndim == 5 or (target.ndim == other.ndim == 4 and target.stride() != other.stride()):
            return False
    if schema == "where.self" and any(
        isinstance(value, torch.Tensor) and value.ndim and value.size(-1) == 129280 for value in values
    ):
        return False
    if schema == "mul.Tensor" and tuple(target.shape) == (16, 101, 4096):
        return False
    if schema == "sub.Tensor" and target.dtype.is_floating_point:
        # Keep the regressed floating-point Prefill path on TorchMUSA.
        return False
    if schema == "index_select" and (target.ndim != 2 or values[1] not in (0, -2)):
        # The N10 prefix packer selects from rank-1 locations and rank-4 K/V pages.
        return False
    if schema == "index.Tensor" and any(
        index is not None and (index.dtype not in (torch.int32, torch.int64) or not index.is_contiguous())
        for index in values[1]
    ):
        return False
    if schema in ("add_.Tensor", "masked_fill_.Scalar"):
        return target.is_contiguous() and not torch._C._is_alias_of(target, values[1])
    if schema in CALLSITE_REQUIRED:
        from .kv_sites import verified_write

        return verified_write(schema, values)
    return True


def make_dispatch(schema, cases, original, gems, outer_add, is_capturing, diagnostic=False):
    arguments = arguments_of(schema)
    positional = sum(not arg.kwarg_only for arg in arguments)
    native_binary = {
        "add.Tensor": torch.add,
        "add_.Tensor": torch.add,
        "mul.Tensor": torch.mul,
        "sub.Tensor": torch.sub,
    }.get(schema)
    checks = []
    for case in cases:
        if len(case.args) != len(arguments):
            raise ValueError(f"{schema} expects {len(arguments)} case arguments for {case.name}")
        checks.append((case, tuple(map(compile_argument, case.args))))
    seen = set()
    misses = set()

    def run_candidate(label, implementation, values):
        token = _inside_candidate.set(True)
        try:
            result = implementation(*values[:positional], **{
                arg.name: value for arg, value in zip(arguments[positional:], values[positional:])
            })
            if diagnostic and label not in seen:
                seen.add(label)
                LOG.info("OCR F2 ATen %s hit %s", schema, label)
                if implementation.__module__ == (
                    "flaggems_sglang.runtime.backend._mthreads.ops.unlimited_ocr"
                ):
                    LOG.info("FlagGems MUSA OCR specialization hit %s", schema)
            return result
        finally:
            _inside_candidate.reset(token)

    def select(keys, *args, **kwargs):
        values = bind(arguments, args, kwargs)
        target = values[0]
        if not _inside_candidate.get():
            if isinstance(target, torch.Tensor) and target.device.type == "musa":
                if outer_add and matches_visual_outer_add(*values) and not is_capturing():
                    return run_candidate("visual_outer_add", outer_add, values)
                if checks and generic_allowed(schema, values):
                    for case, predicates in checks:
                        if all(check(value, target.device) for check, value in zip(predicates, values)):
                            if is_capturing() == (case.mode == "capture"):
                                return run_candidate(case.name, gems, values)
                if diagnostic and checks and len(misses) < 6:
                    detail = repr([signature(value) for value in values])
                    if detail not in misses:
                        misses.add(detail)
                        LOG.info("OCR F2 ATen %s fallback %s", schema, detail)
        if native_binary and isinstance(target, torch.Tensor) and isinstance(values[1], (bool, int, float, complex)):
            # TorchMUSA may enter a Tensor overload with a Python number. The
            # independent out overload keeps native promotion and avoids recursion.
            scalar = values[1]
            out = target if schema == "add_.Tensor" else torch.empty(
                0, dtype=torch.result_type(target, scalar), device=target.device,
            )
            if native_binary is torch.mul:
                return native_binary(target, scalar, out=out)
            return native_binary(target, scalar, alpha=values[2], out=out)
        return original.call_boxed(keys, *args, **kwargs)

    return select


def flaggems_sglang_specializations(routes, diagnostic):
    import flaggems_sglang

    provider_module = "flaggems_sglang.runtime.backend._mthreads.ops.unlimited_ocr"
    names = {
        "add.Tensor": "ocr_visual_outer_add",
        "_upsample_bicubic2d_aa": "ocr_clip_bicubic",
        "argmax": "ocr_prefill_argmax",
    }
    implementations = {}
    for schema, name in names.items():
        if schema not in routes:
            continue
        function = flaggems_sglang.get_op(name)
        if function is None or function.__module__ != provider_module:
            raise RuntimeError(f"FlagGems-sglang MUSA provider is missing for {schema}")
        if diagnostic:
            source = Path(getsourcefile(function))
            digest = sha256(source.read_bytes()).hexdigest()
            LOG.info("FlagGems-sglang OCR registry %s %s %s", schema, function.__module__, digest)
        implementations[schema] = function
    return implementations


def install_dispatchers(library, routes, gems_module, specializations, is_capturing, diagnostic):
    # Save every original before overriding any PrivateUse1 entry.
    originals = {schema: torch.library.get_kernel(f"aten::{schema}", KEY) for schema in routes}
    adapters = {
        schema: make_dispatch(
            schema, cases, originals[schema],
            (specializations.get(schema) or getattr(gems_module, ROUTES[schema].implementation)) if cases else None,
            specializations.get("add.Tensor") if schema == "add.Tensor" else None, is_capturing, diagnostic,
        )
        for schema, cases in routes.items()
    }
    for schema, adapter in adapters.items():
        library.impl(schema, adapter, KEY, with_keyset=True)


def register():
    global _library
    if _library is not None:
        return
    groups = selected_groups(os.getenv(GROUP_ENV, ""))
    routes = selected_cases(groups)
    direct = set(filter(None, os.getenv("SGLANG_FL_FLAGOS_WHITELIST", "").split(",")))
    if not direct or direct & F1_REMOVED_IMPLEMENTATIONS:
        raise ValueError("OCR F2 requires its reduced F1 FlagGems whitelist")
    if direct & {ROUTES[schema].implementation for schema in routes}:
        raise ValueError("OCR F2 guarded overloads also appear in the direct FlagGems whitelist")
    if routes:
        import flag_gems
        from torch_musa.musa_graph import is_current_stream_capturing

        diagnostic = os.getenv(DIAGNOSTIC_ENV) == "1"
        specializations = flaggems_sglang_specializations(routes, diagnostic)
        library = torch.library.Library("aten", "IMPL")
        try:
            install_dispatchers(library, routes, flag_gems, specializations,
                                is_current_stream_capturing, diagnostic)
            if routes.keys() & CALLSITE_REQUIRED:
                from .kv_sites import register_hooks

                register_hooks(routes.keys() & CALLSITE_REQUIRED)
        except Exception:
            library._destroy()
            raise
        _library = library
    LOG.info("OCR F2 ATen groups=%s guarded_overloads=%s", groups, tuple(routes))
