# SPDX-License-Identifier: Apache-2.0
"""Optional C588 backend for SGLang extend_attention_fwd (single sequence)."""

import ctypes as ct
import os
from contextvars import ContextVar
from functools import lru_cache, wraps
from pathlib import Path

import torch

_KWARGS = {
    "logit_cap": 0.0,
    "sliding_window_size": -1,
    "sinks": None,
    "window_kv_offsets": None,
    "xai_temperature_len": -1,
    "page_size": 1,
    "score_mod": None,
    "aux_tensors": None,
    "extend_seq_lens_cpu": [1024],
}


# SGLang 0.5.11 passes only these five options. Its Triton extend operator
# accepts token indices (page size 1) and has no score modifiers.
_LEGACY = {
    k: _KWARGS[k]
    for k in (
        "logit_cap",
        "sliding_window_size",
        "sinks",
        "window_kv_offsets",
        "xai_temperature_len",
    )
}


@lru_cache(maxsize=1)
def _load():
    try:
        lib = ct.CDLL(str(Path(__file__).resolve().with_name("libc588_mla.so")))
        launch = lib.c588_extend_mla
    except (OSError, AttributeError):
        return None
    launch.argtypes = [ct.c_void_p] * 9 + [ct.c_int] * 4 + [ct.c_float, ct.c_void_p]
    launch.restype = ct.c_int
    return launch


@lru_cache(maxsize=None)
def _c588(device):
    return "C588" in torch.cuda.get_device_name(device)


def eligible(a, kw, prefix):
    """prefix is from extend_prefix_lens_cpu, never inferred from capacity."""
    if type(prefix) is not int or not (1024 <= prefix <= 7168 and prefix % 1024 == 0):
        return False
    if len(a) != 16 or torch.is_grad_enabled():
        return False
    defaults = _KWARGS if len(kw) == len(_KWARGS) else _LEGACY
    if kw.keys() != defaults.keys():
        return False
    for k, default in defaults.items():
        value = kw[k]
        if k == "extend_seq_lens_cpu":
            if type(value) is not list or len(value) != 1 or type(value[0]) is not int:
                return False
        elif k == "logit_cap":
            if type(value) not in (int, float):
                return False
        elif type(value) is not type(default):
            return False
        if value != default:
            return False
    q, k, v, out, kb, vb, qo, kv, idx, mask, causal, mi, length, ks, vs, sm = a
    if (
        mask is not None
        or causal is not True
        or mi is not None
        or type(length) is not int
        or length != 1024
    ):
        return False
    if (
        type(sm) is not float
        or not 0.0 < sm <= 1.0
        or any(type(x) not in (int, float) or x != 1 for x in (ks, vs))
    ):
        return False
    if not all(isinstance(t, torch.Tensor) for t in a[:9]) or not q.is_cuda:
        return False
    if (
        q.shape != (1024, 8, 576)
        or k.shape != (1024, 1, 576)
        or v.shape != (1024, 1, 512)
        or out.shape != (1024, 8, 512)
    ):
        return False
    if (
        kb.ndim != 3
        or kb.shape[1:] != (1, 576)
        or vb.shape != (len(kb), 1, 512)
        or len(kb) < prefix
    ):
        return False
    if any(
        t.stride(-1) != 1 or not t.size(2) <= t.stride(0) < 2**31 or t.stride(0) % 4
        for t in (kb, vb)
    ):
        return False
    if (
        qo.shape != (2,)
        or kv.shape != (2,)
        or idx.shape != (prefix,)
        or idx.dtype not in (torch.int32, torch.int64)
    ):
        return False
    if idx.data_ptr() % idx.element_size() or not all(
        t.is_contiguous() for t in (q, k, v, out, idx)
    ):
        return False
    if not all(t.device == q.device for t in a[1:9]):
        return False
    if not all(t.dtype == torch.bfloat16 and t.data_ptr() % 8 == 0 for t in a[:6]):
        return False
    if (
        torch.cuda.current_device() != q.device.index
        or torch.cuda.is_current_stream_capturing()
    ):
        return False
    return _c588(q.device.index) and _load() is not None


def launch_checked(a):
    """Internal entry after eligibility. Caller owns the original KV index contract."""
    q, k, v, o, kb, vb, _, _, idx = a[:9]
    n = idx.numel()
    length = n + 1024
    scratch = q.new_empty(8192 * 576 + length * 1088)
    scores = q.new_empty((length, 8192), dtype=torch.float32)
    stream = torch.cuda.current_stream().cuda_stream
    code = _load()(
        q.data_ptr(),
        k.data_ptr(),
        v.data_ptr(),
        kb.data_ptr(),
        vb.data_ptr(),
        idx.data_ptr(),
        o.data_ptr(),
        scratch.data_ptr(),
        scores.data_ptr(),
        n,
        kb.stride(0),
        vb.stride(0),
        idx.element_size(),
        a[15],
        stream,
    )
    if code:
        raise RuntimeError(f"C588 MLA failed with status {code}")
    return o


def dispatch(original, a, kw, prefix):
    if not eligible(a, kw, prefix):
        return original(*a, **kw)
    launch_checked(a)
    return None


def install(backend):
    """Bind the host prefix to this forward only, even on exceptions or reentry."""
    if os.environ.get("SGLANG_FL_METAX_C588_MLA") != "1":
        return
    original = getattr(backend, "extend_attention_fwd", None)
    forward = getattr(backend, "forward_extend", None)
    if getattr(backend, "page_size", 1) != 1:
        return
    if not callable(original) or not callable(forward) or _load() is None:
        return
    if getattr(original, "_c588_installed", False):
        return
    prefix = ContextVar("c588_mla_prefix", default=None)

    @wraps(forward)
    def scoped(*args, **kwargs):
        # Bound signature: q, k, v, layer, forward_batch, ...
        batch = args[4] if len(args) > 4 else kwargs.get("forward_batch")
        seq = getattr(batch, "extend_prefix_lens_cpu", None)
        value = seq[0] if isinstance(seq, (tuple, list)) and len(seq) == 1 else None
        token = prefix.set(value)
        try:
            return forward(*args, **kwargs)
        finally:
            prefix.reset(token)

    @wraps(original)
    def extended(*args, **kwargs):
        return dispatch(original, args, kwargs, prefix.get())

    extended._c588_installed = True
    backend.extend_attention_fwd = extended
    backend.forward_extend = scoped
