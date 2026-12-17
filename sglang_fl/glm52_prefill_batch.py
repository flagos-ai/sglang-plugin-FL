"""Route the two large GLM-5.2 MLA BF16 bmm shapes."""

import logging
import os

import torch


LOGGER = logging.getLogger(__name__)
ROUTES = ("bmm-native", "bmm-tiled")
HITS = set()


def supports_bmm(a, b):
    return (
        a.device.type == "musa"
        and a.device == b.device
        and a.dtype == b.dtype == torch.bfloat16
        and a.ndim == b.ndim == 3
        and a.shape[0] == b.shape[0] == 64
        and a.shape[1] == 2048
        and a.shape[2] == b.shape[1]
        and (b.shape[1], b.shape[2]) in ((192, 512), (512, 256))
        and a.stride(2) == 1
        and (b.stride(1) == 1 or b.stride(2) == 1)
    )


def tiled_bmm(a, b):
    from flaggems_sglang.ops.glm52_prefill_bmm import glm52_prefill_bmm

    return glm52_prefill_bmm(a, b)


def register_bmm(library, whitelist):
    selected = os.environ.get("SGLANG_FL_GLM52_PREFILL_UPDATES", "")
    if not selected:
        return whitelist
    if selected not in ROUTES or "bmm" not in whitelist:
        raise ValueError("GLM-5.2 prefill bmm requires a known route and bmm in the whitelist")

    from flag_gems import bmm as existing_flaggems_bmm

    # The caller already verifies MUSA. Match the other GLM-5.2 ATen adapters.
    key = "PrivateUse1"
    native = torch.library.get_kernel("aten::bmm", key)
    if selected == "bmm-native":
        run = native.call_boxed
    else:
        def run(keys, a, b):
            return tiled_bmm(a, b)

    def dispatch(keys, a, b):
        if not supports_bmm(a, b):
            return existing_flaggems_bmm(a, b)
        if selected not in HITS:
            HITS.add(selected)
            LOGGER.warning("GLM-5.2 prefill route enabled: %s", selected)
        if torch.autograd._profiler_enabled():
            with torch.profiler.record_function("glm52_prefill::" + selected):
                return run(keys, a, b)
        return run(keys, a, b)

    library.impl("bmm", dispatch, key, with_keyset=True)
    return [name for name in whitelist if name != "bmm"]
