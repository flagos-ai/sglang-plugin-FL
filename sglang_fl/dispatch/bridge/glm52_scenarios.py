"""Opt-in routes for the GLM-5.2 scenario trial, registered by sglang-plugin-FL."""

import logging

import torch

from .glm52_remaining_adapters import (
    COPY_SHAPES, copy_from, foreach_copy_, fused_swiglu,
    supports_copy_from, supports_foreach_copy, supports_fused_swiglu,
)
from .glm52_scenario_adapters import (
    lm_head_mm, page_table_index, register_guarded, scheduler_nonzero,
    supports_page_table_index, supports_scheduler_nonzero, tensor_layout,
)


LOGGER = logging.getLogger(__name__)


def integer_foreach(self, src, non_blocking=False):
    return bool(self) and self[0].dtype != torch.bfloat16 and supports_foreach_copy(
        self, src, non_blocking
    )


def mm_route():
    from torch_musa.musa_graph import is_current_stream_capturing

    from flaggems_sglang.ops.glm52_router_mm import glm52_router_mm

    implementation = lm_head_mm("generic")
    warmed = set()

    def supports(self, mat2):
        if not (
            self.device.type == "musa" and self.device == mat2.device
            and self.dtype == mat2.dtype == torch.bfloat16
            and self.ndim == 2 and self.shape[0] in (8, 16, 24, 32)
            and self.shape[1] == 6144 and self.stride() == (6144, 1)
            and mat2.stride() == (1, 6144)
            and self.storage_offset() == mat2.storage_offset() == 0
        ):
            return False
        router_shape = self.shape[0] == 32 and mat2.shape == (6144, 256)
        if not router_shape and mat2.shape != (6144, 154880):
            return False
        return not is_current_stream_capturing() or (
            tensor_layout(self), tensor_layout(mat2)
        ) in warmed

    def run(self, mat2):
        if mat2.shape[1] == 256:
            result = glm52_router_mm(self, mat2)
        else:
            result = implementation(self, mat2)
        layout = tensor_layout(self), tensor_layout(mat2)
        if layout not in warmed:
            warmed.add(layout)
            if mat2.shape[1] == 256:
                LOGGER.info("GLM-5.2 warmed MoE router mm for BF16 [32,6144] x [6144,256]")
        return result

    return "mm", supports, run


def traced(name, implementation):
    def run(*args, **kwargs):
        if torch.autograd._profiler_enabled():
            with torch.profiler.record_function("glm52_scenario::" + name):
                return implementation(*args, **kwargs)
        return implementation(*args, **kwargs)

    return run


_copy_pp_buffer = traced("copy_from", copy_from)


def clone_pp_proxy(tensor):
    if (
        tensor.device.type == "musa" and tensor.dtype == torch.bfloat16
        and tensor.ndim == 2 and tuple(tensor.shape) in COPY_SHAPES
    ):
        target = torch.empty_like(tensor)
        if supports_copy_from(tensor, target):
            return _copy_pp_buffer(tensor, target)
    return tensor.clone()


def register_scenarios(library, names):
    # _copy_from is enabled at the PP clone call site. A dispatcher-wide Python
    # callback receives wrapped MUSA scalars during model initialization.
    names = [name for name in names if name != "copy_from"]
    routes = {
        "foreach_copy": ("_foreach_copy_", supports_foreach_copy, foreach_copy_),
        "foreach_copy_int": ("_foreach_copy_", integer_foreach, foreach_copy_),
        "fused_swiglu": ("_fused_swiglu_forward", supports_fused_swiglu, fused_swiglu),
        "index": ("index.Tensor", supports_page_table_index, page_table_index),
        "nonzero": ("nonzero", supports_scheduler_nonzero, scheduler_nonzero),
    }
    if "mm" in names:
        routes["mm"] = mm_route()
    schemas = [routes[name][0] for name in names]
    if len(set(schemas)) != len(schemas):
        raise ValueError("Choose one trial implementation per ATen schema")
    for name in names:
        schema, supported, implementation = routes[name]
        register_guarded(library, "PrivateUse1", schema, supported, traced(name, implementation))
        LOGGER.info("GLM-5.2 scenario enabled name=%s schema=aten::%s", name, schema)
