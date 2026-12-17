"""Exact ATen overloads for the Unlimited-OCR F2 profile."""

from dataclasses import dataclass


GROUP_ENV = "SGLANG_FL_OCR_ATEN_GROUPS"
DIAGNOSTIC_ENV = "SGLANG_FL_OCR_ATEN_DIAGNOSTIC"
GROUPS = ("vision", "sampling", "gemm", "index_kv")

F1_TO_NATIVE = {
    "OP022": ("true_divide",),
    "OP034": ("mean", "mean_dim"),
    "OP040": ("pow_tensor_scalar",),
}
F1_REMOVED_IMPLEMENTATIONS = frozenset(name for names in F1_TO_NATIVE.values() for name in names)


@dataclass(frozen=True)
class Route:
    operator_id: str
    group: str
    schema: str
    implementation: str


ROUTES = {route.schema: route for route in (
    Route("OP007", "vision", "_upsample_bicubic2d_aa", "_upsample_bicubic2d_aa"),
    Route("OP008", "vision", "add.Tensor", "add"),
    Route("OP009", "vision", "add_.Tensor", "add_"),
    Route("OP027", "vision", "gelu", "gelu"),
    Route("OP037", "vision", "mul.Tensor", "mul"),
    Route("OP042", "vision", "sigmoid", "sigmoid"),
    Route("OP044", "vision", "sub.Tensor", "sub"),
    Route("OP046", "vision", "upsample_linear1d", "upsample_linear1d"),
    Route("OP013", "sampling", "argmax", "argmax"),
    Route("OP026", "sampling", "ge.Tensor", "ge"),
    Route("OP026", "sampling", "ge.Scalar", "ge_scalar"),
    Route("OP031", "sampling", "lt.Tensor", "lt"),
    Route("OP031", "sampling", "lt.Scalar", "lt_scalar"),
    Route("OP032", "sampling", "masked_fill_.Scalar", "masked_fill_"),
    Route("OP047", "sampling", "where.self", "where_self"),
    Route("OP010", "gemm", "addmm", "addmm"),
    Route("OP015", "gemm", "bmm", "bmm"),
    Route("OP036", "gemm", "mm", "mm"),
    Route("OP004", "index_kv", "_index_put_impl_", "_index_put_impl_"),
    Route("OP028", "index_kv", "index.Tensor", "index"),
    Route("OP029", "index_kv", "index_copy_", "index_copy_"),
    Route("OP030", "index_kv", "index_select", "index_select"),
)}

# Tensor metadata alone cannot guarantee write indices are valid and distinct.
CALLSITE_REQUIRED = frozenset({"_index_put_impl_", "index_copy_"})


@dataclass(frozen=True)
class Case:
    name: str
    schema: str
    mode: str
    args: list


def tensor(dtype, shape, stride):
    return {"dtype": dtype, "shape": shape, "stride": stride}


def selected_groups(value):
    if value == "all":
        return GROUPS
    enabled = frozenset(part.strip() for part in value.split(",") if part.strip())
    unknown = enabled.difference(GROUPS)
    if unknown:
        raise ValueError(f"Unknown OCR ATen groups: {', '.join(sorted(unknown))}")
    return tuple(group for group in GROUPS if group in enabled)


def selected_cases(groups):
    from .f2_cases import F2_CASES

    selected = {}
    for case in F2_CASES:
        if ROUTES[case.schema].group in groups:
            selected.setdefault(case.schema, []).append(case)
    # The base F2 profile includes the separately guarded visual add.
    selected.setdefault("add.Tensor", [])
    return selected
