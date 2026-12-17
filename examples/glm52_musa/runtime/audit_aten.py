"""Associate sampled MUSA launches with this run's FlagTree binaries and ATen scopes."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import re


# Allow variants of the observed kernel names. The binary match is required
# separately, so an unrelated native kernel sharing part of a name does not count.
ROUTES = {
    1: ("_copy_from", "_copy_kernel"), 2: ("_foreach_copy_", "_foreach_copy_kernel"),
    3: ("_fused_rms_norm", "rms_norm_kernel", "rms_norm_loop_kernel"),
    4: ("_index_put_impl_", "_index_put_jit_function"),
    5: ("add", "add_func_kernel"), 6: ("add_", "add_func_kernel"),
    7: ("arange", "arange_kernel", "arange_start_kernel"),
    8: ("bitwise_and", "bitwise_and_func"), 9: ("bitwise_not", "bitwise_not_func"),
    10: ("bmm", "glm52_prefill_bmm_kernel", "bmm_kernel"),
    11: ("cat", "cat_copy_func"), 12: ("clamp", "clamp_func"),
    13: ("cumsum", "reduce_then_scan_root_scan_kernel", "cumsum_kernel"),
    14: ("eq", "eq_func"), 15: ("fill_", "fill_scalar_func", "fill_tensor_func"),
    16: ("floor_divide", "floor_div_func"), 17: ("ge", "ge_func"), 18: ("gt", "gt_func"),
    19: ("index", "_index_jit_function", "glm52_page_index_kernel"), 20: ("index_add_", "index_add_kernel"),
    21: ("lt", "lt_func"), 22: ("mm", "mm_kernel_general", "persistent_mm_kernel",
         "glm52_router_mm_tme", "glm52_router_mm_reduce"),
    23: ("mul", "mul_func"), 24: ("native_layer_norm", "layer_norm_persistent_kernel"),
    25: ("ne", "ne_func"), 26: ("nonzero", "nonzero_kernel"),
    27: ("scatter_", "_scatter_jit_function"), 28: ("sub", "sub_func"),
    29: ("where", "where_inner_kernel", "where_func"),
    39: ("max", "max_kernel_1", "max_kernel_2", "max_dim_kernel"),
    40: ("min", "min_kernel_1", "min_kernel_2", "min_dim_kernel"), 41: ("zero_", "zeros_kernel"),
    52: ("masked_fill_", "masked_fill_kernel"), 56: ("index_select", "index_select_dim0_1d_kernel", "index_select_kernel"),
    80: ("_fused_swiglu_forward", "silu_and_mul_kernel"),
}
FOCUSED = {1, 2, 3, 10, 19, 22, 24, 26, 40, 80}
IDENTIFIER = re.compile(r"[a-zA-Z_]\w*")
ATEN_IDS = {f"aten::{name}": key for key, (name, *_) in ROUTES.items()}


def inspect(trace, cache, events=None):
    if events is None:
        with gzip.open(trace, "rt", encoding="utf-8") as stream:
            events = json.load(stream)["traceEvents"]
    binaries = {p.stem for p in cache.rglob("*.mubin")}
    identifiers = {name: {key for key, (_, *prefixes) in ROUTES.items() if name.startswith(tuple(prefixes))}
                   for name in binaries}
    markers = Counter()
    kernels = []
    launches = defaultdict(list)
    scopes = defaultdict(list)
    for event in events:
        if event.get("ph") != "X":
            continue
        name = event.get("name", "")
        if event.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset"):
            kernels.append(event)
            continue
        group = (event.get("pid"), event.get("tid"))
        schema_id = ATEN_IDS.get(name.split(".", 1)[0])
        if schema_id is not None and event.get("cat") == "cpu_op":
            scopes[group].append((event["ts"], event["ts"] + event.get("dur", 0), schema_id))
        if name.startswith(("glm52_scenario::", "glm52_prefill::")):
            markers[name] += 1
        corr = event.get("args", {}).get("correlation")
        if corr and ("launch" in name.lower() or "memcpy" in name.lower() or "memset" in name.lower()):
            launches[group].append((event["ts"], corr, name))

    correlated = {}
    graph_correlations = set()
    for group, calls in launches.items():
        intervals = sorted(scopes[group], key=lambda scope: (scope[0], -scope[1]))
        starts = [span[0] for span in intervals]
        for timestamp, corr, function in calls:
            if "graphlaunch" in function.lower():
                graph_correlations.add(corr)
            index = bisect_right(starts, timestamp) - 1
            while index >= 0:
                start, end, key = intervals[index]
                if start <= timestamp <= end:
                    correlated[corr] = key
                    break
                if timestamp - start > 100000:
                    break
                index -= 1

    evidence = {key: {"binary_events": Counter(), "direct_binary_events": Counter(), "graph_binary_events": Counter(),
                      "direct_unmatched_launches": Counter()} for key in ROUTES}
    prefill = Counter()
    for event in kernels:
        name = event["name"]
        matched = binaries.intersection(IDENTIFIER.findall(name))
        hits = set().union(*(identifiers[match] for match in matched))
        corr = event.get("args", {}).get("correlation")
        schema_id = correlated.get(corr)
        for key in hits:
            if schema_id in hits and key != schema_id:
                continue
            evidence[key]["binary_events"][name] += 1
            if schema_id == key:
                evidence[key]["direct_binary_events"][name] += 1
            if corr in graph_correlations:
                evidence[key]["graph_binary_events"][name] += 1
        if schema_id in FOCUSED and not matched:
            evidence[schema_id]["direct_unmatched_launches"][name] += 1
        if "glm52_prefill_bmm_kernel" in matched:
            prefill[name] += 1
    for item in evidence.values():
        for metric, counts in item.items():
            item[metric] = {"count": sum(counts.values()), "names": dict(counts.most_common(12))}
    return {"trace": trace.name, "binaries": len(binaries), "graph_launches": len(graph_correlations),
            "markers": markers, "prefill_bmm": prefill, "aten": evidence}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    print(json.dumps(inspect(args.trace, args.cache), indent=2))
