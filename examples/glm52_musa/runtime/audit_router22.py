"""Measure the complete two-kernel router projection in captured Decode steps."""

from collections import Counter, defaultdict
from statistics import median


def router_graphs(events, kernels):
    graphs = {event.get("args", {}).get("correlation") for event in events
              if event.get("ph") == "X" and event.get("name") in ("musaGraphLaunch", "muGraphLaunch")}
    graphs.discard(None)
    streams = defaultdict(list)
    kernel_roles = {
        "glm52_router_mm_tme": "product",
        "glm52_router_mm_reduce": "reduce",
        "_glm52_fused_gate": "gate",
    }
    for kernel in kernels:
        args = kernel["args"]
        correlation = args.get("correlation")
        if correlation not in graphs:
            continue
        for symbol, role in kernel_roles.items():
            if symbol in kernel["name"]:
                streams[correlation, args.get("stream", kernel["tid"])].append(
                    (kernel["ts"], role, kernel["dur"])
                )

    totals = Counter()
    pairs = Counter()
    graph_us = defaultdict(float)
    for (correlation, _), calls in streams.items():
        calls.sort()
        totals.update(role for _, role, _ in calls)
        graph_us[correlation] += sum(duration for _, role, duration in calls if role != "gate")
        for left, right, gate in zip(calls, calls[1:], calls[2:]):
            if (left[1], right[1], gate[1]) == ("product", "reduce", "gate"):
                pairs[correlation] += 1

    return {"graphs": len(graphs), "graphs_with_router": len(pairs), "matched_projections": sum(pairs.values()),
            "kernel_calls": dict(totals), "median_graph_ms": median(graph_us.values()) / 1000 if graph_us else None}
