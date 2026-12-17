"""Verify the 70 baseline IDs from observed FlagTree kernels and FlagCX calls."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import re

from audit_router22 import router_graphs
from audit_aten import IDENTIFIER, ROUTES, inspect


CUSTOM = {
    32: "_round_robin_q_lengths", 33: "glm52_per_token_group_quant_fp8_musa_v2",
    35: "_scatter_values", 36: "_write_request_slots", 44: "fused_add_rms_norm_kernel",
    45: "_glm52_ep_gather", 46: "_prepare", 47: "_glm52_ep_scatter_rows",
    48: "_cp_gather_indexer_quant_cache_kernel", 49: "_glm52_prefill_group_quant",
    50: "_store_indexer_k_scale_words", 51: "_glm52_masked_swiglu_quant",
    53: "_quantize_indexer_rows", 54: "_decode_slots", 55: "_extend_slots",
    57: "_position", 75: "_fht_kernel_1d", 77: "_paged_mqa_logits_metadata_kernel",
    78: "_sparse_mla_scheduler", 79: "_glm52_fused_gate",
}
DEEPEP = {
    58: ("glm52_ll_reset_buffer_kernel", "deep_ep::internode_ll::clean_low_latency_buffer<"),
    64: ("glm52_ace_route_bitmap_kernel", "fused_unique_routing_kernel_bitpacked"),
    65: ("glm52_ace_rowmap_pass1_kernel", "make_row_id_map_pass1_kernel"),
    66: ("glm52_ace_rowmap_pass2_kernel", "make_row_id_map_pass2_kernel"),
    67: ("glm52_ace_fp8_permute_kernel", "moe_permute_fp8_fused_kernel_tme"),
    68: ("glm52_ace_unpermute_sum_kernel", "moe_unpermute_mask_kernel_tme"),
    69: ("glm52_ace_workspace_scan_add_block_prefix_kernel", "workspace_scan_add_block_prefix<"),
    70: ("glm52_ace_workspace_scan_block_sums_kernel", "workspace_scan_block_sums<"),
    71: ("glm52_ace_workspace_scan_single_block_kernel", "workspace_scan_single_block<"),
    72: ("glm52_ace_layout_counts_kernel", "deep_ep::layout::get_dispatch_layout<"),
}
COLLECTIVES = {"AllGather": 83, "AllReduce": 84, "Recv": 85, "Send": 86}
EXPECTED = set(ROUTES) | set(CUSTOM) | {38} | set(DEEPEP) | set(COLLECTIVES.values())


def kernels_from(events):
    return [e for e in events if e.get("ph") == "X" and e.get("cat") == "kernel"]


def decode_pairs(events, kernels, entry):
    graphs = {e.get("args", {}).get("correlation") for e in events
              if e.get("ph") == "X" and e.get("name") in ("musaGraphLaunch", "muGraphLaunch")}
    graphs.discard(None)
    streams = defaultdict(list)
    for e in kernels:
        args = e.get("args", {})
        corr = args.get("correlation")
        if corr not in graphs:
            continue
        name = e["name"]
        stream = (corr, args.get("stream", e.get("tid")))
        if entry in name:
            streams[stream].append((e["ts"], "gemm"))
        elif CUSTOM[51] in name:
            streams[stream].append((e["ts"], "quant"))
    pairs = 0
    for calls in streams.values():
        kinds = [kind for _, kind in sorted(calls)]
        pairs += sum((a, b, c) == ("gemm", "quant", "gemm")
                     for a, b, c in zip(kinds, kinds[1:], kinds[2:]))
    return pairs


def cleanup_barrier_pairs(kernels):
    streams = defaultdict(list)
    clear = DEEPEP[58][0]
    for e in kernels:
        if "barrier_on_stream" in e["name"] or clear in e["name"]:
            streams[e["tid"]].append((e["ts"], e["name"]))
    pairs = 0
    for value in streams.values():
        names = [name for _, name in sorted(value)]
        for before, middle, after in zip(names, names[1:], names[2:]):
            if "barrier_on_stream" in before and clear in middle and "barrier_on_stream" in after:
                pairs += 1
    return pairs


def stage(run, pp, projections):
    device_records = json.loads((run / "flagtree-runtime.json").read_text())
    assert device_records["rank"] == pp and device_records["device_count"] == 8
    assert device_records["triton"] == "3.6.0" and "arch=31" in device_records["target"]
    jit = {path.stem for path in (run / "triton-cache").rglob("*.mubin")}
    gate, down = (projections / name / "manifest.json" for name in ("masked_gate", "masked_down"))
    entry = json.loads(gate.read_text())["entry"]
    if entry != json.loads(down.read_text())["entry"]:
        raise RuntimeError("Unexpected differences between the two locked GEMM entry names")

    covered = set()
    reports = {}
    for rank in range(8):
        path, = (run / "trace").glob(f"*TP-{rank}-PP-{pp}-EP-{rank}.trace.json.gz")
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            events = json.load(stream)["traceEvents"]
        kernels = kernels_from(events)
        names = Counter(e["name"] for e in kernels)
        deep = {op: {"flagtree": sum(count for name, count in names.items() if candidate in name),
                     "native": sum(count for name, count in names.items() if native in name)}
                for op, (candidate, native) in DEEPEP.items()}
        pairs = cleanup_barrier_pairs(kernels)
        zeros = sum(count for name, count in names.items() if "glm52_ace_layout_clear_counts_kernel" in name)
        reports[rank] = {"deepep": deep, "reset_barrier_pairs": pairs, "layout_zero": zeros}
        reports[rank]["router22"] = router_graphs(events, kernels)
        if pairs != deep[58]["flagtree"] or zeros != deep[72]["flagtree"]:
            raise RuntimeError(f"PP{pp} TP{rank} did not execute the complete #58/#72 sequence")
        if rank == 0:
            atens = inspect(path, run / "triton-cache", events)
            reports[rank]["aten"] = atens
            covered.update(op for op, counts in atens["aten"].items() if counts["binary_events"]["count"])
            custom = {op: sum(count for name, count in names.items()
                              if any(k.startswith(symbol) for k in jit.intersection(IDENTIFIER.findall(name))))
                      for op, symbol in CUSTOM.items()}
            reports[rank]["custom"] = custom
            covered.update(op for op, count in custom.items() if count)
            gemm_pairs = decode_pairs(events, kernels, entry)
            native = sum(count for name, count in names.items() if "e4m3e4m3bf16bf16ssgemm_gm4_" in name)
            reports[rank]["decode_grouped_gemm"] = {"pairs": gemm_pairs, "native": native}
            if gemm_pairs and not native:
                covered.add(38)
        del events, kernels

    covered.update(op for op in DEEPEP if all(report["deepep"][op]["flagtree"] > 0
                                              and report["deepep"][op]["native"] == 0
                                              for report in reports.values()))
    return {"pp": pp, "covered": sorted(covered), "ranks": reports}


def merge(pp0, pp1, logs):
    left, right = set(pp0["covered"]), set(pp1["covered"])
    paired = set(DEEPEP) | {38}
    covered = ((left | right) - paired) | (left & right & paired)
    operations = defaultdict(set)
    for text in logs:
        for rank, op in re.findall(r"GLM52_FLAGCX_CALL rank=(\d+) op=(AllGather|AllReduce) count=", text):
            operations[op].add(int(rank))
        for rank, op in re.findall(r"GLM52_FLAGCX_SINGLE_PP_CALL rank=(\d+) pair=\(0, 8\) op=(Recv|Send) count=", text):
            operations[op].add(int(rank))
    for op, number in COLLECTIVES.items():
        ranks = set(range(8)) if op in ("AllGather", "AllReduce") else {0, 8}
        if ranks <= operations[op]:
            covered.add(number)
    return {"covered": sorted(covered), "expected": sorted(EXPECTED), "total": 86,
            "missing": sorted(EXPECTED - covered), "flagcx_formal_ranks": {op: sorted(v) for op, v in operations.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    capture = commands.add_parser("stage")
    capture.add_argument("run", type=Path)
    capture.add_argument("pp", type=int, choices=(0, 1))
    capture.add_argument("projections", type=Path)
    capture.add_argument("output", type=Path)
    final = commands.add_parser("merge")
    final.add_argument("pp0", type=Path)
    final.add_argument("pp1", type=Path)
    final.add_argument("log0", type=Path)
    final.add_argument("log1", type=Path)
    final.add_argument("output", type=Path)
    final.add_argument("--without-router-mm", action="store_true", help="Expect 69 IDs when the trace lacks the batch-32 router")
    args = parser.parse_args()
    if args.mode == "merge" and args.without_router_mm:
        EXPECTED.remove(22)
    if args.mode == "stage":
        result = stage(args.run, args.pp, args.projections)
    else:
        result = merge(json.loads(args.pp0.read_text()), json.loads(args.pp1.read_text()),
                       (args.log0.read_text(), args.log1.read_text()))
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    covered = result["covered"]
    print(f"GLM52_REPRO70_AUDIT {len(covered)} {covered}", flush=True)
    if args.mode == "merge" and set(covered) != EXPECTED:
        raise SystemExit(f"The expected operator set did not match: {result['missing']}")
