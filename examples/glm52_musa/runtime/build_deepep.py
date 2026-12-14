"""Compile the four ACE/Low Latency adapters used by the 70-item profile."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

import torch
import torch_musa  # noqa: F401
import triton

from flaggems_sglang.ops import glm52_ace_fp8_permute as permute
from flaggems_sglang.ops import glm52_ace_route_combine as local
from flaggems_sglang.ops import glm52_deepep_layout_clean as layout
from flaggems_sglang.ops import glm52_deepep_rowmap as rowmap


def tensor(shape, dtype=torch.int32):
    return torch.empty(shape, dtype=dtype, device="musa")


def export(directory, name, kernel, args, grid, warps, signature, tile=None):
    binary = kernel.warmup(*args, grid=grid, num_warps=warps)
    launcher = binary.run
    packed = list(binary.packed_metadata)
    entry = binary.name
    if (launcher.global_scratch_size or launcher._debug_enabled
            or list(launcher._signature_types) != signature
            or packed[:2] != [warps, 1] or not re.fullmatch(r"\w+", entry)):
        raise RuntimeError(f"Unexpected DeepEP AOT ABI for {name}: {launcher._signature_types}, {packed}")
    artifact = directory / f"{name}.mubin"
    artifact.write_bytes(binary.asm["mubin"])
    metadata = {"entry": entry, "packed": packed, "signature": signature,
                "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest()}
    fields = [f'"{artifact.name}"', f'"{entry}"', str(warps * 32), str(packed[2])]
    if tile is not None:
        metadata["tile"] = tile
        fields.append(str(tile))
    artifact.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print("GLM52_DEEPEP_AOT", name, packed, flush=True)
    return "    {" + ", ".join(fields) + "},"


def build_group(output, native_sources, folder, shim, cases, symbols):
    directory = output / folder
    directory.mkdir()
    header = ["constexpr KernelConfig kKernels[] = {"]
    for case in cases:
        header.append(export(directory, *case))
    header.append("};")
    (directory / f"glm52_{shim}_config.h").write_text("\n".join(header) + "\n")
    binary = directory / f"libflagos_{shim}.so"
    musa = Path("/usr/local/musa")
    subprocess.run([
        "g++", "-std=c++17", "-O3", "-fPIC", "-shared", "-Wl,-z,defs", f"-I{musa / 'include'}",
        f"-I{directory}", str(native_sources / f"glm52_{shim}_shim.cc"), f"-L{musa / 'lib'}",
        f"-Wl,-rpath,{musa / 'lib'}", "-lmusart", "-ldl", "-o", str(binary),
    ], check=True)
    exported = subprocess.check_output(["nm", "-D", "--defined-only", str(binary)], text=True)
    if not all(name in exported for name in symbols):
        raise RuntimeError(f"Unexpected exported launcher set in {binary.name}")
    inputs = sorted((*directory.glob("*.mubin"), binary))
    (directory / "checksums").write_text("".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in inputs
    ))


def permute_cases():
    rows = 32
    for hidden, warps in ((6144, 8), (7168, 4)):
        scales = hidden // 128
        args = (tensor((rows, hidden), torch.uint8), tensor((rows, hidden), torch.uint8),
                tensor((rows, scales)), tensor((rows, scales)), tensor((rows, 256)),
                tensor((rows, 8), torch.int64), tensor((rows, 8)),
                tensor((rows, 8), torch.int64), tensor((rows, 8)),
                rows, hidden, scales, triton.next_power_of_2(hidden), triton.next_power_of_2(scales))
        signature = ["*u8", "*u8", "*i32", "*i32", "*i32", "*i64", "*i32", "*i64", "*i32", "i32"]
        yield (f"fp8_{hidden}", permute.glm52_ace_fp8_permute_kernel, args, (rows,), warps,
               signature + ["constexpr"] * 4)


def local_cases():
    rows = 129
    yield ("route", local.glm52_ace_route_bitmap_kernel,
           (tensor((rows, 8), torch.int64), tensor((rows, 8)), rows, 128),
           (triton.cdiv(rows, 128),), 4, ["*i64", "*i32", "i32", "constexpr"], 128)
    for hidden in (6144, 7168):
        x = tensor((rows, hidden), torch.bfloat16)
        args = (torch.empty_like(x), x, tensor((rows, 256)), hidden, 1024)
        yield (f"combine_{hidden}", local.glm52_ace_unpermute_sum_kernel,
               args, (triton.cdiv(hidden, 1024), rows), 4,
               ["*bf16", "*bf16", "*i32", "constexpr", "constexpr"], 1024)


def rowmap_cases():
    rows, experts, words, token_tile, scan_tile = 2049, 256, 8, 256, 1024
    chunks = triton.cdiv(rows, token_tile)
    size = experts * chunks
    scans = triton.cdiv(size, scan_tile)
    bitmap, rows_out = tensor((rows, words)), tensor((rows, experts))
    counts, prefix = tensor((size,)), tensor((size,))
    sums, prior = tensor((scans,)), tensor((scans,))
    return (
        ("pass1", rowmap.glm52_ace_rowmap_pass1_kernel, (bitmap, counts, rows, words, chunks, token_tile),
         (experts, chunks), 4, ["*i32"] * 2 + ["i32"] * 3 + ["constexpr"]),
        ("pass2", rowmap.glm52_ace_rowmap_pass2_kernel,
         (bitmap, rows_out, prefix, rows, experts, words, chunks, token_tile),
         (experts, chunks), 4, ["*i32"] * 3 + ["i32"] * 4 + ["constexpr"]),
        ("scan_single", rowmap.glm52_ace_workspace_scan_single_block_kernel, (sums, prior, scans, scan_tile),
         (1,), 4, ["*i32", "*i32", "i32", "constexpr"]),
        ("scan_blocks", rowmap.glm52_ace_workspace_scan_block_sums_kernel, (counts, prefix, sums, size, scan_tile),
         (scans,), 4, ["*i32", "*i32", "*i32", "i32", "constexpr"]),
        ("add_prefixes", rowmap.glm52_ace_workspace_scan_add_block_prefix_kernel, (prefix, prior, size, scan_tile),
         (scans,), 4, ["*i32", "*i32", "i32", "constexpr"]),
    )


def layout_cases():
    rows = 129
    rank, experts = tensor((8,)), tensor((256,))
    return (
        ("zero_layout", layout.glm52_ace_layout_clear_counts_kernel, (rank, experts), (1,),
         4, ["*i32", "*i32"], 1),
        ("layout", layout.glm52_ace_layout_counts_kernel,
         (tensor((rows, 8), torch.int64), rank, experts, tensor((rows, 8), torch.bool), rows, 64),
         (triton.cdiv(rows, 64),), 4, ["*i64", "*i32", "*i32", "*u1", "i32", "constexpr"], 64),
        ("clean", layout.glm52_ll_reset_buffer_kernel, (tensor((257,)), 257, tensor((513,)), 513, 256),
         (3,), 4, ["*i32", "i32", "*i32", "i32", "constexpr"], 256),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("native_sources", type=Path)
    args = parser.parse_args()
    torch.musa.set_device(0)
    target = triton.runtime.driver.active.get_current_target()
    if triton.__version__ != "3.6.0" or target.backend != "musa" or target.arch != 31:
        raise RuntimeError(f"Expected the locked MP31 compiler, got {triton.__version__} {target}")
    build_group(args.output, args.native_sources, "deepep67", "deepep67", permute_cases(),
                ("moe_permute_fp8_unified_kernel_launch",))
    build_group(args.output, args.native_sources, "deepep-local", "deepep_local", local_cases(),
                ("fused_unique_routing_kernel_launch", "moe_unpermute_mask_kernel_launch"))
    build_group(args.output, args.native_sources, "deepep-rowmap", "deepep_rowmap", rowmap_cases(),
                ("make_row_id_map_kernel_launch",))
    build_group(args.output, args.native_sources, "deepep-layout-clean", "deepep_layout_clean", layout_cases(),
                ("get_dispatch_layout", "clean_low_latency_buffer"))


if __name__ == "__main__":
    main()
