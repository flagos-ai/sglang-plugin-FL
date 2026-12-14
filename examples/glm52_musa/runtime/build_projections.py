"""Compile the two masked Grouped GEMM variants used by the GLM-5.2 Decode profile."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import torch
import torch_musa  # noqa: F401
import triton
from triton.backends.mthreads.driver import _musa_tme_dtype_enum
from triton.tools.tensor_descriptor import TensorDescriptor

from flaggems_sglang.ops import glm52_grouped_projection as projection


def build(root, down):
    n, k = (6144, 2048) if down else (4096, 6144)
    directory = root / ("masked_down" if down else "masked_gate")
    directory.mkdir()
    bm, bn, m, experts, grid = 32, 128, 1024, 32, 480
    device = "musa"
    fp8 = torch.float8_e4m3fn
    a = torch.empty((experts * m, k), dtype=fp8, device=device)
    b = torch.empty((experts * n, k), dtype=fp8, device=device)
    sa = torch.empty(a.shape[0] * (k // 128), dtype=torch.float32, device=device)
    sb = torch.empty(experts * (n // 128) * (k // 128), dtype=torch.float32, device=device)
    out = torch.empty((a.shape[0], n), dtype=torch.bfloat16, device=device)
    post = torch.empty(1, dtype=torch.int32, device=device)
    starts = torch.empty(experts * (m // bm), dtype=torch.int32, device=device)
    counts = torch.empty(experts, dtype=torch.int32, device=device)
    sa_m, sa_k = (k // 128, 1) if down else (1, m)
    data = (TensorDescriptor.from_tensor(a, [bm, 128]), TensorDescriptor.from_tensor(b, [bn, 128]),
            sa, sb, starts, counts, post, out)
    tail = [k, n, m, m * (k // 128), sa_m, sa_k, bm, bn, grid, 1]
    options = dict(num_warps=4, num_stages=1)
    binary = projection.masked_grouped_tme_double_buffer.warmup(*data, *tail, grid=(grid,), **options)
    launcher = binary.run
    descriptors = list(launcher._tensordesc_meta)
    signature = list(launcher._signature_types)
    if (launcher.global_scratch_size or launcher._debug_enabled or len(descriptors) != 2
            or any(spec is None for spec in descriptors) or len(binary.packed_metadata) != 3
            or len(signature) != len(data) + len(tail)):
        raise RuntimeError(f"{directory.name} unexpectedly changed the MP31 launch ABI")
    manifest = {
        "entry": binary.name, "grid": grid, "bm": bm, "bn": bn,
        "packed": list(binary.packed_metadata), "tail": tail, "descriptors": descriptors,
        "signature": signature, "compiler_options": options,
    }
    (directory / "projection.mubin").write_bytes(binary.asm["mubin"])
    shutil.copyfile(launcher.launch.__self__.__file__, directory / "launcher.so")
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("GLM52_GROUPED_AOT", directory.name, binary.name, manifest["packed"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    args.directory.mkdir()
    torch.musa.set_device(0)
    driver = triton.runtime.driver.active
    target = driver.get_current_target()
    if triton.__version__ != "3.6.0" or target.backend != "musa" or target.arch != 31:
        raise RuntimeError(f"Expected the locked MP31 compiler, got {triton.__version__} {target}")
    shutil.copyfile(driver.utils.load_binary.__self__.__file__, args.directory / "utils.so")
    for down in (False, True):
        build(args.directory, down)
    metadata = {
        "pr_head": "8a3a4625f8a08cc75c93765376ce599e35ab0eee",
        "projection_source_sha256": hashlib.sha256(Path(projection.__file__).read_bytes()).hexdigest(),
        "triton": triton.__version__, "target": str(target), "fp8": _musa_tme_dtype_enum("fp8e4nv"),
    }
    (args.directory / "compiler.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
