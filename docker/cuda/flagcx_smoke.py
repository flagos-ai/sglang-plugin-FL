"""Run with torchrun --standalone --nproc-per-node=2 on the NVIDIA CI image."""

import os
from pathlib import Path

import torch
import torch.distributed as dist

from sglang_fl.distributed.device_communicators.flagcx import (
    FlagCXCommunicator,
    _load_collective_api,
)


def main():
    root = Path(os.environ.setdefault("FLAGCX_PATH", "/opt/FlagCX")).resolve()
    api, library_path = _load_collective_api()
    assert Path(api.__file__).resolve() == root / "src/flagcx/api.py"
    assert Path(library_path).resolve() == (root / "build/lib/libflagcx.so").resolve()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("gloo")
    try:
        assert dist.get_world_size() == 2
        comm = FlagCXCommunicator(dist.group.WORLD, device)
        assert comm.available and not comm.disabled
        value = torch.tensor([dist.get_rank() + 1.0], device=device)
        result = comm.all_reduce(value).item()
        assert result == 3.0, f"Unexpected all-reduce result {result}"
        print(
            f"rank={dist.get_rank()} device={device} all_reduce={result} "
            f"FlagCX={comm.flagcx.flagcxGetVersion()} library={library_path}",
            flush=True,
        )
        del comm
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
