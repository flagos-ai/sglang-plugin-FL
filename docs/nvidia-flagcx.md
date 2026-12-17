# NVIDIA FlagCX build and acceptance

This SGLang 1.0.0 adaptation uses FlagCX `main` at `5420beeddea4b83802fa01dab5c0f861c54b2400`. Both roles must load bindings and the shared library from the same checkout. [FlagCX source](https://github.com/flagos-ai/FlagCX/tree/5420beeddea4b83802fa01dab5c0f861c54b2400)

## Build and verify on Linux

Run in a CUDA development environment with the NCCL headers and library and the RDMA development headers installed. Set `DEVICE_HOME` and `CCL_HOME` to the CUDA and NCCL installation roots. The following commands use a fresh checkout.

```bash
set -euo pipefail
git clone --recursive https://github.com/flagos-ai/FlagCX.git FlagCX-nvidia
export FLAGCX_PATH="$(realpath FlagCX-nvidia)"
git -C "$FLAGCX_PATH" checkout --detach 5420beeddea4b83802fa01dab5c0f861c54b2400
git -C "$FLAGCX_PATH" submodule update --init --recursive
make -C "$FLAGCX_PATH" -j"$(nproc)" USE_NVIDIA=1 USE_IBUC=1 \
    DEVICE_HOME="${DEVICE_HOME:?set CUDA installation root}" \
    CCL_HOME="${CCL_HOME:?set NCCL installation root}"
export LD_LIBRARY_PATH="$FLAGCX_PATH/build/lib:$CCL_HOME/lib:$DEVICE_HOME/lib64:${LD_LIBRARY_PATH:-}"
python - <<'PY'
import os
from pathlib import Path
import torch
from sglang_fl.distributed.device_communicators.flagcx import _load_collective_api

root = Path(os.environ['FLAGCX_PATH']).resolve()
api, lib = _load_collective_api()
assert Path(api.__file__).resolve() == root / 'src/flagcx/api.py'
assert Path(lib).resolve() == root / 'build/lib/libflagcx.so'
torch.cuda.set_device(0)
library = api.FLAGCXLibrary(lib)
print(torch.cuda.get_device_name(), library.flagcxGetVersion(), lib)
engine = library.flagcxP2pEngineCreate()
try:
    print('P2P RPC port', library.flagcxP2pGetRpcPort(engine))
finally:
    library.flagcxP2pEngineDestroy(engine)
PY
```

## Two-rank collective and PD checks

Run the following from the same environment on a host with two visible CUDA devices. It verifies the numeric all-reduce result and fails if FlagCX falls back during initialization.

```bash
cat > /tmp/sglang-fl-flagcx-collective.py <<'PY'
import os
import torch
import torch.distributed as dist
from sglang_fl.distributed.device_communicators.flagcx import FlagCXCommunicator

rank = int(os.environ['LOCAL_RANK'])
device = torch.device('cuda', rank)
torch.cuda.set_device(device)
dist.init_process_group('gloo')
try:
    comm = FlagCXCommunicator(dist.group.WORLD, device)
    assert comm.available and not comm.disabled
    value = torch.tensor([rank + 1.0], device=device)
    assert comm.all_reduce(value).item() == 3.0
    del comm
finally:
    dist.destroy_process_group()
PY
torchrun --standalone --nproc-per-node=2 /tmp/sglang-fl-flagcx-collective.py
```

For an end-to-end transfer, launch the prefill and decode servers and router described in the [FlagCX PD guide](../sglang_fl/disaggregation/README.md). Select `--disaggregation-transfer-backend flagcx` on both roles. Set `SGLANG_FL_DIST_BACKEND=nccl` when isolating PD from collective communication, or `SGLANG_FL_DIST_BACKEND=flagcx` when testing both. Save the build SHA, loaded paths and version, collective output, both server logs, and the router generation result with the hardware acceptance record.
