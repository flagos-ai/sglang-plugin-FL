#!/usr/bin/env bash
set -euo pipefail

rank="$1"
client=/run/glm52/client
built=/run/glm52/built
source "$client/pins.sh"
(cd "$built/wheelhouse" && sha256sum -c SHA256SUMS)
target=/tmp/glm52-source-dependencies
compiler=/tmp/glm52-flagtree
python3 -m pip install --no-deps --no-index --target "$target" "$built"/wheelhouse/*.whl
python3 -m pip install --no-deps --no-index --target "$compiler" "/run/glm52/deps/$GLM52_FLAGTREE_WHEEL"
export PYTHONPATH="$compiler:$target${PYTHONPATH:+:$PYTHONPATH}"
export TRITON_CACHE_DIR=/run/glm52/results/triton-cache
source /run/glm52/example/operator-profile.sh
python3 -m sglang_fl.dispatch.bridge.glm52_pp_clone_install

python3 - "$rank" <<'PY'
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path
import json
import sys

import torch
import torch_musa
import triton
import flag_gems
import flaggems_sglang
import sglang_fl
from flaggems_sglang.ops import glm52_group_quant_musa, glm52_prefill_bmm

compiler = triton.runtime.driver.active.get_current_target()
assert version("flagtree") == "0.7.1a2+mthreads3.6" and triton.__version__ == "3.6.0"
assert compiler.backend == "musa" and compiler.arch == 31 and torch.musa.device_count() == 8
assert flaggems_sglang.native_layer_norm.__module__.endswith("._mthreads.ops.native_layer_norm")
for name in ("glm52_group_quant_musa", "glm52_prefill_bmm"):
    assert find_spec(f"flag_gems.ops.{name}") is None
for module in (flag_gems, flaggems_sglang, sglang_fl, glm52_group_quant_musa, glm52_prefill_bmm):
    assert module.__file__.startswith("/tmp/glm52-source-dependencies/"), module.__file__
    print("GLM52_SOURCE_MODULE", module.__name__, module.__file__, flush=True)
manifest = {"rank": int(sys.argv[1]), "triton": triton.__version__, "target": str(compiler),
            "flagtree": version("flagtree"), "device_count": torch.musa.device_count()}
Path("/run/glm52/results/flagtree-runtime.json").write_text(json.dumps(manifest, indent=2) + "\n")
PY

if [[ "$rank" == 0 ]]; then
    python3 /run/glm52/example/check_contracts.py
fi

printf '%s  %s\n' "$GLM52_NATIVE_DEEPEP_SHA" "$GLM52_NATIVE_DEEPEP" | sha256sum -c -
export SGLANG_FL_GLM52_DEEPEP67=replace SGLANG_FL_GLM52_DEEPEP64=replace SGLANG_FL_GLM52_DEEPEP68=replace
export SGLANG_FL_GLM52_DEEPEP_ROWMAP=replace SGLANG_FL_GLM52_DEEPEP58=replace SGLANG_FL_GLM52_DEEPEP72=replace
export SGLANG_FL_GLM52_DEEPEP67_AOT_DIR="$built/deepep67"
export SGLANG_FL_GLM52_DEEPEP_LOCAL_AOT_DIR="$built/deepep-local"
export SGLANG_FL_GLM52_DEEPEP_ROWMAP_AOT_DIR="$built/deepep-rowmap"
export SGLANG_FL_GLM52_DEEPEP_LAYOUT_CLEAN_AOT_DIR="$built/deepep-layout-clean"
export LD_PRELOAD="$built/deepep-layout-clean/libflagos_deepep_layout_clean.so:$built/deepep-rowmap/libflagos_deepep_rowmap.so:$built/deepep-local/libflagos_deepep_local.so:$built/deepep67/libflagos_deepep67.so${LD_PRELOAD:+:$LD_PRELOAD}"

bash /run/glm52/example/serve.sh "$rank" &
server=$!
trap 'kill "$server" 2>/dev/null || true' EXIT
while kill -0 "$server" 2>/dev/null; do
    if [[ -f /run/glm52/results/repro70.complete ]]; then exit 0; fi
    sleep 2
done
wait "$server"
