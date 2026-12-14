#!/usr/bin/env bash
set -euo pipefail

scripts="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project="$(cd -- "$scripts/../../../.." && pwd)"
deps="$(realpath -- "${1:?pinned dependency wheel directory required}")"
out="$(realpath -- "${2:?existing empty artifact directory required}")"
source "$scripts/pins.sh"

(cd "$deps" && sha256sum -c "$scripts/dependencies.sha256")
printf '%s  %s\n' "$GLM52_NATIVE_DEEPEP_SHA" "$GLM52_NATIVE_DEEPEP" | sha256sum -c -
readelf -Wr "$GLM52_NATIVE_DEEPEP" | awk '
  /R_X86_64_JUMP_SLOT.*moe_permute_fp8_unified_kernel_launch/ {p=1}
  /R_X86_64_JUMP_SLOT.*fused_unique_routing_kernel_launch/ {r=1}
  /R_X86_64_JUMP_SLOT.*moe_unpermute_mask_kernel_launch/ {u=1}
  /R_X86_64_JUMP_SLOT.*make_row_id_map_kernel_launch/ {m=1}
  /R_X86_64_JUMP_SLOT.*clean_low_latency_buffer/ {c=1}
  /R_X86_64_JUMP_SLOT.*get_dispatch_layout/ {l=1}
  END { exit !(p && r && u && m && c && l) }
'

scratch="$(mktemp -d /tmp/glm52-repro70-build.XXXXXX)"
cp -a "$project/FlagGems-sglang" "$project/sglang-plugin-FL" "$scratch/"
# Match the LF-normalized Python sources in the validated wheels.
python3 - "$scratch" <<'PY'
from pathlib import Path
import sys

for source in Path(sys.argv[1]).glob("*/**/*.py"):
    if not source.is_symlink():
        raw = source.read_bytes()
        if b"\r\n" in raw:
            source.write_bytes(raw.replace(b"\r\n", b"\n"))
PY
mkdir "$out/wheelhouse"
while read -r checksum filename; do
    if [[ "$filename" != "$GLM52_FLAGTREE_WHEEL" ]]; then
        cp -- "$deps/$filename" "$out/wheelhouse/"
    fi
done < "$scripts/dependencies.sha256"

export SOURCE_DATE_EPOCH=1796601600
python3 -m pip wheel --no-index --no-deps --no-build-isolation --wheel-dir "$out/wheelhouse" \
    "$scratch/FlagGems-sglang" "$scratch/sglang-plugin-FL"
python3 -m pip install --no-index --no-deps --target "$scratch/wheels" "$out"/wheelhouse/*.whl
python3 -m pip install --no-index --no-deps --target "$scratch/flagtree" "$deps/$GLM52_FLAGTREE_WHEEL"
export PYTHONPATH="$scratch/flagtree:$scratch/wheels${PYTHONPATH:+:$PYTHONPATH}"
export TRITON_CACHE_DIR="$scratch/triton-cache"
export FLAGGEMS_SGLANG_OP_MODULES=native_layer_norm,glm52_grouped_gemm

python3 -u "$scripts/build_projections.py" "$out/projections"
python3 -u "$scripts/build_deepep.py" "$out" "$project/sglang-plugin-FL/sglang_fl/distributed/native"
python3 -u "$scripts/check_migrated.py" "$out/migration-check.json"

(cd "$out/wheelhouse" && sha256sum -- *.whl > SHA256SUMS)
(
    cd "$out"
    find wheelhouse projections deepep67 deepep-local deepep-rowmap deepep-layout-clean -type f -print0 \
        | sort -z | xargs -0 sha256sum > SHA256SUMS
)
echo GLM52_SOURCE_BUILD_OK
