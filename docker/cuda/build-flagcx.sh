#!/usr/bin/env bash
set -euo pipefail

revision=${1:?pass the full FlagCX commit SHA}
[[ $revision =~ ^[0-9a-f]{40}$ ]] || { echo 'Expected a 40-character commit SHA' >&2; exit 1; }
source_root=${FLAGCX_PATH:-/opt/FlagCX}
cuda_root=${DEVICE_HOME:-${CUDA_HOME:-/usr/local/cuda}}
[[ -x $cuda_root/bin/nvcc && -f $cuda_root/include/cuda.h ]] || {
    echo "Missing CUDA development toolkit at $cuda_root" >&2; exit 1;
}
for tool in make g++ git nm python3; do command -v "$tool" >/dev/null; done
[[ -f /usr/include/infiniband/verbs.h ]] || { echo 'Missing libibverbs-dev' >&2; exit 1; }

# nvidia-nccl-cu13 wheels and Debian packages can ship a versioned library
# without the Makefile's expected <CCL_HOME>/lib/libnccl.so linker name.
wheel_root=$(python3 - <<'PY'
from importlib.metadata import PackageNotFoundError, distribution

for name in ("nvidia-nccl-cu13", "nvidia-nccl", "nvidia-nccl-cu12"):
    try:
        package = distribution(name)
    except PackageNotFoundError:
        continue
    for entry in package.files or ():
        if tuple(entry.parts[-2:]) == ("include", "nccl.h"):
            print(package.locate_file(entry).resolve().parent.parent)
            raise SystemExit
PY
)
multiarch=$(g++ -print-multiarch)
nccl_roots=("${CCL_HOME:-}" "$wheel_root" /usr/local/nccl/build /usr/local/nccl /usr)
if [[ -n ${CCL_HOME:-} ]]; then nccl_roots=("$CCL_HOME"); fi
nccl_lib=''
for root in "${nccl_roots[@]}"; do
    [[ -n $root && -f $root/include/nccl.h ]] || continue
    for dir in "$root/lib" "$root/lib64" "$root/lib/$multiarch"; do
        for name in libnccl.so libnccl.so.2; do
            if [[ -f $dir/$name ]]; then nccl_lib=$(realpath "$dir/$name"); break 3; fi
        done
    done
done
[[ -n $nccl_lib ]] || { echo 'NCCL headers and matching shared library required; set CCL_HOME' >&2; exit 1; }
echo "Building FlagCX $revision with CUDA $cuda_root and NCCL $nccl_lib"
"$cuda_root/bin/nvcc" --version

git init "$source_root"
git -C "$source_root" remote add origin https://github.com/flagos-ai/FlagCX.git
git -C "$source_root" fetch --depth=1 origin "$revision"
git -C "$source_root" checkout --detach FETCH_HEAD
[[ $(git -C "$source_root" rev-parse HEAD) == "$revision" ]]
git -C "$source_root" submodule update --init --recursive --depth=1

build_env=$(mktemp -d)
trap 'rm -rf "$build_env"' EXIT
mkdir -p "$build_env/lib"
ln -s "$(realpath "$root/include")" "$build_env/include"
ln -s "$nccl_lib" "$build_env/lib/libnccl.so"
# Driver stubs are only used to link during GPU-less image builds.
export LIBRARY_PATH="$cuda_root/lib64/stubs${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_RUN_PATH="$(dirname "$nccl_lib")${LD_RUN_PATH:+:$LD_RUN_PATH}"
make -C "$source_root" -j"${MAX_JOBS:-4}" USE_NVIDIA=1 USE_IBUC=1 \
    DEVICE_HOME="$cuda_root" CCL_HOME="$build_env"

library="$source_root/build/lib/libflagcx.so"
nm -D --defined-only "$library" > "$build_env/symbols"
for symbol in flagcxAllReduce flagcxCommInitRank flagcxP2pRpcEngineCreate \
    flagcxP2pRpcRegisterHost flagcxP2pRpcBatchWriteSync; do
    grep -Eq "[[:space:]]${symbol}(@@[^ ]+)?$" "$build_env/symbols" || {
        echo "Missing $symbol in $library" >&2; exit 1;
    }
done
