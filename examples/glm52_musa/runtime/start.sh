#!/usr/bin/env bash
set -euo pipefail

rank="${1:?node rank is required}"
case "$rank" in 0|1) ;; *) exit 2 ;; esac
work="$(realpath -- "${2:?staged run directory required}")"
config="$(realpath -- "${3:?cluster configuration required}")"
scripts="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project="$(cd -- "$scripts/../../../.." && pwd)"
source "$scripts/pins.sh"
source "$config"
: "${GLM52_RUN_ID:?run ID required}" "${GLM52_MODEL_PATH:?model path required}"
: "${GLM52_DIST_ADDR:?rendezvous address required}" "${GLM52_FLAGCX_ROOT:?FlagCX directory required}"
: "${GLM52_SOCKET_IFNAME:?}" "${GLM52_IB_DEVICES:?}" "${GLM52_IB_GID_INDEX:?}"

port="${GLM52_PORT:-24587}"
dist_port="${GLM52_DIST_ADDR##*:}"
if [[ ! "$GLM52_RUN_ID" =~ ^[a-zA-Z0-9_-]+$ || ! "$port" =~ ^[0-9]{1,5}$
      || ! "$dist_port" =~ ^[0-9]{1,5}$ || "$GLM52_DIST_ADDR" == REPLACE_* ]]; then
    echo 'Expected a run ID and deployment addresses with numeric ports.' >&2
    exit 2
fi
name="glm52-${GLM52_RUN_ID}-r${rank}"
out="$work/runs/$GLM52_RUN_ID/rank$rank"
example="$project/sglang-plugin-FL/examples/glm52_musa"
compiler_sha=$(awk -v name="$GLM52_FLAGTREE_WHEEL" '$2 == name {print $1}' "$scripts/dependencies.sha256")

test "$(docker image inspect "$GLM52_IMAGE" --format '{{.Id}}')" = "$GLM52_IMAGE"
test -d "$GLM52_MODEL_PATH"
printf '%s  %s\n' "$GLM52_FLAGCX_SHA" "$GLM52_FLAGCX_ROOT/build/lib/libflagcx.so" \
    "$compiler_sha" "$work/deps/$GLM52_FLAGTREE_WHEEL" | sha256sum -c -
(cd "$work/artifacts" && sha256sum -c SHA256SUMS)

if docker container inspect "$name" >/dev/null 2>&1; then
    echo "Container $name already exists." >&2
    exit 3
fi
if [[ "$(mthreads-gmi --query-gpu=memory.used --format=csv,noheader | grep -cxF '0 [MiB]')" != 8 ]]; then
    echo 'Eight idle s5 GPUs are required on this node.' >&2
    exit 3
fi
if ss -lnt | grep -E ":(${port}|${dist_port}) " >/dev/null; then
    echo 'A benchmark or rendezvous port is occupied.' >&2
    exit 3
fi

mkdir -p "$(dirname -- "$out")"
mkdir "$out"
(cd "$work/triton-cache-seed" && sha256sum --quiet -c SHA256SUMS)
mkdir "$out/triton-cache"
cp -a --no-preserve=ownership "$work/triton-cache-seed/." "$out/triton-cache/"
python3 "$scripts/check_sources.py" "$project" "$work/artifacts/wheelhouse" > "$out/source-wheels.json"
docker run -d --pull never --name "$name" --runtime=mthreads --network host \
    --shm-size=200g --ulimit memlock=-1 --ulimit core=0 --device /dev/infiniband \
    --security-opt no-new-privileges \
    -e MTHREADS_VISIBLE_DEVICES=all -e MTHREADS_DRIVER_CAPABILITIES=all \
    -e GLM52_MODEL_PATH=/data/models/GLM-5.2-FP8 \
    -e GLM52_MEM_FRACTION_STATIC=0.805 -e GLM52_MAX_TOTAL_TOKENS=407296 \
    -e SGLANG_FL_GLM52_ATEN_SCENARIOS=copy_from,foreach_copy,index,mm,nonzero,fused_swiglu \
    -e SGLANG_FL_GLM52_CUSTOM_BATCH=hadamard,quant-v2 -e SGLANG_FL_GLM52_PREFILL_UPDATES=bmm-tiled \
    -e SGLANG_FL_GLM52_CACHE_OPS=compute_position,set_mla_kv_buffer,get_indexer_k_scale_buffer,set_indexer_k_scale_buffer,nsa_cp_round_robin_split_q_seqs,write_req_to_token_pool,alloc_decode_slots,alloc_extend_slots \
    -e SGLANG_FL_GLM52_ATTENTION_OPS=indexer_act_quant,paged_mqa_metadata,sparse_mla_scheduler,cache_page_stride_indices \
    -e SGLANG_FL_GLM52_MOE_OPS=ep_scatter,ep_gather,prefill_group_quant,masked_swiglu_quant,fused_gate,masked_grouped_gemm \
    -e SGLANG_FL_GLM52_CACHE_TRACE=1 \
    -e "GLM52_DIST_ADDR=$GLM52_DIST_ADDR" -e "GLM52_PORT=$port" \
    -e "GLM52_SOCKET_IFNAME=$GLM52_SOCKET_IFNAME" -e "GLM52_IB_DEVICES=$GLM52_IB_DEVICES" \
    -e "GLM52_IB_GID_INDEX=$GLM52_IB_GID_INDEX" \
    -e SGLANG_FL_GLM52_FLAGCX_ALLGATHER=1 -e FLAGCX_PATH=/run/flagcx -e FLAGCX_DEBUG=WARN \
    -e "FLAGCX_SOCKET_IFNAME=$GLM52_SOCKET_IFNAME" \
    -e GLM52_DEEPEP_CONFIG=/run/glm52/example/deepep.json \
    -e SGLANG_FL_GLM52_GROUPED_GEMM_DIR=/run/glm52/built/projections \
    --mount "type=bind,src=$GLM52_FLAGCX_ROOT,dst=/run/flagcx,readonly" \
    --mount "type=bind,src=$GLM52_MODEL_PATH,dst=/data/models/GLM-5.2-FP8,readonly" \
    --mount "type=bind,src=$example,dst=/run/glm52/example,readonly" \
    --mount "type=bind,src=$scripts,dst=/run/glm52/client,readonly" \
    --mount "type=bind,src=$work/artifacts,dst=/run/glm52/built,readonly" \
    --mount "type=bind,src=$work/deps,dst=/run/glm52/deps,readonly" \
    --mount "type=bind,src=$out,dst=/run/glm52/results" \
    --entrypoint /usr/bin/timeout "$GLM52_IMAGE" --kill-after=15s 14400s \
    /bin/bash /run/glm52/client/in-container.sh "$rank"
printf 'Container: %s\nResults: %s\n' "$name" "$out"
