#!/usr/bin/env bash
set -euo pipefail
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
phase=${1:?use eager or graph}
case "$phase" in
    eager) decode=(--cuda-graph-backend-decode disabled) ;;
    graph) decode=(--cuda-graph-backend-decode full --cuda-graph-max-bs-decode 16 --cuda-graph-bs-decode 1 2 4 6 8 10 12 14 16) ;;
    *) exit 2 ;;
esac
export FLAGCX_PATH="${FLAGCX_PATH:?set FLAGCX_PATH}"
export SGLANG_PLUGINS=sglang_fl
# Match the measured configuration unless an explicit policy was supplied.
if [[ -z "${SGLANG_FL_FLAGOS_WHITELIST:-}" && -z "${SGLANG_FL_FLAGOS_BLACKLIST:-}" ]]; then
    export SGLANG_FL_FLAGOS_BLACKLIST=count_nonzero,cumsum,mm,linear,unique,_unique2,unique_dim,unique_consecutive,max,topk,index_copy_,copy_,cat,index,index_put,index_put_,_index_put_impl_,repeat_interleave,arange,arange_start,zero,zero_,zero_out,zeros,zeros_like,repeat,tile,convolution,_convolution,convolution_overrideable,convolution_overrideable.out,conv1d,conv1d.padding,conv2d,conv2d.padding,conv3d,conv3d.padding,cudnn_convolution,_conv_depthwise2d,pin_memory,_pin_memory,mul,mul_,mul.Tensor,mul.Scalar,mul_.Tensor,mul_.Scalar
fi
export SGLANG_FL_DIST_BACKEND=flagcx
export TORCH_COMPILE_DISABLE=1
export OMP_NUM_THREADS=8
export MAX_JOBS=2
export SGLANG_FL_DISAGG_FLAGCX=0
export SGLANG_OPT_FUSE_SWIGLU_INTERLEAVED=1
export SGLANG_DP_IDLE_PREFILL_WAIT_S=${SGLANG_DP_IDLE_PREFILL_WAIT_S:-0}

exec python -m sglang.launch_server \
    --model-path "${MODEL_PATH:-/models/Qwen3.8-Flash-Next}" \
    --dtype bfloat16 --tp 8 --dp-size 4 --enable-dp-attention \
    --mem-fraction-static 0.80 --chunked-prefill-size 131072 --max-prefill-tokens 131072 \
    --attention-backend fa3 \
    --linear-attn-prefill-backend triton --linear-attn-decode-backend triton \
    --mamba-ssm-dtype float32 --kv-cache-dtype bfloat16 \
    --qsa-indexer-dtype bfloat16 --sampling-backend pytorch \
    --reasoning-parser qwen3 --max-total-tokens 1146880 \
    --max-running-requests 64 --disable-radix-cache \
    --speculative-algorithm NEXTN \
    --speculative-num-steps "${MTP_STEPS:-3}" \
    --speculative-eagle-topk "${MTP_TOPK:-1}" \
    --speculative-num-draft-tokens "${MTP_DRAFT_TOKENS:-4}" \
    "${decode[@]}" \
    --cuda-graph-backend-prefill disabled \
    --prefill-decode-interval 20 --prefill-decode-interval-min-bs 6 --tokenizer-worker-num 8 --skip-server-warmup \
    --host 127.0.0.1 --port "${PORT:-30000}" --random-seed 522221016
