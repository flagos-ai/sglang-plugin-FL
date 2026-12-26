# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Two-node MUSA qualification through the SGLang DeepEP dispatcher.

Use torchrun with eight ranks per node and the MUSA HT plugin enabled.
"""

import argparse
import json
import logging
import os
import statistics
import time

import torch
import torch.distributed as dist
import torch_musa  # noqa: F401
from sglang.srt import distributed
from sglang.srt.distributed.parallel_state import (
    get_moe_ep_group,
    set_custom_all_reduce,
)
from sglang.srt.layers.dp_attention import set_is_extend_in_batch
from sglang.srt.layers.moe.token_dispatcher.deepep import (
    DeepEPDispatcher,
    DeepEPMode,
    DeepEPNormalCombineInput,
    deep_gemm_wrapper,
)
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler

WORLD = 16
LOCAL = 8
EXPERTS = 4
HIDDEN = 512
TOP_K = 4


def local_input(rank, frame, device):
    # Variable rows, duplicate destination ranks, invalid slots, and ranks with
    # no work. Row zero carries an unambiguous source-rank/row marker.
    rows = (rank * 3 + frame) % 7
    if frame == 1 and rank >= LOCAL:
        rows = 0
    row = torch.arange(rows, device=device)
    experts = (row * 3 + rank * 5 + frame) % (WORLD // 2)
    ids = torch.stack(
        (
            experts * EXPERTS,
            experts * EXPERTS + 1,
            (experts + 8) * EXPERTS + 2,
            torch.full_like(experts, -1),
        ),
        dim=-1,
    )
    if frame == 2:
        ids = torch.where(ids < 0, ids, ids % (EXPERTS * LOCAL))
        # Modulo can put both previous owners on the same expert rank.
    if frame == 3:
        ids = torch.full_like(ids, -1)
    weights = torch.tensor([0.125, 0.25, 0.5, 1.0], device=device)
    weights = weights.expand(rows, TOP_K).contiguous()
    x = (
        (rank * 8 + row).to(torch.bfloat16)[:, None]
        + (torch.arange(HIDDEN, device=device) % 4)[None, :]
    ).bfloat16()
    return x, ids, weights


def expected(rank, frame):
    x, ids, weights = local_input(rank, frame, "cpu")
    sums = []
    for start in (0, LOCAL):
        subtotal = torch.zeros_like(x, dtype=torch.float32)
        for target in range(start, start + LOCAL):
            valid = (ids // EXPERTS) == target
            partial_weight = (weights * valid).sum(-1)[:, None]
            result = (x.float() * (target + 1) / 32 + partial_weight).bfloat16()
            subtotal += torch.where(valid.any(-1)[:, None], result.float(), 0)
        sums.append(subtotal)
    return (sums[0] + sums[1]).bfloat16()


def run_frame(dispatcher, rank, frame, device, check):
    x, ids, weights = local_input(rank, frame, device)
    logits = torch.empty((x.shape[0], 0), device=device)
    output = dispatcher.dispatch(x, StandardTopKOutput(weights, ids, logits))
    normal = dispatcher._normal_dispatcher
    if normal._flagcx_state is None:
        raise AssertionError("SGLang dispatcher did not select FlagCX Normal")
    if check:
        received = output.hidden_states.cpu()
        received_ids = output.topk_ids.cpu()
        received_weights = output.topk_weights.cpu()
        expected_counts = torch.zeros(EXPERTS, dtype=torch.int64)
        expected_rows = set()
        for source in range(WORLD):
            _, src_ids, _ = local_input(source, frame, "cpu")
            for row in range(src_ids.shape[0]):
                if ((src_ids[row] // EXPERTS) == rank).any():
                    expected_rows.add(source * 8 + row)
        got_rows = [int(value) for value in received[:, 0]]
        assert set(got_rows) == expected_rows and len(got_rows) == len(expected_rows)
        for i, marker in enumerate(got_rows):
            source, row = divmod(marker, 8)
            sx, si, sw = local_input(source, frame, "cpu")
            valid = si[row] // EXPERTS == rank
            torch.testing.assert_close(received[i], sx[row], rtol=0, atol=0)
            torch.testing.assert_close(
                received_ids[i],
                torch.where(valid, si[row] % EXPERTS, -1),
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(
                received_weights[i],
                torch.where(valid, sw[row], 0),
                rtol=0,
                atol=0,
            )
            for expert in si[row][valid] % EXPERTS:
                expected_counts[expert] += 1
        if hasattr(normal, "_expert_alignment"):
            align = normal._expert_alignment()
        else:
            align = (
                deep_gemm_wrapper.DEEPGEMM_BLOCK_M
                if deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM
                else 1
            )
        expected_counts = (expected_counts + align - 1) // align * align
        assert output.num_recv_tokens_per_expert == expected_counts.tolist()
    expert_output = (
        output.hidden_states.float() * (rank + 1) / 32
        + output.topk_weights.sum(-1, keepdim=True)
    ).bfloat16()
    combined = dispatcher.combine(
        DeepEPNormalCombineInput(expert_output, output.topk_ids, output.topk_weights)
    )
    assert normal._flagcx_state is None
    if check:
        torch.testing.assert_close(
            combined.cpu(), expected(rank, frame), rtol=0, atol=0
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=16)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    # Load the same vendor extension that the server imports on MUSA.
    import sglang_fl.dispatch.backends.vendor.mthreads.patch  # noqa: F401

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("musa", local_rank)
    torch.musa.set_device(device)
    from sglang_fl.dispatch.backends.vendor.mthreads.deepep_ht import (
        _count_received_tokens,
    )

    # Exercise a hot expert, invalid slots, and a partially filled final row tile.
    cpu_ids = torch.arange(257 * 8, dtype=torch.int32).reshape(257, 8) % 17
    cpu_ids[:, :3] = 16
    cpu_ids[::3, 3:] = -1
    for local_ids in (cpu_ids, cpu_ids[:0]):
        expected_counts = torch.bincount(local_ids[local_ids >= 0].long(), minlength=17)
        actual_counts = _count_received_tokens(local_ids.to(device), 17)
        torch.testing.assert_close(actual_counts.cpu(), expected_counts, rtol=0, atol=0)
    server = object.__new__(ServerArgs)
    server.device = "musa"
    server.disable_custom_all_reduce = True
    server.enable_fused_moe_sum_all_reduce = False
    server.enable_two_batch_overlap = False
    server.chunked_prefill_size = 64
    set_global_server_args_for_scheduler(server)
    set_custom_all_reduce(False)
    distributed.init_distributed_environment(
        world_size=WORLD,
        rank=rank,
        local_rank=local_rank,
        backend="mccl",
        timeout=120,
    )
    distributed.initialize_model_parallel(
        tensor_model_parallel_size=WORLD,
        expert_model_parallel_size=WORLD,
        backend="mccl",
    )
    set_is_extend_in_batch(True)
    group = get_moe_ep_group()
    dispatcher = DeepEPDispatcher(
        group=group.device_group,
        router_topk=TOP_K,
        num_experts=WORLD * EXPERTS,
        num_local_experts=EXPERTS,
        hidden_size=HIDDEN,
        params_dtype=torch.bfloat16,
        deepep_mode=DeepEPMode.AUTO,
        async_finish=True,
    )
    set_is_extend_in_batch(False)
    assert dispatcher._get_impl() is dispatcher._low_latency_dispatcher
    set_is_extend_in_batch(True)
    # Exercise the Normal BF16 transport contract independently of quantization.
    dispatcher._normal_dispatcher.use_fp8 = False
    for frame in range(4):
        run_frame(dispatcher, rank, frame, device, check=True)
        dist.barrier(group=group.cpu_group)
        if rank == 0:
            print(
                json.dumps({"frame": frame, "ranks": WORLD, "ordered_exact": True}),
                flush=True,
            )
    times = []
    for step in range(args.rounds):
        dist.barrier(group=group.cpu_group)
        start = time.perf_counter_ns()
        run_frame(dispatcher, rank, step % 4, device, check=False)
        torch.musa.synchronize()
        device_ms = torch.tensor(
            [(time.perf_counter_ns() - start) / 1e6], dtype=torch.float64
        )
        dist.all_reduce(device_ms, op=dist.ReduceOp.MAX, group=group.cpu_group)
        times.append(device_ms.item())
    if rank == 0 and times:
        print(
            json.dumps(
                {
                    "ranks": WORLD,
                    "rounds": len(times),
                    "p50_ms": statistics.median(times),
                    "p95_ms": (
                        statistics.quantiles(times, n=100, method="inclusive")[94]
                        if len(times) > 1
                        else times[0]
                    ),
                }
            ),
            flush=True,
        )
    distributed.destroy_model_parallel()
    distributed.destroy_distributed_environment()


if __name__ == "__main__":
    main()
