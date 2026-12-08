#!/usr/bin/env python3
"""Kunlunxin decode op A/B: does ``max_context_len`` change the kernel output?

Runs inside the kunlunxin CI image on a real node (``CUDA``-compat device,
``LD_PRELOAD`` for the vendor kernel libraries as in the CI container options).
``torch.ops.sgl_kernel.klx_attention_decode`` is called with identical q, K and
V caches and context lengths; only the block table width, the padding and the
bound differ. Every cell runs for both KV cache layouts:

  hnd4d  K/V ``[slots, kv_heads, page, head_dim]`` (page = 1 in CI)
  nhd3d  K/V ``[slots, kv_heads, head_dim]`` -- the PRODUCTION layout: the
         pool is NHD unless ``SGLANG_USE_HND_KVCACHE`` is set (it defaults to
         false and nothing in sglang_fl sets it); the page axis is dropped
         because page = 1

Configurations (identical q / K / V / context lengths within a cell):

  NARROW        table [bs, longest], bound = longest
                (the plugin's eager decode call after the fix)
  WIDE          table [bs, 4096], spare columns padded with slot 1,
                bound = 4096 (the CUDA-graph capture call / the old bound)
  WIDE_BOUND_N  same wide table, bound = longest (separates the bound from
                the table width)
  REPLAY_VIEW   non-contiguous view wide[:, :longest] (shape [bs, longest],
                row stride 4096), bound = longest -- the CUDA-graph replay
                launch shape after the fix; max_num_blocks_per_seq follows
                stride(0) = 4096 exactly as the plugin passes it
  WIDE_NEG      wide table padded with -1 (detects reads past the context
                length)
  OLD_EAGER     narrow table, bound = 4096 (the pre-fix call; the vendor
                check_page_table must reject it with "KV length bound
                exceeds readable block table columns")
  WIDE_WIN / NARROW_WIN  informational only: max_window_size=128, reported
                solely as bitwise equality between the two (the vendor's
                exact window semantics are unknown, so no reference compare)

Both KV heads carry identical values, so the float32 CPU reference, which
reads kv head 0 (``k[slots, 0, 0, :]`` in hnd4d, ``k[slots, 0, :]`` in nhd3d),
is exact for every query-head group. Each launchable result is compared with
that reference, the results are compared with each other bit for bit, and
every configuration is repeated to check determinism. ``--self-test`` replaces
the op with a CPU stand-in that emulates the vendor's check_page_table so the
whole plumbing, including the OLD_EAGER rejection and the non-contiguous
REPLAY_VIEW, can be verified on a machine without the device.
"""

import argparse
import sys
import time

import torch

PAGE = 1
HEAD_DIM = 256
KV_TOKENS = 8192
WIDE_COLUMNS = 4096
REF_MAX_ABS = 0.1  # bf16 attention outputs against an fp32 reference
REF_MEAN_ABS = 0.01
WINDOW = 128
SHAPES = [(8, 1), (16, 2)]  # (Q_HEADS, KV_HEADS)
BATCHES = [[1, 33, 777, 3000], [777]]
LAYOUTS = ("hnd4d", "nhd3d")
CHECK_MESSAGE = "KV length bound exceeds readable block table columns"


def make_inputs(q_heads, kv_heads, ctx_lens, device, layout, seed=0):
    if layout == "nhd3d":
        assert PAGE == 1, "nhd3d drops the page axis and needs page_size=1"
    g = torch.Generator().manual_seed(seed)
    bs = len(ctx_lens)
    longest = max(ctx_lens)
    if layout == "hnd4d":
        base_k = torch.randn(KV_TOKENS, 1, PAGE, HEAD_DIM, generator=g)
        base_v = torch.randn(KV_TOKENS, 1, PAGE, HEAD_DIM, generator=g)
        head_rep = (1, kv_heads, 1, 1)
    else:
        base_k = torch.randn(KV_TOKENS, 1, HEAD_DIM, generator=g)
        base_v = torch.randn(KV_TOKENS, 1, HEAD_DIM, generator=g)
        head_rep = (1, kv_heads, 1)
    # Identical values in every KV head: the head-0 reference is then exact
    # for every query-head group, whatever the kernel's grouping is.
    k = base_k.repeat(*head_rep).to(torch.bfloat16)
    v = base_v.repeat(*head_rep).to(torch.bfloat16)
    q = torch.randn(bs, q_heads, HEAD_DIM, generator=g).to(torch.bfloat16)
    narrow = torch.empty((bs, longest), dtype=torch.int32)
    for row in range(bs):
        perm = torch.randperm(KV_TOKENS, generator=g)[:longest]
        narrow[row] = perm.to(torch.int32)
    return k.to(device), v.to(device), q.to(device), narrow.to(device)


def launch(op, k, v, q, block_table, bound, ctx_lens, window=-1):
    q_heads = q.shape[1]
    out = torch.empty((q.shape[0], q_heads, HEAD_DIM), dtype=q.dtype, device=q.device)
    op(
        out_tensor=out,
        q_tensor=q.contiguous(),
        k_cache_tensor=k,
        v_cache_tensor=v,
        num_kv_heads=k.shape[1],
        scale=HEAD_DIM**-0.5,
        block_table_tensor=block_table,
        context_len_tensor=torch.tensor(ctx_lens, dtype=torch.int32, device=q.device),
        block_size=PAGE,
        max_context_len=bound,
        batch_num=q.shape[0],
        head_num=q_heads,
        head_dim=HEAD_DIM,
        max_num_blocks_per_seq=block_table.stride(0),
        v_head_dim=HEAD_DIM,
        k_cache_max_tensor=None,
        v_cache_max_tensor=None,
        attn_sink_tensor=None,
        max_window_size=window,
    )
    return out


def reference(k_cache, v_cache, q, block_table, ctx_lens, layout):
    """float32 CPU attention over the first ``ctx_lens[b]`` tokens of each row."""
    kf, vf, qf = (
        k_cache.float().cpu(),
        v_cache.float().cpu(),
        q.float().cpu(),
    )
    outs = []
    for row, length in enumerate(ctx_lens):
        slots = block_table[row, :length].long().cpu()
        if layout == "hnd4d":
            k, v = kf[slots, 0, 0, :], vf[slots, 0, 0, :]
        else:
            k, v = kf[slots, 0, :], vf[slots, 0, :]
        scores = qf[row] @ k.T * (HEAD_DIM**-0.5)
        outs.append(torch.softmax(scores, dim=-1) @ v)
    return torch.stack(outs)


def stand_in(**kw):
    """CPU stand-in emulating the vendor op for --self-test.

    Reproduces check_page_table's rejection (ceil(bound / page) must fit the
    table's column count) before computing the fp32 reference. The check is
    shape-based only, so the non-contiguous REPLAY_VIEW (row stride 4096,
    stride(1) == 1, shape[1] = longest) passes it exactly as it must.
    """
    table = kw["block_table_tensor"]
    bound = kw["max_context_len"]
    page = kw["block_size"]
    needed = -(-bound // page)  # ceil division
    if needed > table.shape[1]:
        raise RuntimeError(CHECK_MESSAGE)
    cache = kw["k_cache_tensor"]
    layout = "hnd4d" if cache.dim() == 4 else "nhd3d"
    lens = kw["context_len_tensor"].tolist()
    out = reference(cache, kw["v_cache_tensor"], kw["q_tensor"], table, lens, layout)
    kw["out_tensor"].copy_(out.to(kw["out_tensor"].dtype))


def no_sync():
    return None


def diff(a, b):
    a, b = a.float().cpu(), b.float().cpu()
    return (a - b).abs().max().item(), (a - b).abs().mean().item()


def first_line(exc):
    text = str(exc) or type(exc).__name__
    return text.splitlines()[0]


def run_cell(op, sync, device, q_heads, kv_heads, ctx_lens, iters, layout):
    """One (shape, batch, layout) cell; returns True when every gate holds."""
    prefix = f"KLX_AB layout={layout} shape={q_heads}/{kv_heads} batch={len(ctx_lens)}"
    k, v, q, narrow = make_inputs(q_heads, kv_heads, ctx_lens, device, layout)
    longest = max(ctx_lens)
    wide = torch.full(
        (len(ctx_lens), WIDE_COLUMNS), 1, dtype=torch.int32, device=device
    )
    wide[:, :longest] = narrow
    wide_neg = torch.full(
        (len(ctx_lens), WIDE_COLUMNS), -1, dtype=torch.int32, device=device
    )
    wide_neg[:, :longest] = narrow
    replay_view = wide[:, :longest]  # non-contiguous, row stride WIDE_COLUMNS
    ref = reference(k, v, q, narrow, ctx_lens, layout)

    # (name, table, bound, window, launchable)
    configs = [
        ("NARROW", narrow, longest, -1, True),
        ("WIDE", wide, WIDE_COLUMNS, -1, True),
        ("WIDE_BOUND_N", wide, longest, -1, True),
        ("REPLAY_VIEW", replay_view, longest, -1, True),
        ("WIDE_NEG", wide_neg, WIDE_COLUMNS, -1, True),
        ("OLD_EAGER", narrow, WIDE_COLUMNS, -1, False),
    ]
    results, ok = {}, True
    for name, table, bound, window, launchable in configs:
        try:
            runs = [
                launch(op, k, v, q, table, bound, ctx_lens, window) for _ in range(3)
            ]
            sync()
        except Exception as exc:  # the kernel's own checks are part of the evidence
            if launchable:
                ok = False
                print(
                    f"{prefix} name={name} table={tuple(table.shape)} "
                    f"bound={bound} -> ERROR {first_line(exc)}"
                )
            else:
                expected_error = CHECK_MESSAGE in str(exc)
                ok &= expected_error
                print(
                    f"{prefix} name={name} table={tuple(table.shape)} "
                    f"bound={bound} -> RAISED expected_error={expected_error} "
                    f"error={first_line(exc)}"
                )
            continue
        if not launchable:
            print(
                f"{prefix} name={name} table={tuple(table.shape)} "
                f"bound={bound} -> LAUNCHED expected_error=False "
                f"(check_page_table did not reject the old eager call)"
            )
            results[name] = runs[0]
            ok = False
            continue
        deterministic = all(torch.equal(runs[0], r) for r in runs[1:])
        out = runs[0].clone()
        max_abs, mean_abs = diff(ref, out)
        t0 = time.perf_counter()
        for _ in range(iters):
            launch(op, k, v, q, table, bound, ctx_lens, window)
        sync()
        ms = (time.perf_counter() - t0) / iters * 1e3
        results[name] = out
        matches = max_abs <= REF_MAX_ABS and mean_abs <= REF_MEAN_ABS
        ok &= deterministic and matches
        print(
            f"{prefix} name={name} table={tuple(table.shape)} bound={bound} "
            f"deterministic={deterministic} vs_ref max_abs={max_abs:.4g} "
            f"mean_abs={mean_abs:.4g} matches_ref={matches} {ms:.3f} ms/iter"
        )

    for left, right in (
        ("WIDE", "NARROW"),
        ("WIDE", "WIDE_BOUND_N"),
        ("WIDE_BOUND_N", "NARROW"),
        ("WIDE", "WIDE_NEG"),
        ("WIDE", "REPLAY_VIEW"),
        ("REPLAY_VIEW", "NARROW"),
    ):
        if left in results and right in results:
            equal = torch.equal(results[left], results[right])
            max_abs, mean_abs = diff(results[left], results[right])
            print(
                f"{prefix} pair {left} vs {right} bitwise_equal={equal} "
                f"max_abs={max_abs:.4g} mean_abs={mean_abs:.4g}"
            )
            ok &= equal
        else:
            ok = False
            print(f"{prefix} pair {left} vs {right} bitwise_equal=MISSING")

    # Informational only: the vendor's window semantics are not known, so the
    # pair is never compared with the reference and never touches ``ok``.
    try:
        wide_win = launch(op, k, v, q, wide, WIDE_COLUMNS, ctx_lens, WINDOW)
        sync()
        narrow_win = launch(op, k, v, q, narrow, longest, ctx_lens, WINDOW)
        sync()
        win_equal = torch.equal(wide_win, narrow_win)
    except Exception as exc:
        win_equal = f"ERROR {first_line(exc)}"
    print(
        f"KLX_AB_WINDOW layout={layout} shape={q_heads}/{kv_heads} "
        f"batch={len(ctx_lens)} bitwise_equal={win_equal}"
    )
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--iters", type=int, default=100)
    args = ap.parse_args()
    iters = args.iters if not args.self_test else min(args.iters, 5)

    if args.self_test:
        device = torch.device("cpu")
        op = stand_in
        sync = no_sync
    else:
        import sgl_kernel  # noqa: F401  (registers torch.ops.sgl_kernel.*)

        if not torch.cuda.is_available():
            sys.exit("KLX_AB no CUDA-compat device visible")
        device = torch.device("cuda")
        op = torch.ops.sgl_kernel.klx_attention_decode.default
        sync = torch.cuda.synchronize

    print(
        f"KLX_AB setup self_test={args.self_test} device={device} "
        f"page={PAGE} head_dim={HEAD_DIM} kv_tokens={KV_TOKENS} "
        f"wide_columns={WIDE_COLUMNS} layouts={list(LAYOUTS)} "
        f"shapes={SHAPES} batches={BATCHES} dtype=bf16 iters={iters}"
    )
    ok = True
    for q_heads, kv_heads in SHAPES:
        for ctx_lens in BATCHES:
            for layout in LAYOUTS:
                ok &= run_cell(
                    op, sync, device, q_heads, kv_heads, ctx_lens, iters, layout
                )
    print(f"KLX_AB_SUMMARY ok={ok}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
