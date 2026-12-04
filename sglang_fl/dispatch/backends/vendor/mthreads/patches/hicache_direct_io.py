"""Expose the MUSA KV-cache IO operators to the stock HiCache pools."""


def apply_hicache_direct_io_patch() -> None:
    try:
        from sglang.srt.mem_cache.pool_host import dsa, mamba, mla
    except ModuleNotFoundError as exc:
        # Older SGLang releases did not split the host pools into this package.
        if exc.name == "sglang.srt.mem_cache.pool_host":
            return
        raise

    from sgl_kernel import kvcacheio

    from ._hicache_d2h_2d import wrap_page_first_direct_d2h
    from .hicache_host_alloc import registered_host_geometry

    # Stock SGLang only imports these bindings for CUDA, HIP or XPU. The
    # installed sgl-kernel MUSA extension implements the same copy contract.
    for pool in (mla, dsa, mamba):
        for name in (
            "transfer_kv_direct",
            "transfer_kv_all_layer_direct_lf_pf",
            "transfer_kv_per_layer_direct_pf_lf",
        ):
            if not hasattr(pool, name):
                setattr(pool, name, getattr(kvcacheio, name))

    for pool in (mla, dsa):
        pool.transfer_kv_all_layer_direct_lf_pf = wrap_page_first_direct_d2h(
            pool.transfer_kv_all_layer_direct_lf_pf, registered_host_geometry
        )
