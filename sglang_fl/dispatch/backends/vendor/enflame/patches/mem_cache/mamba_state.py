"""Keep Mamba slot clearing on the portable per-tensor path on GCU.

``MambaPool.clear_slots`` / ``copy_from`` use fused Triton slot kernels when
``_should_fuse_slot_ops()`` is true.  Those kernels are fragile on GCU: the
2-D grid with masked stores silently misses slot clears under some Triton
builds (observed with flagtree d8ca7a9e on GCU400), leaving stale mamba state
that leaks tokens between concurrent requests.  Route all GCU devices through
sglang's portable per-tensor path instead (the behavior of
``SGLANG_DISABLE_FUSED_MAMBA_SLOT_OPS=1``).  Slot clears run once per newly
allocated request.
"""


def should_fuse_slot_ops_gcu(original, self) -> bool:
    return False


# ---------------------------------------------------------------------------
# Patch registration
# ---------------------------------------------------------------------------

def patch_mamba_state():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.mem_cache.memory_pool.MambaPool._should_fuse_slot_ops",
        should_fuse_slot_ops_gcu,
        HookType.AROUND,
    )
