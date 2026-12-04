# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from sglang.srt.mem_cache.hybrid_cache import hybrid_pool_assembler as assembly
from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool, HybridLinearKVPool
from sglang.srt.runtime_context import get_disagg, get_exec, get_memory


def _decode_radix_cache_enabled():
    config = get_disagg()
    return (
        config.disaggregation_mode == "decode"
        and config.disaggregation_decode_enable_radix_cache
    )


def _decode_mamba_ratio(original, configurator):
    if (
        configurator.mambaish_config is not None
        and _decode_radix_cache_enabled()
        and not get_exec().mamba.enable_mamba_extra_buffer
    ):
        return 1
    return original(configurator)


class _DecodeHybridDsaStrategy(assembly._DsaStrategy):
    """Assemble token and index tiers; recurrent state comes from P handoff."""

    def matches(self, kvcache, components):
        return (
            isinstance(kvcache, HybridLinearKVPool)
            and isinstance(kvcache.full_kv_pool, DSATokenToKVPool)
            and components == {assembly.ComponentType.FULL}
            and _decode_radix_cache_enabled()
        )

    build_direct_linker_pool_group = assembly.StackStrategy.build_direct_linker_pool_group

    def build(
        self,
        *,
        cache,
        kvcache,
        params,
        server_args,
        load_cache_event,
        storage_backend=None,
        storage_backend_extra_config=None,
        prefetch_threshold=256,
        model_name=None,
        enable_storage_metrics=False,
    ):
        mapping = assembly._stage_local_layer_mapping(
            kvcache.full_attention_layer_id_mapping, kvcache.start_layer
        )
        (mamba_info,) = params.req_to_token_pool.mamba_pool.get_device_pool_infos()
        target_layers = set(mapping) | {
            layer - kvcache.start_layer for layer in mamba_info.layer_ids
        }
        layer_count = max(target_layers) + 1
        config = assembly.prepare_host_pool_config(
            decls=kvcache.host_pool_decls(),
            full_layer_mapping=mapping,
            transfer_layer_id_max=layer_count,
            transfer_page_size=params.page_size,
            packed_draft_device_pools=params.mtp_draft_device_pools,
        )
        memory = get_memory()
        root, *dependencies = config.pools
        pool = root.decl.device_pool
        root_size = None
        if memory.hicache_size > 0:
            buffer_info = pool.get_device_pool_infos()[0].buffer_info
            root_bytes = (
                pool.kv_cache_dim * buffer_info.dtype.itemsize
                * len(set(root.layer_mapping.values()))
            )
            dependency_bytes = sum(
                item.decl.storage_info.bytes_per_token_per_layer
                * len(set(item.layer_mapping.values()))
                for item in dependencies
            )
            root_size = memory.hicache_size * root_bytes / (root_bytes + dependency_bytes)
        root_host = assembly.build_kv_host_pool(
            kv_pool=pool,
            page_size=config.transfer_page_size,
            host_size=root_size,
            mtp_draft_device_pools=root.packed_draft_device_pools,
        )
        host_group = assembly.HostPoolGroup(
            assembly._build_pool_entries(config=config, root_host_pool=root_host)
        )
        controller = assembly.HybridCacheController(
            params.token_to_kv_pool_allocator,
            host_group,
            config.transfer_page_size,
            params.tp_cache_group,
            load_cache_event=load_cache_event,
            attn_cp_group=params.attn_cp_cache_group,
            attn_tp_group=params.attn_tp_cache_group,
            pp_group=params.pp_cache_group,
            write_policy=memory.hicache_write_policy,
            io_backend=memory.hicache_io_backend,
            storage_backend=storage_backend,
            prefetch_threshold=prefetch_threshold,
            model_name=model_name,
            storage_backend_extra_config=storage_backend_extra_config,
            transfer_layer_id_max=layer_count,
            enable_storage_metrics=enable_storage_metrics,
            host_memory_mode=memory.hicache_host_memory_mode,
        )
        return assembly.StackBuildResult(
            host_pool_group=host_group,
            cache_controller=controller,
            component_host_pools={
                assembly.ComponentType.FULL: host_group.get_pool(assembly.PoolName.KV),
            },
            sidecars=[
                item.decl.sidecar_spec() for item in config.pools if not item.decl.is_primary
            ],
            pools_desc=" + ".join(item.decl.pool_name.value.upper() for item in config.pools),
            pool_declarations=tuple(item.decl for item in config.pools),
        )


def setup_decode_hicache() -> None:
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    from sglang.srt.utils import is_musa

    if not is_musa():
        return
    assembly.register_stack_strategy(_DecodeHybridDsaStrategy())
    HookRegistry.register(
        "sglang.srt.mem_cache.kv_cache_configurator.KVCacheConfigurator._calculate_mamba_ratio",
        _decode_mamba_ratio,
        HookType.AROUND,
    )
