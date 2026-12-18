# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU-only checks against SGLang's real platform interface."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("sglang")

from sglang.srt.platforms.interface import SRTPlatform
from sglang_fl.platform import PlatformFL


def platform_for(monkeypatch, vendor, device):
    info = SimpleNamespace(
        vendor_name=vendor, device_type=device, device_count=2, dispatch_key="CUDA"
    )
    monkeypatch.setattr("sglang_fl.utils.get_device_info", lambda: info)
    return PlatformFL()


@pytest.mark.skipif(not hasattr(SRTPlatform, "capabilities"), reason="1.0 API")
def test_cuda_capabilities_do_not_leak_to_cuda_alias(monkeypatch):
    from sglang.srt.platforms.cuda import CudaSRTPlatform

    cuda = platform_for(monkeypatch, "nvidia", "cuda")
    alias = platform_for(monkeypatch, "metax", "cuda")
    assert cuda.supports_speculative_algorithm("EAGLE")
    assert not cuda.supports_speculative_algorithm("DFLASH")
    assert not alias.supports_speculative_algorithm("EAGLE")
    assert cuda.support_mamba_cache_extra_buffer()
    assert not alias.support_mamba_cache_extra_buffer()
    assert cuda.capabilities == CudaSRTPlatform.capabilities
    assert alias.capabilities.graph_capture
    assert not alias.capabilities.supports_pynccl
    assert not alias.capabilities.hicache_device_kernels
    assert not alias.capabilities.piecewise_graph
    assert all(cuda.get_kv_pool_cls(kind=k) is None for k in ("mha", "mla", "dsa"))


def test_cuda_memory_and_identity_queries(monkeypatch):
    cuda = platform_for(monkeypatch, "nvidia", "cuda")
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 4096)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda i: SimpleNamespace(uuid=f"id{i}")
    )
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i: f"gpu{i}")
    assert cuda.get_current_memory_usage(torch.device("cuda:1")) == 4096
    assert cuda.get_device_uuid(1) == "id1"
    assert cuda.get_device_name(1) == "gpu1"


@pytest.mark.skipif(not hasattr(SRTPlatform, "capabilities"), reason="1.0 API")
def test_one_visible_device_reindexes_and_restores(monkeypatch):
    import os

    cuda = platform_for(monkeypatch, "nvidia", "cuda")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5,3")
    with cuda.reindex_device_id(1) as device_id:
        assert device_id == 0
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "3"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "5,3"
