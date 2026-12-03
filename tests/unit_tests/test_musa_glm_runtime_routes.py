# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from sglang_fl.dispatch.backends.vendor.mthreads.patches.fp8_eager_prefill_moe import (
    _is_glm_eager_prefill,
)


@pytest.mark.parametrize(
    "architecture,draft,role,eligible",
    [
        ("Glm5NextForConditionalGeneration", False, "prefill", True),
        ("Glm5NextForConditionalGeneration", False, "null", True),
        ("Glm5NextForConditionalGeneration", False, "decode", False),
        ("Glm5NextForConditionalGenerationNextN", True, "null", True),
        ("Glm5NextForConditionalGenerationNextN", True, "decode", False),
        ("DeepseekV32ForCausalLM", False, "prefill", False),
    ],
)
def test_global_moe_provider_scope(architecture, draft, role, eligible):
    runner = SimpleNamespace(
        is_draft_worker=draft,
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(architectures=[architecture]),
        ),
    )
    assert _is_glm_eager_prefill(runner, role) is eligible


@pytest.mark.parametrize("physical", (True, False))
def test_short_kpool_paged_metadata_replay(physical):
    torch = pytest.importorskip("torch")
    if not hasattr(torch, "musa") or not torch.musa.is_available():
        pytest.skip("MUSA required")
    from sglang_fl.dispatch.backends.vendor.mthreads.patches._short_paged_indices import (
        write_short_paged_indices,
    )

    table = torch.arange(21, dtype=torch.int32, device="musa").reshape(3, 7) * 3
    rows = torch.empty(5, dtype=torch.int64, device="musa")
    lengths = torch.empty(5, dtype=torch.int32, device="musa")
    result = torch.empty((5, 8), dtype=torch.int32, device="musa")
    cases = [
        ([0, 2, -1, 3, 0], [5, 9, 2, 3, 0]),
        ([1, 0, 2, 1, 2], [0, 1, 5, 3, 4]),
    ]
    rows.copy_(torch.tensor(cases[0][0]))
    lengths.copy_(torch.tensor(cases[0][1], dtype=torch.int32))
    write_short_paged_indices(table, rows, lengths, 5, result, physical=physical)
    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph):
        write_short_paged_indices(table, rows, lengths, 5, result, physical=physical)
    for request_ids, visible in cases:
        rows.copy_(torch.tensor(request_ids))
        lengths.copy_(torch.tensor(visible, dtype=torch.int32))
        table.add_(11)
        result.fill_(773)
        graph.replay()
        page_table = table.cpu()
        expected = [
            [
                (
                    (int(page_table[req, col]) if physical else col)
                    if 0 <= req < 3 and col < min(5, count)
                    else -1
                )
                for col in range(8)
            ]
            for req, count in zip(request_ids, visible)
        ]
        assert result.cpu().tolist() == expected
