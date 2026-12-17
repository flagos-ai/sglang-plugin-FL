"""Compare the moved #10 and #33 routes with the pinned native implementations."""

import argparse
from importlib.util import find_spec
import json
from pathlib import Path

import torch
import torch_musa  # noqa: F401
from torch_musa.musa_graph import MUSAGraph, graph

from sglang.srt.layers.quantization.fp8_kernel import sgl_per_token_group_quant_8bit
from sglang_fl import glm52_custom_batch, glm52_prefill_batch


def check_bmm(generator):
    cases = []
    for k, n in ((192, 512), (512, 256)):
        pitch = k + 64 if k == 192 else k
        x = torch.randn((2048, 64, pitch), generator=generator).to("musa", torch.bfloat16) * 0.125
        a = x[..., :k].transpose(0, 1)
        weight = torch.randn((64, n, k), generator=generator).to("musa", torch.bfloat16) * 0.125
        for contiguous in (False, True):
            b = weight.transpose(1, 2)
            if contiguous:
                b = b.contiguous()
            expected = torch.bmm(a, b)
            assert glm52_prefill_batch.supports_bmm(a, b)
            actual = glm52_prefill_batch.tiled_bmm(a, b)
            assert actual.dtype == expected.dtype and actual.stride() == expected.stride()
            torch.testing.assert_close(actual, expected, atol=0.015625, rtol=0.015625)
            stream = torch.musa.Stream()
            stream.wait_stream(torch.musa.current_stream())
            capture = MUSAGraph()
            with graph(capture, stream=stream):
                replayed = glm52_prefill_batch.tiled_bmm(a, b)
            capture.replay()
            torch.musa.synchronize()
            torch.testing.assert_close(replayed, expected, atol=0.015625, rtol=0.015625)
            cases.append({"k": k, "n": n, "contiguous_weight": contiguous, "graph_replay": True})
    return cases


def scales(x, column_major):
    rows, columns = x.shape
    if column_major:
        return torch.empty((columns // 128, rows), dtype=torch.float32, device=x.device).t()
    return torch.empty((rows, columns // 128), dtype=torch.float32, device=x.device)


def check_quant(generator):
    native = sgl_per_token_group_quant_8bit
    data = [(f"batch_{rows}", torch.randn((rows, 6144), generator=generator).to("musa", torch.bfloat16))
            for rows in (8, 16, 24, 32)]
    edge = torch.tensor([448.0, 1.0625, -1.0625, 0.0009765625, -0.0009765625, 0.0] + [0.0] * 122)
    data.append(("rounding_boundary", torch.cat((torch.zeros_like(edge), edge)).repeat(32, 24).to("musa", torch.bfloat16)))
    cases = []
    for name, x in data:
        for column_major in (False, True):
            expected, actual = [torch.empty_like(x, dtype=torch.float8_e4m3fn) for _ in range(2)]
            reference_scales, actual_scales = [scales(x, column_major) for _ in range(2)]
            native(x, expected, reference_scales, 128, 1e-10, -448.0, 448.0, enable_v2=True)
            assert glm52_custom_batch.supports_quant(x, actual, actual_scales)
            glm52_custom_batch.quant_v2(native, x, actual, actual_scales, 128, 1e-10,
                                        -448.0, 448.0, enable_v2=True)
            torch.testing.assert_close(actual.view(torch.uint8), expected.view(torch.uint8), rtol=0, atol=0)
            torch.testing.assert_close(actual_scales, reference_scales, rtol=2e-7, atol=0)
            cases.append({"case": name, "column_major": column_major, "fp8_bytes_match": True})
    assert "quant-v2" in glm52_custom_batch.HITS
    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.musa.set_device(0)
    torch.set_num_threads(2)
    for module in ("glm52_prefill_bmm", "glm52_group_quant_musa"):
        assert find_spec(f"flag_gems.ops.{module}") is None
    generator = torch.Generator().manual_seed(101)
    result = {"bmm": check_bmm(generator), "group_quant_v2": check_quant(generator)}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("GLM52_MIGRATED_10_33_OK", flush=True)
