import ctypes
import importlib.util
import random
import sys
import types
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch


def _load_patch():
    path = (
        Path(__file__).resolve().parents[2]
        / "sglang_fl/dispatch/backends/vendor/mthreads/patches/_hicache_d2h_2d.py"
    )
    spec = importlib.util.spec_from_file_location("musa_hicache_d2h_2d", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


copy_2d = _load_patch()


class PageRunTests(unittest.TestCase):
    def assert_plan_bytes(self, src_pages, dst_pages):
        rng = random.Random(300)
        width, layers = 63, 12
        dst_pitch = width * layers
        planes = [
            ctypes.create_string_buffer(
                rng.getrandbits((max(src_pages) + 1) * width * 8).to_bytes(
                    (max(src_pages) + 1) * width, "little"
                )
            )
            for _ in range(layers)
        ]
        count = (max(dst_pages) + 1) * dst_pitch
        reference = ctypes.create_string_buffer(count)
        candidate = ctypes.create_string_buffer(count)
        ctypes.memset(reference, 0xA7, count)
        ctypes.memset(candidate, 0xA7, count)
        ref_ptr = ctypes.addressof(reference)
        cand_ptr = ctypes.addressof(candidate)
        runs, remaining = copy_2d._page_runs(
            src_pages, dst_pages, width, dst_pitch, 128 * dst_pitch
        )
        for src_page, dst_page in zip(src_pages, dst_pages):
            for layer, plane in enumerate(planes):
                ctypes.memmove(
                    ref_ptr + dst_page * dst_pitch + layer * width,
                    ctypes.addressof(plane) + src_page * width,
                    width,
                )
        for offset, rows, src_step, dst_step in runs:
            for layer, plane in enumerate(planes):
                dst = cand_ptr + dst_pages[offset] * dst_pitch + layer * width
                src = ctypes.addressof(plane) + src_pages[offset] * width
                for row in range(rows):
                    ctypes.memmove(
                        dst + row * dst_step * dst_pitch,
                        src + row * src_step * width,
                        width,
                    )
        for offset in remaining:
            for layer, plane in enumerate(planes):
                ctypes.memmove(
                    cand_ptr + dst_pages[offset] * dst_pitch + layer * width,
                    ctypes.addressof(plane) + src_pages[offset] * width,
                    width,
                )
        self.assertEqual(reference.raw, candidate.raw)
        self.assertEqual(sum(r.count for r in runs) + len(remaining), len(src_pages))
        return runs, remaining

    def test_contiguous_and_interleaved_bytes(self):
        src = list(range(20, 314))
        dst = list(range(70, 364))
        runs, remaining = self.assert_plan_bytes(src, dst)
        self.assertEqual((runs, remaining), ([(0, 294, 1, 1)], []))
        runs, remaining = self.assert_plan_bytes(
            list(range(2, 590, 2)), list(range(7, 889, 3))
        )
        self.assertEqual((runs, remaining), ([(0, 294, 2, 3)], []))

    def test_fragmented_mapping_and_scalar_tail(self):
        rng = random.Random(29)
        src = [19, 20, 21, 22] + rng.sample(range(61, 900), 290)
        dst = [37, 38, 39, 40] + rng.sample(range(61, 900), 290)
        runs, remaining = self.assert_plan_bytes(src, dst)
        self.assertEqual(runs[0], (0, 4, 1, 1))
        self.assertGreater(len(remaining), 0)

    def test_duplicate_either_side_and_unsupported_pitch(self):
        for src, dst in (
            ([2, 2, 3], [4, 5, 6]),
            ([2, 3, 4], [4, 4, 6]),
            ([2, 3, 4], [4, 6, 8]),
        ):
            self.assertEqual(copy_2d._page_runs(src, dst, 64, 768, 1000), ([], [0, 1, 2]))


class MockTensor:
    def __init__(self, device, shape, dtype, pointer=1, values=None, pinned=False):
        self.device = device
        self.shape = shape
        self.ndim = len(shape)
        self.dtype = dtype
        self.pointer = pointer
        self.values = values
        self.pinned = pinned

    def stride(self, dim):
        stride = 1
        for length in self.shape[dim + 1 :]:
            stride *= length
        return stride

    def is_contiguous(self):
        return True

    def element_size(self):
        return 1

    def numel(self):
        return self.shape[0]

    def __getitem__(self, index):
        values = self.values[index]
        return MockTensor(self.device, (len(values),), self.dtype, values=values)

    def tolist(self):
        return list(self.values)

    def is_pinned(self, device):
        return self.pinned

    def data_ptr(self):
        return self.pointer


class DispatchTests(unittest.TestCase):
    def setUp(self):
        cpu = types.SimpleNamespace(type="cpu", index=None)
        musa = types.SimpleNamespace(type="musa", index=0)
        self.src = [
            MockTensor(musa, (28, 4), "torch.uint8", pointer=4096 * (i + 1))
            for i in range(2)
        ]
        self.dst = [MockTensor(cpu, (8, 2, 4, 4), "torch.uint8", 16384, pinned=True)]
        self.si = MockTensor(cpu, (12,), "torch.int64", values=list(range(4, 16)))
        self.di = MockTensor(cpu, (12,), "torch.int64", values=list(range(8, 20)))
        self.original_calls = []
        self.backend = types.SimpleNamespace(
            copy=unittest.mock.Mock(),
            max_pitch=lambda device: 8192,
            is_capturing=lambda stream: False,
        )
        torch = types.SimpleNamespace(
            musa=types.SimpleNamespace(
                current_device=lambda: 0,
                current_stream=lambda: types.SimpleNamespace(musa_stream=83),
            ),
        )
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(sys.modules, {"torch": torch}))
        stack.enter_context(patch.object(copy_2d, "_musa_copy_api", return_value=self.backend))
        self.transfer = copy_2d.wrap_page_first_direct_d2h(self.native)

    def native(self, *args):
        self.original_calls.append(args)

    def test_addresses_and_stream(self):
        self.transfer(self.src, self.dst, self.si, self.di, 4)
        self.assertEqual(
            self.backend.copy.call_args_list,
            [
                unittest.mock.call(16384 + 2 * 32, 32, 4096 + 16, 16, 16, 3, 83),
                unittest.mock.call(16384 + 2 * 32 + 16, 32, 8192 + 16, 16, 16, 3, 83),
            ],
        )
        self.assertEqual(self.original_calls, [])
        self.assertIs(copy_2d.wrap_page_first_direct_d2h(self.transfer), self.transfer)

    def test_partial_submission_failure_propagates(self):
        self.backend.copy.side_effect = [None, RuntimeError("MUSA copy failure")]
        with self.assertRaisesRegex(RuntimeError, "MUSA copy failure"):
            self.transfer(self.src, self.dst, self.si, self.di, 4)
        self.assertEqual(self.backend.copy.call_count, 2)
        self.assertEqual(self.original_calls, [])

    def test_non_musa_and_capture_and_duplicate_slot_dispatch_to_native(self):
        old_device = self.src[0].device
        self.src[0].device = types.SimpleNamespace(type="cuda", index=0)
        self.transfer(self.src, self.dst, self.si, self.di, 4)
        self.src[0].device = old_device
        self.backend.is_capturing = lambda stream: True
        self.transfer(self.src, self.dst, self.si, self.di, 4)
        self.backend.is_capturing = lambda stream: False
        self.di.values = list(range(8, 16)) + list(range(12, 16))
        self.transfer(self.src, self.dst, self.si, self.di, 4)
        self.assertEqual(len(self.original_calls), 3)
        self.backend.copy.assert_not_called()

    def test_unaligned_inner_page_falls_back(self):
        self.si.values[3] = 27
        self.transfer(self.src, self.dst, self.si, self.di, 4)
        self.assertEqual(len(self.original_calls), 1)
        self.backend.copy.assert_not_called()


if __name__ == "__main__":
    unittest.main()
