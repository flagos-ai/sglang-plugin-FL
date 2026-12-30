# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import numpy as np
import pytest

from sglang_fl.duplex.frame_stack import FrameStack, stack_frames


def color(i):
    return (30 + i * 3, 180 - i * 2, 79)


def frames(count):
    return [np.full((112, 112, 3), color(i), np.uint8) for i in range(count)]


@pytest.mark.parametrize(
    "count,rows,cols", [(1, 0, 0), (2, 1, 1), (5, 2, 2), (60, 8, 8)]
)
def test_ordered_bounded_collage(count, rows, cols):
    source = frames(count)
    output = stack_frames(source)
    assert isinstance(output, FrameStack)
    assert output.count == count
    assert output.images[0] is source[0]
    if count == 1:
        assert len(output.images) == 1
        return
    assert len(output.images) == 2
    grid = output.images[1]
    height, width, channels = grid.shape
    assert channels == 3
    assert max(height, width) <= 1280
    assert height * width <= 1280 * 720
    cell_h = (height - (rows - 1) * 6) // rows
    cell_w = (width - (cols - 1) * 6) // cols
    assert cell_h > 0 and cell_w > 0
    for index in range(count - 1):
        row, col = divmod(index, cols)
        assert tuple(
            grid[row * (cell_h + 6) + cell_h // 2, col * (cell_w + 6) + cell_w // 2]
        ) == color(index + 1)


def test_reject_invalid_stacks():
    for source in (
        [],
        frames(61),
        [np.zeros((2, 2, 3), np.float32)],
        [frames(1)[0], np.zeros((2, 2, 3), np.uint8)],
    ):
        with pytest.raises(ValueError):
            stack_frames(source)


def test_multiframe_visual_prefill_preserves_two_spans():
    torch = pytest.importorskip("torch")
    from sglang_fl.duplex.slots import SlotDialog

    class Markers(dict):
        def responses(self, inbox):
            assert inbox == []
            return [71, 72]

    names = (
        "unit",
        "user_video_slot",
        "image",
        "/image",
        "/user_video_slot",
        "user_audio_slot",
        "/user_audio_slot",
        "ai_spoken_slot",
    )
    markers = Markers(zip(names, range(1, 9), strict=True))

    class Queue:
        length = 100
        canvas_pos = 29

        def push(self, ids, embeddings, canvas=None):
            self.ids, self.embeddings, self.axes = ids, embeddings, canvas
            return "result"

    queue = Queue()
    thinker = SimpleNamespace(
        ids=lambda ids: torch.tensor(ids),
        embed=lambda ids: torch.zeros(len(ids), 4),
    )
    dialog = SimpleNamespace(
        m=markers,
        q=queue,
        pair=SimpleNamespace(thinker=thinker),
        engine=SimpleNamespace(device="cpu"),
        inbox=[],
        acknowledge=lambda before, after: (before, after),
    )

    features = torch.full((10, 4), 101.0)
    first = torch.full((6, 4), 201.0)
    second = torch.full((4, 4), 202.0)
    actual = SlotDialog.prefill(dialog, features, [(first, 2, 3), (second, 2, 2)])
    expected = (
        [1, 2, 3] + [0] * 6 + [4, 3] + [0] * 4 + [4, 5, 6] + [0] * 10 + [7, 71, 72, 8]
    )
    assert queue.ids.tolist() == expected
    assert actual == ("result", (129, 131), len(expected))
    assert torch.equal(queue.embeddings[3:9], first)
    assert torch.equal(queue.embeddings[11:15], second)
    assert torch.equal(queue.embeddings[18:28], features)
    positions, next_pos = queue.axes
    # Prefix 29,30; image 1 base 31; image 2 base 35; text resumes at 38.
    expected_t = [29, 30] + [31] * 8 + [35] * 6 + list(range(38, 54))
    expected_h = [
        29,
        30,
        30,
        31,
        31,
        31,
        32,
        32,
        32,
        33,
        34,
        35,
        35,
        36,
        36,
        37,
    ] + list(range(38, 54))
    expected_w = [
        29,
        30,
        30,
        31,
        32,
        33,
        31,
        32,
        33,
        34,
        34,
        35,
        36,
        35,
        36,
        37,
    ] + list(range(38, 54))
    assert positions.tolist() == [expected_t, expected_h, expected_w]
    assert next_pos == 54
