# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Native high-refresh input: first frame plus a chronological collage."""

from dataclasses import dataclass
from math import ceil, sqrt
import numpy as np

MAX_STACK_FRAMES = 60
MAX_COLLAGE_PIXELS = 1280 * 720
MAX_COLLAGE_DIM = 1280
SEPARATOR = 6


@dataclass(frozen=True)
class FrameStack:
    images: tuple
    count: int


def _layout(count, width, height):
    def distance(rows, cols):
        return abs(
            (cols * width + (cols - 1) * SEPARATOR)
            / (rows * height + (rows - 1) * SEPARATOR)
            - 1
        )

    if count == 4:
        return 2, 2
    if count in (2, 3):
        row, col = distance(1, count), distance(count, 1)
        if count == 2 and row == col:
            return (1, 2) if width >= height else (2, 1)
        return (count, 1) if col < row else (1, count)
    if count <= 1:
        return 1, 1
    # Checkpoint-native layout is retained through five camera frames.
    # Beyond this, use a bounded aspect-aware grid rather than an
    # arbitrarily long strip that cannot pass the original image encoder.
    # Minimize distortion, then unused cells; every frame has one cell.
    return min(
        ((ceil(count / c), c) for c in range(1, count + 1)),
        key=lambda rc: (distance(*rc), rc[0] * rc[1] - count),
    )


def stack_frames(frames):
    from PIL import Image

    if not 1 <= len(frames) <= MAX_STACK_FRAMES:
        raise ValueError("invalid frame count")
    first = frames[0]
    if any(
        frame.ndim != 3
        or frame.shape != first.shape
        or frame.shape[2] != 3
        or min(frame.shape[:2]) < 1
        or frame.dtype != np.uint8
        for frame in frames
    ):
        raise ValueError("expected same-sized RGB uint8 frames")
    if len(frames) == 1:
        return FrameStack((frames[0],), 1)
    tail = frames[1:]
    height, width = tail[0].shape[:2]
    rows, cols = _layout(len(tail), width, height)
    # For <=5 inputs retain the checkpoint's original 6-pixel separators
    # and full-sized cells. Extended stacks compact before allocating the
    # collage. At most MAX_COLLAGE_PIXELS RGB pixels in the extended grid.
    if len(tail) > 4:
        fit = min(
            1.0,
            (MAX_COLLAGE_DIM - (cols - 1) * SEPARATOR) / (cols * width),
            (MAX_COLLAGE_DIM - (rows - 1) * SEPARATOR) / (rows * height),
            sqrt(MAX_COLLAGE_PIXELS / (rows * cols * width * height)),
        )
        width, height = max(1, int(width * fit)), max(1, int(height * fit))
        while (cols * width + (cols - 1) * SEPARATOR) * (
            rows * height + (rows - 1) * SEPARATOR
        ) > MAX_COLLAGE_PIXELS:
            if width > 1 and (width >= height or height == 1):
                width -= 1
            elif height > 1:
                height -= 1
            else:
                raise ValueError("collage bound exceeded")
    canvas = Image.new(
        "RGB",
        (cols * width + (cols - 1) * SEPARATOR, rows * height + (rows - 1) * SEPARATOR),
        (0, 0, 0),
    )
    for i, frame in enumerate(tail):
        row, col = divmod(i, cols)
        original = Image.fromarray(frame)
        scale = min(width / original.width, height / original.height)
        size = (
            max(1, round(original.width * scale)),
            max(1, round(original.height * scale)),
        )
        img = original.resize(size, Image.Resampling.BICUBIC)
        cell = Image.new("RGB", (width, height), (255, 255, 255))
        cell.paste(img, ((width - size[0]) // 2, (height - size[1]) // 2))
        canvas.paste(cell, (col * (width + SEPARATOR), row * (height + SEPARATOR)))
    return FrameStack((frames[0], np.array(canvas, copy=True)), len(frames))
