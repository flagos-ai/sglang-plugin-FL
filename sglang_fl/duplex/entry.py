# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""SGLang 1.0 ServeBackend, intentionally absent from automatic routing."""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path


def make_backend():
    from sglang.cli.serve_backends import SERVE_BACKEND_API_VERSION, ServeBackend

    return ServeBackend(api_version=SERVE_BACKEND_API_VERSION, run=_run)


def _run(request):
    parser = argparse.ArgumentParser(prog="sglang serve --model-type fl-duplex")
    parser.add_argument("model", nargs="?")
    parser.add_argument("--model-path", type=Path)
    parser.add_argument(
        "--served-model-name", help="Model identifier advertised by /v1/realtime"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--attention-backend", default="triton")
    parser.add_argument(
        "--greedy",
        action="store_true",
        help="Greedy Thinker decisions (always enabled for 5.5), sampled 25 Hz speech",
    )
    parser.add_argument(
        "--graph",
        action=argparse.BooleanOptionalAction,
        help="Capture each SRT decoder separately",
    )
    parser.add_argument(
        "--unit-prefill-graph",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="With --graph, capture exact media and short Talker prefill shapes on the slotted model",
    )
    parser.add_argument(
        "--synthesis-graph",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="With --graph, replay fixed DiT/HiFT shapes for causal synthesis",
    )
    parser.add_argument(
        "--duplex-overlap",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Interleave the slotted model's Talker and non-spoken decoding on separate device streams",
    )
    parser.add_argument(
        "--dit-projections",
        choices=("native", "fused"),
        default=None,
        help="5.5 defaults to fused QKV after prompt setup.",
    )
    parser.add_argument(
        "--codec-burst",
        type=int,
        choices=(1, 2, 3, 4),
        help="Codec launches per non-spoken step during concurrent decoding only",
    )
    parser.add_argument(
        "--playout-reserve-ms",
        type=int,
        default=40,
        choices=(0, 40, 80, 120, 160, 200),
        help="Server-side first-block pacing reserve. Adds to time to first sound.",
    )
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--max-sessions", type=int, choices=(1, 2, 4, 8), default=1)
    parser.add_argument(
        "--followup-min-odds",
        type=float,
        default=19.0,
        help="4.5 only. Required CALL versus STOP likelihood ratio for additional actions",
    )
    parser.add_argument(
        "--tool-idle-units",
        type=int,
        default=3,
        help="4.5 only. One extra model tool decision after this many quiet units. Zero disables it.",
    )
    parser.add_argument("--probe", choices=("runtime", "runners", "audio"))
    parser.add_argument(
        "--teacher",
        type=Path,
        help="Use native reference tokens in the paired decoder diagnostic",
    )
    parser.add_argument("--report", type=Path, help="Write a JSON diagnostic report")
    parser.add_argument(
        "--trace-dir",
        type=Path,
        default=os.environ.get("FL_DUPLEX_TRACE_DIR"),
        help="Optional private directory for local benchmark timings and token IDs",
    )
    opts = parser.parse_args(request.argv)
    if opts.trace_dir is not None and not opts.trace_dir.is_dir():
        parser.error("--trace-dir must be an existing directory")
    if not 1.0 <= opts.followup_min_odds <= 10000:
        parser.error("--followup-min-odds must be in [1, 10000]")
    if not 0 <= opts.tool_idle_units <= 30:
        parser.error("--tool-idle-units must be in [0, 30]")
    if opts.graph is None:
        opts.graph = opts.probe is None
    if opts.teacher is not None and opts.probe != "runners":
        parser.error("--teacher applies only to --probe runners")
    path = opts.model_path or opts.model or request.model_path
    if not path or not Path(path).is_dir():
        parser.error("a local MiniCPM-o 4.5 or 5.5 model directory is required")
    opts.model_path = Path(path).resolve()
    logging.basicConfig(level=logging.INFO)
    from .runtime import start

    start(opts)
