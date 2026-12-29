# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-process built-in SRT reference using the same checkpoint views."""

import argparse
import logging
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--attention-backend", default="triton")
    parser.add_argument("--port", type=int, default=8112)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--tool-idle-units", type=int, default=3)
    parser.add_argument("--followup-min-odds", type=float, default=19.0)
    parser.add_argument("--graph", action="store_true")
    parser.add_argument(
        "--probe",
        choices=("runtime", "runners", "audio", "realtime"),
        default="runners",
    )
    opts = parser.parse_args()
    opts.max_sessions = 1
    os.environ.pop("SGLANG_PLATFORM", None)
    os.environ["SGLANG_PLUGINS"] = "native-reference-only"
    logging.basicConfig(level=logging.INFO)
    from sglang_fl.duplex.runtime import start

    if opts.probe != "realtime":
        start(opts, native=True)
        return
    # Test-only, loopback comparison. Production ServeBackend always requires FL.
    import torch
    from sglang_fl.duplex.runtime import activate

    facts = activate(native=True)
    if facts["device"] != "cuda:0":
        raise RuntimeError("reference run requires a single built-in CUDA device")
    opts.host = "127.0.0.1"
    torch.manual_seed(opts.seed)
    from sglang_fl.duplex.server import serve

    serve(opts, facts)


if __name__ == "__main__":
    main()
