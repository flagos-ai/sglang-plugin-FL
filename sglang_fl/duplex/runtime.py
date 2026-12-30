# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Worker bootstrap. Run before constructing any model, including in a child."""

from __future__ import annotations

import importlib.metadata as metadata
import json
import logging
import os
import sys

logger = logging.getLogger(__name__)


def activate(*, native=False):
    import torch

    # Resolve only the two local decoder classes, without importing all SRT models.
    os.environ.setdefault("SGLANG_EXTERNAL_MODEL_PACKAGE", "sglang_fl.duplex.models")
    if not native:
        from .bootstrap import configure_dispatch

        configure_dispatch()

    import sglang_fl
    from sglang.srt import plugins
    from sglang.srt.platforms import current_platform

    if metadata.version("sglang").split("+")[0] != "1.0.0":
        raise RuntimeError("fl-duplex requires the SGLang 1.0.0 runtime context API")
    plugins.load_plugins()
    active = sglang_fl.is_plugin_active()
    platform = type(current_platform)
    if native:
        if active or current_platform.is_out_of_tree():
            raise RuntimeError("reference process must use a built-in SRT platform")
    else:
        from sglang_fl.platform import PlatformFL

        if not active or not isinstance(current_platform, PlatformFL):
            raise RuntimeError(
                "fl-duplex requires active sglang_fl platform and plugin"
            )
    device = current_platform.device_type
    if device == "cpu":
        raise RuntimeError("fl-duplex requires an accelerator")
    xp = torch.get_device_module(device)
    if not xp.is_available() or xp.device_count() != 1:
        raise RuntimeError("expose exactly one available accelerator per server")
    xp.set_device(0)
    x = torch.arange(64, device=device, dtype=torch.float32).reshape(8, 8)
    y = x @ x.T
    if y.device.type != device or y[0, 0].item() != 140:
        raise RuntimeError("device arithmetic failed")
    facts = {
        "pid": os.getpid(),
        "device": str(y.device),
        "properties": str(xp.get_device_properties(0)),
        "sglang": metadata.version("sglang"),
        "torch": torch.__version__,
        "transformers": metadata.version("transformers"),
        "tokenizers": metadata.version("tokenizers"),
        "python": sys.version.split()[0],
        "fl": metadata.version("sglang-fl"),
        "reference": native,
        "platform": platform.__module__ + "." + platform.__name__,
        "plugin_active": active,
        "is_cuda": current_platform.is_cuda(),
        "is_musa": getattr(current_platform, "is_musa", lambda: False)(),
        "dist_backend": current_platform.get_torch_distributed_backend_str(),
        "external_omni_loaded": "sglang_omni" in sys.modules,
    }
    if active:
        facts["dispatch_policy"] = {
            k: os.environ.get(k)
            for k in (
                "SGLANG_FL_OOT_BLACKLIST",
                "SGLANG_FL_OOT_WHITELIST",
                "SGLANG_FL_FLAGOS_WHITELIST",
                "SGLANG_FL_FLAGOS_BLACKLIST",
            )
        }
        facts["flag_gems"] = metadata.version("flag_gems")
    logger.info("duplex runtime %s", facts)
    if facts["external_omni_loaded"] or (
        device == "musa" and (facts["is_cuda"] or not facts["is_musa"])
    ):
        raise RuntimeError("inconsistent duplex runtime identity")
    return facts


def _probe(opts, facts):
    from .checkpoint import Checkpoint

    checkpoint = Checkpoint(opts.model_path)
    if checkpoint.slotted and not facts["is_cuda"]:
        raise ValueError("MiniCPM-o 5.5 full-duplex currently requires CUDA")
    if opts.probe == "audio":
        from .audio import verify_audio

        return verify_audio(checkpoint, facts["device"], opts.report)
    from .runners import Pair

    with Pair(checkpoint, opts, facts["device"]) as models:
        if opts.probe == "runners":
            from .diagnostics import verify_pair

            return verify_pair(models)
        raise ValueError(opts.probe)


def start(opts, *, native=False):
    import torch

    facts = activate(native=native)
    torch.manual_seed(opts.seed)
    if opts.probe:
        with torch.inference_mode():
            if opts.probe != "runtime":
                facts["proof"] = _probe(opts, facts)
        payload = json.dumps(facts, sort_keys=True, allow_nan=False)
        if opts.report:
            opts.report.write_text(payload + "\n")
        logger.info("duplex probe %s", payload)
        return
    if native:
        raise RuntimeError("built-in platform is for reference probes only")
    from .server import serve

    serve(opts, facts)
