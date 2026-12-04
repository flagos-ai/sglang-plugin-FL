# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Enable the supported GLM-5.3 MUSA CP/TP-shared FlagCX prefill path."""

import ast
import json
from importlib.util import find_spec
from pathlib import Path

_GLM = "Glm5NextForConditionalGeneration"
_STOCK_PD_CHECKS = {
    "disaggregation-transfer-backend != mooncake",
    "speculative-algorithm != DFLASH",
    "ep-size > 1",
}


def _topology(cfg, ep_size):
    return (
        cfg.enable_prefill_cp
        and cfg.tp_size == cfg.attn_cp_size == ep_size == 8
        and cfg.attn_dp_size == cfg.dp_size == cfg.pp_size == 1
        and cfg.cp_strategy == "interleave"
        and cfg.disaggregation_mode == "prefill"
        and cfg.disaggregation_transfer_backend == "flagcx"
        and cfg.speculative_algorithm in ("EAGLE", "NEXTN")
    )


def _local_glm(config_path):
    try:
        with (Path(config_path) / "config.json").open(encoding="utf-8") as f:
            config = json.load(f)
    except (OSError, ValueError):
        return False
    return (
        isinstance(config, dict)
        and (config.get("architectures") or [None])[0] == _GLM
        and isinstance(config.get("text_config", config), dict)
        and config.get("text_config", config).get("index_topk") is not None
    )


def _early_validate(server_args, previous):
    from sglang.srt.arg_groups.overrides import resolving_view

    cfg = resolving_view(server_args)
    if _topology(cfg, cfg.ep_size) and _local_glm(cfg.model_path):
        return
    return previous(server_args)


def _qualified_peer(cfg, view, model):
    text_config = getattr(model, "hf_text_config", model.hf_config)
    return (
        _topology(cfg, view.ep_size)
        and (model.hf_config.architectures or [None])[0] == _GLM
        and getattr(text_config, "index_topk", None) is not None
    )


def _route_pd_checks(body, name):
    # Keep the pin's linear head, EAGLE top-k, topology and staging checks.
    checks = []
    for node in ast.walk(ast.Module(body=body, type_ignores=[])):
        if isinstance(node, ast.Dict):
            entries = {
                key.value: i
                for i, key in enumerate(node.keys)
                if isinstance(key, ast.Constant) and isinstance(key.value, str)
            }
            if _STOCK_PD_CHECKS <= entries.keys():
                checks.append((node, entries))
    if len(checks) != 1:
        return False
    node, entries = checks[0]
    for key in sorted(_STOCK_PD_CHECKS):
        i = entries[key]
        node.values[i] = ast.BoolOp(
            op=ast.And(),
            values=[
                ast.parse(f"not {name}(cfg, view, model)", mode="eval").body,
                node.values[i],
            ],
        )
    return True


def _runtime_pcp(previous):
    from sglang.srt.runtime_context import (
        get_disagg,
        get_parallel,
        process_model_config,
    )

    p, d = get_parallel(), get_disagg()
    if (
        p.enable_cp_tp_group_sharing
        and p.attn_cp_size == p.tp_size == 8
        and p.attn_dp_size == p.attn_tp_size == 1
        and p.cp_strategy == "interleave"
        and d.disaggregation_mode == "prefill"
        and d.disaggregation_transfer_backend == "flagcx"
    ):
        model = process_model_config()
        config = model.hf_config
        if (config.architectures or [None])[0] == _GLM and getattr(
            getattr(model, "hf_text_config", config), "index_topk", None
        ) is not None:
            return True
    return previous()


_installed = False
_RESOLUTION_MODULES = (
    "sglang.srt.arg_groups.cp_tp_group_sharing_hook",
    "sglang.srt.arg_groups.resolution_hooks",
)


def _has_pcp_resolution_hooks():
    for name in _RESOLUTION_MODULES:
        try:
            if find_spec(name) is None:
                return False
        except ModuleNotFoundError as error:
            missing = error.name
            if missing and (missing == name or name.startswith(missing + ".")):
                return False
            raise
    return True


def install_glm53_flagcx_pcp():
    from sglang.srt.utils import is_musa

    if not is_musa():
        return
    global _installed
    if _installed or not _has_pcp_resolution_hooks():
        return
    from sglang.srt.arg_groups.cp_tp_group_sharing_hook import (
        resolve_cp_tp_group_sharing,
    )
    from sglang.srt.arg_groups.resolution_hooks import register_resolution_hook
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    from ._function_patch import install_body_patch

    if not install_body_patch(
        resolve_cp_tp_group_sharing, _route_pd_checks, _qualified_peer
    ):
        # Let the upstream resolver handle a different contract.
        return
    register_resolution_hook("validate_prefill_cp_platform")(_early_validate)
    HookRegistry.register(
        "sglang.srt.layers.attention.dsa.utils.is_dsa_enable_prefill_cp",
        _runtime_pcp,
        HookType.AROUND,
    )
    _installed = True
