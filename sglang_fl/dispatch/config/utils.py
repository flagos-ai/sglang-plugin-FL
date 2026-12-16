# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Hardware-specific operator configuration loader utilities.
#
# This module provides automatic loading of operator configurations based on
# the detected hardware platform.
#
# Configuration Priority (highest to lowest):
# 1. SGLANG_FL_CONFIG: User-specified config file path (complete override)
# 2. Environment variables: Override specific items from platform config
#    - SGLANG_FL_PREFER: Backend preference (flagos, vendor, reference)
#    - SGLANG_FL_STRICT: Strict mode (1 or 0)
#    - SGLANG_FL_PER_OP: Per-operator backend order
#    - SGLANG_FL_FLAGOS_BLACKLIST: FlagOS operator blacklist
#    - SGLANG_FL_OOT_BLACKLIST: OOT operator blacklist
# 3. Platform-specific config file: Default values (auto-detected)
# 4. Built-in default values
#
# Supported platforms:
# - ascend: Huawei Ascend NPU
# - nvidia: NVIDIA GPU (cuda)
# - (more platforms can be added)

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

import yaml
from packaging.version import InvalidVersion, Version

# Directory containing config files (config/)
_CONFIG_DIR = Path(__file__).parent


def _detected_vendor() -> Optional[str]:
    from sglang_fl.utils import get_device_info

    info = get_device_info()
    return info.vendor_name if info is not None else None


def _resolve_cuda_platform() -> str:
    # T-Head PPU exposes the CUDA API unchanged; only FlagGems'
    # DeviceDetector tells it apart from NVIDIA.
    if _detected_vendor() == "thead":
        return "thead"
    return "nvidia"


def get_platform_name() -> str:
    """
    Detect the current hardware platform.

    Returns:
        Platform name string: 'ascend', 'musa', 'iluvatar', 'kunlunxin', 'nvidia', or 'unknown'
    """
    try:
        import torch
        if hasattr(torch, "txda") and torch.txda.is_available():
            return "tsingmicro"
        if hasattr(torch, "npu") and torch.npu.is_available():
            return "ascend"
        if hasattr(torch, "musa") and torch.musa.is_available():
            return "musa"
        if hasattr(torch, "gcu") and torch.gcu.is_available():
            return "gcu"
        if hasattr(torch, "corex") and torch.cuda.is_available():
            return "iluvatar"
        if hasattr(torch, "__hcu_version__") and torch.cuda.is_available():
            return "hygon"
        if hasattr(torch, "xpu") and torch.cuda.is_available():
            try:
                import torch_xmlir  # Kunlunxin exclusive package
                return "kunlunxin"
            except ImportError:
                pass
        if "metax" in getattr(torch, "__version__", "") and torch.cuda.is_available():
            return "metax"
        if torch.cuda.is_available():
            return _resolve_cuda_platform()
    except ImportError:
        pass

    # Check environment variable override
    platform_override = os.environ.get("SGLANG_FL_PLATFORM", "").strip().lower()
    if platform_override:
        return platform_override

    return "unknown"


def get_config_path(platform: Optional[str] = None) -> Optional[Path]:
    """
    Get the configuration file path for the specified or detected platform.

    Args:
        platform: Platform name. If None, auto-detect.

    Returns:
        Path to the config file, or None if not found.
    """
    if platform is None:
        platform = get_platform_name()

    # Try platform-specific config
    config_file = _CONFIG_DIR / f"{platform}.yaml"
    if config_file.exists():
        return config_file

    return None


def load_platform_config(platform: Optional[str] = None) -> Optional[dict[str, Any]]:
    """
    Load the configuration for the specified or detected platform.

    Args:
        platform: Platform name. If None, auto-detect.

    Returns:
        Configuration dictionary, or None if no config found.
    """
    config_path = get_config_path(platform)
    if config_path is None:
        return None

    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        return config if isinstance(config, dict) else None
    except Exception:
        return None


def get_per_op_order(config: Optional[dict] = None) -> Optional[dict[str, list[str]]]:
    """
    Extract per-op backend order from config.

    Args:
        config: Configuration dict. If None, load from platform config.

    Returns:
        Dict mapping op names to backend order lists.
    """
    if config is None:
        config = load_platform_config()
    if config is None:
        return None

    per_op = config.get("op_backends", {})
    if not isinstance(per_op, dict):
        return None

    result = {}
    for op_name, backends in per_op.items():
        if isinstance(backends, list):
            result[op_name] = [str(b) for b in backends]
        elif isinstance(backends, str):
            result[op_name] = [backends]

    return result if result else None


def get_flagos_blacklist(config: Optional[dict] = None) -> Optional[list[str]]:
    """
    Extract FlagOS operator blacklist from config.

    Args:
        config: Configuration dict. If None, load from platform config.

    Returns:
        List of blacklisted FlagOS operator names.
    """
    if config is None:
        config = load_platform_config()
    if config is None:
        return None

    blacklist = config.get("flagos_blacklist", [])
    if isinstance(blacklist, list):
        return [str(op) for op in blacklist]
    return None


def get_flagos_runtime_blacklist(
    vendor: Optional[str], flaggems_version: Optional[str]
) -> list[str]:
    """Load the bundled blacklist for a FlagGems runtime with known failures."""
    if vendor != "ascend" or not flaggems_version:
        return []
    # These failures affect the 5.4 line; the fixes shipped on the 5.5 line.
    try:
        release = Version(flaggems_version)
    except InvalidVersion:
        return []
    if (release.major, release.minor) != (5, 4):
        return []

    from sglang_fl.dispatch.backends.vendor.ascend.runtime import uses_flagtree_cann921

    if not uses_flagtree_cann921():
        return []
    return get_flagos_blacklist(load_platform_config("ascend-cann921") or {}) or []


def get_oot_blacklist(config: Optional[dict] = None) -> Optional[list[str]]:
    """
    Extract OOT operator blacklist from config.

    Args:
        config: Configuration dict. If None, load from platform config.

    Returns:
        List of blacklisted OOT operator names.
    """
    if config is None:
        config = load_platform_config()
    if config is None:
        return None

    blacklist = config.get("oot_blacklist", [])
    if isinstance(blacklist, list):
        return [str(op) for op in blacklist]
    return None


def get_effective_config() -> dict[str, Any]:
    """
    Get the effective configuration, considering environment variable overrides.

    Priority:
    1. SGLANG_FL_CONFIG environment variable (user-specified config file)
    2. Platform-specific config file (auto-detected)
    3. Empty config (no restrictions)

    Returns:
        Effective configuration dictionary.
    """
    # Check for user-specified config file
    user_config_path = os.environ.get("SGLANG_FL_CONFIG", "").strip()
    if user_config_path and os.path.isfile(user_config_path):
        try:
            with open(user_config_path, "r", encoding="utf-8") as f:
                config = yaml.safe_load(f)
            if isinstance(config, dict):
                return config
        except Exception:
            pass

    # Load platform config
    platform_config = load_platform_config()
    if platform_config:
        return platform_config

    # Return empty config
    return {}
