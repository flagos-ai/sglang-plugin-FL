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

# Tests for _apply_vendor_patches in sglang_fl/__init__.py.

import importlib
import logging
from pathlib import Path

import pytest

from sglang_fl import _apply_vendor_early_patches, _apply_vendor_patches


class TestApplyVendorPatches:
    def test_loaded_when_patch_exists(
        self, caplog, mock_device_detector, inject_vendor_module
    ):
        mock_device_detector("fakevendor")
        inject_vendor_module("fakevendor", "patch")
        with caplog.at_level(logging.INFO, logger="sglang_fl"):
            _apply_vendor_patches()
        assert "vendor patch loaded" in caplog.text
        assert "fakevendor.patch" in caplog.text

    def test_mthreads_vendor_loads_patch(
        self, caplog, mock_device_detector, inject_vendor_module
    ):
        """The mthreads detector must route to the mthreads patch module.

        Inject the module so this generic loader test does not apply MUSA
        runtime monkeypatches inside another platform's pytest process. The
        real entry point is exercised by the MUSA CI lane.
        """
        patch_path = (
            Path(__file__).resolve().parents[3]
            / "sglang_fl/dispatch/backends/vendor/mthreads/patch.py"
        )
        assert patch_path.is_file()
        mock_device_detector("mthreads")
        inject_vendor_module("mthreads", "patch")
        with caplog.at_level(logging.INFO, logger="sglang_fl"):
            _apply_vendor_patches()
        assert "vendor patch loaded" in caplog.text
        assert "mthreads.patch" in caplog.text

    def test_nvidia_uses_upstream_without_patch(self, caplog, mock_device_detector):
        """An absent NVIDIA vendor patch is an explicit supported state."""
        patch_dir = (
            Path(__file__).resolve().parents[3]
            / "sglang_fl/dispatch/backends/vendor/nvidia"
        )
        assert not (patch_dir / "patch.py").exists()
        assert not (patch_dir / "patches" / "mamba_pool.py").exists()
        mock_device_detector("nvidia")
        _apply_vendor_early_patches("nvidia")
        with caplog.at_level(logging.INFO, logger="sglang_fl"):
            _apply_vendor_patches()
        assert "vendor patch absent" in caplog.text
        assert "nvidia.patch" in caplog.text

    def test_absent_when_patch_missing(self, caplog, mock_device_detector):
        mock_device_detector("nonexistent_vendor_xyz_for_test")
        with caplog.at_level(logging.INFO, logger="sglang_fl"):
            _apply_vendor_patches()
        assert "vendor patch absent" in caplog.text

    def test_detector_failure_skips_without_raising(
        self, caplog, mock_device_detector
    ):
        """DeviceDetector raising must not crash load_plugin — vendor patch is
        optional. Expected behaviour: warning log + early return, no attempt
        to import patch.py."""
        mock_device_detector(raise_exc=RuntimeError("no hardware found"))
        with caplog.at_level(logging.WARNING, logger="sglang_fl"):
            _apply_vendor_patches()
        assert "vendor patch skipped" in caplog.text
        assert "no hardware found" in caplog.text

    def test_non_import_error_propagates(
        self, mock_device_detector, monkeypatch
    ):
        """Only ImportError is treated as 'absent'. Any other exception from
        the vendor patch.py's own import-time code must bubble up."""
        mock_device_detector("fakevendor")

        real_import = importlib.import_module

        def _failing_import(name, *args, **kwargs):
            if name.endswith(".fakevendor.patch"):
                raise RuntimeError("patch module crashed")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(importlib, "import_module", _failing_import)

        with pytest.raises(RuntimeError, match="patch module crashed"):
            _apply_vendor_patches()

    def test_idempotent_repeated_calls(
        self, caplog, mock_device_detector, inject_vendor_module
    ):
        """Repeated calls hit importlib's cache: patch.py's top-level code
        runs once, subsequent calls log 'loaded' but produce no extra side
        effects. Matters because each worker process re-enters load_plugin.
        """
        mock_device_detector("fakevendor_idem")
        inject_vendor_module("fakevendor_idem", "patch")

        with caplog.at_level(logging.INFO, logger="sglang_fl"):
            _apply_vendor_patches()
            _apply_vendor_patches()
            _apply_vendor_patches()
        assert caplog.text.count("vendor patch loaded") == 3
