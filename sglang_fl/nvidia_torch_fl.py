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

"""Opt-in NVIDIA Native Host runtime for CPU PyTorch."""

import os

from sglang_fl.utils import DeviceInfo


def is_requested() -> bool:
    return os.environ.get("SGLANG_FL_NVIDIA_RUNTIME") == "flagos"


class NvidiaTorchFLDeviceInfo(DeviceInfo):
    vendor_name = "nvidia"
    device_type = "flagos"
    dispatch_key = "PrivateUse1"

    def __init__(self):
        import torch
        import torch_fl  # noqa: F401
        from torch_fl._platform import build_info

        info = build_info()
        if (
            torch.version.cuda is not None
            or torch.version.hip is not None
            or info.vendor != "nvidia"
            or not info.native_hosts
        ):
            raise RuntimeError(
                "SGLANG_FL_NVIDIA_RUNTIME=flagos requires CPU PyTorch and "
                "the NVIDIA Native Host build of Torch-FL"
            )
        self._device_module = torch.get_device_module(self.device_type)
        if not self._device_module.is_available():
            raise RuntimeError("The Torch-FL runtime could not find an NVIDIA device")

    @property
    def device_count(self):
        return self._device_module.device_count()

    @property
    def torch_device_fn(self):
        return self._device_module

    @property
    def torch_backend_device(self):
        return self._device_module
