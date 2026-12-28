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

# FlagOS activation operator implementations.

from __future__ import annotations

import logging

import torch

logger = logging.getLogger(__name__)


def is_silu_and_mul_available() -> bool:
    try:
        import flaggems_sglang

        kernel = flaggems_sglang.get_op("silu_and_mul")
    except ModuleNotFoundError as e:
        if e.name != "flaggems_sglang":
            logger.warning("Failed to import flaggems_sglang: %s", e)
        return False
    except Exception as e:
        logger.warning("Failed to load silu_and_mul from flaggems_sglang: %s", e)
        return False
    return callable(kernel)


def silu_and_mul_flagos(obj, x: torch.Tensor) -> torch.Tensor:
    """Pass the packed [..., 2*d] input directly to FlagGems-sglang."""
    import flaggems_sglang

    op_name = "silu_and_mul"
    kernel = flaggems_sglang.get_op(op_name)
    if not callable(kernel):
        raise RuntimeError(f"flaggems_sglang does not provide {op_name}")

    return kernel(x)
