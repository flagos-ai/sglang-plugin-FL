# Copyright (c) 2026 BAAI. All rights reserved.

"""
Global pytest fixtures and configuration for all tests.

This root-level conftest is loaded by pytest before any sub-package conftest.
It provides:
  - Custom markers auto-registration
  - Eager torch_musa loading on MUSA images with backend autoload disabled
"""

# The MUSA 5.2 CI image sets TORCH_DEVICE_BACKEND_AUTOLOAD=0, so torch.musa is
# only attached to torch after torch_musa is imported. FlagGems and the plugin's
# platform activation probe torch.musa during import, so load the backend before
# any test module is collected (no-op on platforms without torch_musa).
try:
    import torch_musa  # noqa: F401
except ImportError:
    pass


def pytest_configure(config):
    """Register all custom markers in a single place."""
    for line in [
        "benchmark: marks tests as benchmark smoke tests",
        "e2e: marks tests as end-to-end smoke tests",
        "functional: marks tests as functional correctness tests",
        "gpu: marks tests that require a GPU",
    ]:
        config.addinivalue_line("markers", line)
