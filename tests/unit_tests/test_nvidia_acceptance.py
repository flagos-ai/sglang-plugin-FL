"""Contract tests for the A100 release gates."""

import json
from pathlib import Path
import runpy

import pytest

ROOT = Path(__file__).resolve().parents[2]
GATE = runpy.run_path(str(ROOT / ".github/scripts/nvidia/acceptance.py"))
MATRIX = runpy.run_path(str(ROOT / ".github/scripts/generate_matrix.py"))
LOG = """
FlagGems enable (excluding: [])
FlagCX communicator initialized: rank=0, world_size=4
[text-concurrent] 16 req |
[vl-concurrent] 16 req |
[mixed-concurrent] 16 req |
"""


@pytest.mark.parametrize("stage", ["pr", "nightly", "weekly"])
def test_a100_matrix(stage):
    config = MATRIX["load_platform"]("nvidia")
    matrix = MATRIX["build_e2e_matrix"](config, ["a100"], [], ci_stage=stage)
    GATE["check_matrix"](matrix)
    group = next(entry for entry in matrix if entry["task"] == "concurrent")
    cases = json.loads(group["cases"])
    for invalid in ([], cases[:1], [cases[0], cases[0]]):
        with pytest.raises(ValueError):
            GATE["check_matrix"]([{**group, "cases": json.dumps(invalid)}])


@pytest.mark.parametrize(
    "bad",
    [
        LOG.replace("16 req", "15 req"),
        LOG.replace("mixed", "text"),
        LOG.replace("FlagGems enable", ""),
        LOG + "FlagCX communicator init failed",
        LOG + "Traceback (most recent call last):",
        LOG + "backend=torch.distributed",
        LOG + "resource_tracker: leaked shared memory",
    ],
)
def test_reject_incomplete_or_failed_runs(bad):
    GATE["check_log"](LOG, concurrent=True)
    with pytest.raises(ValueError):
        GATE["check_log"](bad, concurrent=True)
