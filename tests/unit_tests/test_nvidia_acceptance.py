"""Contract tests for the A100 release gates."""

import json
from pathlib import Path
import runpy
import subprocess
import sys

import pytest
import yaml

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


def test_spawned_engine_must_prove_registration_and_clean_shutdown():
    text = LOG.replace("FlagGems enable", "")
    proof = "[EXEC] aten_registration \u2192 flaggems"
    GATE["check_log"](text, concurrent=True, proof=proof)
    with pytest.raises(ValueError):
        GATE["check_log"](text + "resource_tracker: leaked", proof=proof)


@pytest.mark.parametrize("code", [0, 3])
def test_mtp_runner_preserves_child_result(tmp_path, monkeypatch, code):
    monkeypatch.delenv("SGLANG_USE_MESSAGE_QUEUE_BROADCASTER", raising=False)
    script = tmp_path / "example.py"
    script.write_text(
        "import multiprocessing as mp, os, sys, threading\n"
        "from tqdm import tqdm\n"
        "assert sys.argv == [__file__]\n"
        "assert mp.parent_process() is not None\n"
        "assert os.environ['SGLANG_USE_MESSAGE_QUEUE_BROADCASTER'] == '0'\n"
        "assert type(tqdm.get_lock()) is type(threading.RLock())\n"
        "assert sys.modules['__main__'].__file__.endswith('acceptance.py')\n"
        "def main():\n"
        "    print('ran example')\n"
        f"    return {code}\n"
    )
    result = subprocess.run(
        [sys.executable, ROOT / ".github/scripts/nvidia/acceptance.py", "mtp", script],
        capture_output=True,
        text=True,
    )
    assert result.returncode == code, result.stderr
    assert "ran example" in result.stdout
    assert "resource_tracker:" not in result.stderr


def test_manual_pr_ci_selects_one_enabled_platform(monkeypatch, capsys):
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    )
    trigger = workflow.get("on", workflow.get(True))
    choice = trigger["workflow_dispatch"]["inputs"]["platform"]
    assert choice["type"] == "choice" and choice["default"] == "nvidia"
    router = runpy.run_path(str(ROOT / ".github/scripts/detect_platforms.py"))
    assert set(choice["options"]) == set(router["from_registry"](None))
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    for platform in choice["options"]:
        assert f"test-{platform}" in workflow["jobs"]
        assert router["main"](["--platform", platform]) == 0
        assert (
            capsys.readouterr().out.splitlines()[0]
            == f"platforms={json.dumps([platform])}"
        )
    for invalid in ("", "all", "nvidia,ascend", "unknown"):
        with pytest.raises(SystemExit, match="2"):
            router["main"](["--platform", invalid])
