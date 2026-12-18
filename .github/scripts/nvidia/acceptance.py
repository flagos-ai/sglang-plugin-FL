"""Fail closed on missing NVIDIA A100 examples, modes and pytest results."""

import json
import multiprocessing
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
from xml.etree import ElementTree

MODELS = {"27b": "Qwen3.6-27B", "35b_a3b": "Qwen3.6-35B-A3B"}
EXPECTED = {("qwen3_6", f"{key}_tp4_nograph") for key in MODELS}
RESULTS = Path("nvidia-results")


def check_cases(cases):
    ids = [(item["model"], item["case"]) for item in cases]
    if not ids or len(set(ids)) != len(ids) or not EXPECTED.issubset(ids):
        raise ValueError(f"Missing or duplicate NVIDIA concurrent cases: {ids}")


def check_matrix(matrix):
    groups = [
        entry
        for entry in matrix
        if entry["task"] == "concurrent" and entry["device"] == "a100"
    ]
    if len(groups) != 1:
        raise ValueError("Expected one A100 concurrent group")
    check_cases(json.loads(groups[0]["cases"]))


def check_log(text, *, concurrent=False, proof=""):
    if (
        "FlagGems enable" not in text
        and "[EXEC] aten_registration \u2192 flaggems" not in proof
    ):
        raise ValueError("Missing FlagGems activation")
    if re.search(
        r"Traceback \(most recent call last\)|resource_tracker:|CommunicatorFL creation failed|backend=torch.distributed|FlagCX communicator (creation|init) failed",
        text,
    ):
        raise ValueError("Worker failure or communication fallback")
    if concurrent:
        for mode in ("text", "vl", "mixed"):
            if text.count(f"[{mode}-concurrent] 16 req |") != 1:
                raise ValueError(f"Expected one complete 16-request {mode} phase")


def execute(name, command, *, env=None, concurrent=False, example=False):
    RESULTS.mkdir(exist_ok=True)
    log = RESULTS / f"{name}.log"
    dispatch = RESULTS / f"{name}.dispatch"
    dispatch.unlink(missing_ok=True)
    child_env = {
        **os.environ,
        **(env or {}),
        "SGLANG_FL_DISPATCH_LOG": str(dispatch.resolve()),
    }
    report = RESULTS / f"{name}.xml"
    if not example:
        report.unlink(missing_ok=True)
        command.extend(["--", f"--junitxml={report.resolve()}"])
    print(name, command, flush=True)
    with log.open("w") as out:
        result = subprocess.run(
            [sys.executable, *command],
            env=child_env,
            stdout=out,
            stderr=subprocess.STDOUT,
        )
    text = log.read_text(errors="replace")
    print(text[-4000:], flush=True)
    result.check_returncode()
    if not example:
        cases = ElementTree.parse(report).findall(".//testcase")
        if not cases or any(c.find("skipped") is not None for c in cases):
            raise ValueError(f"{name}: missing or skipped tests")
    # Serving has its own captured server log and dispatch assertions.
    if example or concurrent or name.startswith("inference-"):
        proof = dispatch.read_text(errors="replace")
        check_log(
            text, concurrent=concurrent or name.endswith("_concurrent"), proof=proof
        )
        for marker in ("[OOT-DISPATCH]", "[EXEC] all_reduce \u2192 flagcx"):
            if marker not in proof:
                raise ValueError(f"{name}: missing execution evidence for {marker}")
    if (
        example
        and name.endswith("_offline_inference")
        and "All validations passed." not in text
    ):
        raise ValueError(f"{name}: incomplete offline validation")
    if (
        example
        and name.endswith("_mtp_inference")
        and "RESULT: ALL VALIDATIONS PASSED" not in text
    ):
        raise ValueError(f"{name}: incomplete MTP validation")
    if example and name.endswith("_concurrent"):
        if "All concurrent tests passed." not in text or any(
            f"=== {mode}\n" not in text for mode in ("text", "vl", "mixed")
        ):
            raise ValueError(f"{name}: incomplete example")


def run_examples():
    # Multi-node TP2/PP2 requires a second host. Both scripts remain mandatory
    # manual checks on the PR head. The 35B MTP script requires Iluvatar CoreX.
    for key, model in MODELS.items():
        kinds = ["offline_inference", "concurrent"]
        if key == "27b":
            kinds.append("mtp_inference")
        for kind in kinds:
            name = f"qwen3_6_{key}_{kind}"
            env = {
                "MODEL_PATH": f"/data/models/Qwen/{model}",
                "TP_SIZE": "4",
                "CONCURRENT_N": "16",
                "ATTENTION_BACKEND": "triton",
            }
            command = [f"examples/{name}.py"]
            if kind == "mtp_inference":
                command[:0] = [__file__, "mtp"]
            execute(name, command, env=env, example=True)


def main(task, device="a100", stage="nightly"):
    if task == "matrix":
        return check_matrix(json.loads(os.environ["MATRIX"]))
    if task == "examples":
        return run_examples()
    cases = json.loads(os.environ["CASES"])
    if not cases:
        raise ValueError("Empty NVIDIA case selection")
    if task == "concurrent":
        check_cases(cases)
    for item in cases:
        name = f"{task}-{item['model']}-{item['case']}"
        if not re.fullmatch(r"[a-zA-Z0-9_.-]+", name):
            raise ValueError(f"Invalid case name: {name}")
        command = [
            "tests/run.py",
            "--platform",
            "nvidia",
            "--device",
            device,
            "--stage",
            stage,
            "--scope",
            "e2e",
            "--task",
            task,
            "--cases",
            json.dumps([item]),
        ]
        execute(name, command, concurrent=task == "concurrent")


def run_mtp(path):
    sys.argv = [path]
    # Keep this launcher as __main__ so spawned schedulers use the same
    # progress lock setup. The example entry point is sys.exit(main()).
    sys.exit(runpy.run_path(path)["main"]())


if __name__ == "__mp_main__":
    # Engine.shutdown kills TP workers before their IPC finalizers run.
    # Each worker owns its progress bar. Use a thread lock and the regular
    # process-group broadcast so neither needs named IPC objects.
    from threading import RLock

    from tqdm import tqdm

    tqdm.set_lock(RLock())
    os.environ.setdefault("SGLANG_USE_MESSAGE_QUEUE_BROADCASTER", "0")


if __name__ == "__main__":
    if sys.argv[1] == "mtp":
        # Engine.shutdown kills all descendants on 1.0. A spawned child
        # shares its parent's tracker across MTP and baseline shutdown.
        child = multiprocessing.get_context("spawn").Process(
            target=run_mtp, args=(sys.argv[2],)
        )
        child.start()
        child.join()
        sys.exit(child.exitcode)
    main(*sys.argv[1:])
