#!/usr/bin/env python3
"""Fetch the latest available Ascend wheel built by Torch-FL main CI."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from zipfile import ZipFile

REPO = "flagos-ai/Torch-FL"


def main():
    output = Path(os.environ["RUNNER_TEMP"]) / "torch-fl-main"
    output.mkdir()
    runs = json.loads(
        subprocess.check_output(
            [
                "gh",
                "run",
                "list",
                "--repo",
                REPO,
                "--workflow",
                "ci.yml",
                "--branch",
                "main",
                "--event",
                "push",
                "--limit",
                "15",
                "--json",
                "databaseId,headSha",
            ]
        )
    )
    for run in runs:
        endpoint = (
            f"repos/{REPO}/actions/runs/{run['databaseId']}/artifacts?per_page=100"
        )
        artifacts = json.loads(subprocess.check_output(["gh", "api", endpoint]))
        wheels = [
            artifact
            for artifact in artifacts["artifacts"]
            if not artifact["expired"]
            and re.fullmatch(r"native-host-ascend-\d+", artifact["name"])
        ]
        if wheels:
            artifact = max(wheels, key=lambda entry: entry["created_at"])
            break
    else:
        raise SystemExit("No unexpired Ascend wheel found in Torch-FL main CI")

    with tempfile.TemporaryFile() as archive:
        subprocess.run(
            ["gh", "api", f"repos/{REPO}/actions/artifacts/{artifact['id']}/zip"],
            stdout=archive,
            check=True,
        )
        archive.seek(0)
        digest = hashlib.file_digest(archive, "sha256").hexdigest()
        if artifact["digest"] != f"sha256:{digest}":
            raise SystemExit("Torch-FL CI artifact digest mismatch")
        with ZipFile(archive) as bundle:
            manifest = json.loads(bundle.read("wheel.json"))
            plan = manifest["plan"]
            if (
                plan["source_repository"] != REPO
                or plan["source_sha"] != run["headSha"]
            ):
                raise SystemExit("Torch-FL CI artifact source does not match its run")
            name = manifest["wheel"]
            if not re.fullmatch(
                r"torch_fl-[^/\\]+\+cann9\.0\.0-cp311-cp311-linux_aarch64\.whl", name
            ):
                raise SystemExit(f"Unexpected Ascend wheel for CANN 9.0: {name}")
            path = output / name
            with bundle.open(name) as wheel, path.open("wb") as destination:
                shutil.copyfileobj(wheel, destination)

    with path.open("rb") as wheel:
        if hashlib.file_digest(wheel, "sha256").hexdigest() != manifest["sha256"]:
            raise SystemExit("Torch-FL wheel digest mismatch")
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as outputs:
        print(f"source_sha={run['headSha']}", file=outputs)
    print(f"Using {name} from {REPO}@{run['headSha']} (run {run['databaseId']})")


if __name__ == "__main__":
    main()
