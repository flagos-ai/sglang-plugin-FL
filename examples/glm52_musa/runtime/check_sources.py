"""Verify the served Python wheel members against the staged repositories."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile


def verify(project, wheelhouse):
    required = {
        "flaggems_sglang": {
            "flaggems_sglang/ops/glm52_prefill_bmm.py",
            "flaggems_sglang/ops/glm52_group_quant_musa.py",
            "flaggems_sglang/ops/glm52_grouped_projection.py",
        },
        "sglang_fl": {
            "sglang_fl/glm52_prefill_batch.py", "sglang_fl/glm52_custom_batch.py",
            "sglang_fl/dispatch/bridge/glm52_pp_clone_install.py",
            "sglang_fl/dispatch/bridge/glm52_attention.py",
            "sglang_fl/distributed/flagcx_glm52_tp.py",
            "sglang_fl/distributed/flagcx_pp_single_group.py",
        },
    }
    roots = {"flaggems_sglang": project / "FlagGems-sglang/src", "sglang_fl": project / "sglang-plugin-FL"}
    summary = {}
    for name, root in roots.items():
        wheel, = wheelhouse.glob(f"{name}-*.whl")
        with ZipFile(wheel) as archive:
            modules = {p for p in archive.namelist() if p.startswith(f"{name}/") and p.endswith(".py")}
            if not required[name] <= modules:
                raise RuntimeError(f"Missing migrated modules in {wheel.name}: {required[name] - modules}")
            for relative in sorted(modules):
                if (root / relative).read_bytes().replace(b"\r\n", b"\n") != archive.read(relative):
                    raise RuntimeError(f"{wheel.name} differs from the staged source at {relative}")
        summary[name] = {"wheel": wheel.name, "modules": len(modules),
                         "sha256": hashlib.sha256(wheel.read_bytes()).hexdigest()}
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("wheelhouse", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.project, args.wheelhouse), indent=2))
