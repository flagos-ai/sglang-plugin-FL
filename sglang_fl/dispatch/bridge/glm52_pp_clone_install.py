"""Bind the trial copy implementation only to PP clones in the pinned image."""

import hashlib
from importlib.util import find_spec
import os
from pathlib import Path


SOURCE_SHA256 = "4e19790a202a599effb8306913e6b62c2b54b2ab678f9075e176d781e2e09c60"
OLD = b'''                kwargs["pp_proxy_tensors"] = PPProxyTensors(
                    {k: v.clone() for k, v in pp_proxy_tensors.tensors.items()}
                )'''
NEW = b'''                from sglang_fl.dispatch.bridge.glm52_scenarios import clone_pp_proxy

                kwargs["pp_proxy_tensors"] = PPProxyTensors(
                    {k: clone_pp_proxy(v) for k, v in pp_proxy_tensors.tensors.items()}
                )'''


def install():
    selected = os.environ.get("SGLANG_FL_GLM52_ATEN_SCENARIOS", "").split(",")
    if "copy_from" not in selected:
        return
    path = Path(find_spec("sglang").origin).parent / "srt/model_executor/cuda_graph_runner.py"
    source = path.read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    if digest != SOURCE_SHA256 or source.count(OLD) != 1:
        raise RuntimeError(f"Pinned PP clone source mismatch at {path}: {digest}")
    updated = source.replace(OLD, NEW)
    compile(updated, str(path), "exec")
    temporary = path.with_suffix(".glm52-trial.tmp")
    temporary.write_bytes(updated)
    temporary.replace(path)
    print("GLM-5.2 scenario enabled name=copy_from schema=aten::_copy_from scope=PP_graph_clone", flush=True)


if __name__ == "__main__":
    install()
