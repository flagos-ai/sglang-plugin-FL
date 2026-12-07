#!/bin/bash
# TEMP DIAGNOSTIC (PR #215, revert before merge): e2e dies in SGLang's JIT
# store_cache kernel with "CUDA error: invalid device function" on the
# two-wheel image, while the previous CI image passes the same e2e. Run the
# same JIT probe in this image and, through docker.sock, in the previous one.
set -uo pipefail
OLD=harbor.baai.ac.cn/flagos-dev/sglang-plugin-fl@sha256:f3764ee03d4d6ce3883b952a6ea030792629de74fe785e2775fa9d5f7ca3a7c7

read -r -d '' PROBE <<'PY'
import hashlib
import importlib.metadata as metadata
import os
import pathlib
import shutil
import subprocess
import sys
import time


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=60).stdout.strip()[-600:]
    except Exception as exc:
        return f"<fail {exc!r}>"


print("PROBE python", sys.version.split()[0], sys.executable, flush=True)
print("PROBE nvcc", shutil.which("nvcc"), "CUDA_HOME", os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH"), flush=True)
print("PROBE nvcc version:", sh("nvcc --version | tail -n 2"), flush=True)
print("PROBE cxx:", sh("c++ --version | head -n 1"), flush=True)
print(
    "PROBE env:",
    {k: v[:90] for k, v in sorted(os.environ.items()) if any(s in k for s in ("SGLANG", "CUDA", "JIT", "XPU", "KLX", "FLAG", "PYTHONPATH", "KDE", "LLVM"))},
    flush=True,
)

import torch

print("PROBE torch", torch.__version__, "capability", torch.cuda.get_device_capability(0), "count", torch.cuda.device_count(), flush=True)
for name in ("sglang", "sglang-kernel", "sgl-kernel", "tvm-ffi", "flagtree", "flag_gems", "flagcx"):
    try:
        print("PROBE version", name, metadata.version(name))
    except Exception:
        print("PROBE version", name, "<absent>", flush=True)

import sglang.kernels.jit.utils.arch as arch_mod
import sglang.kernels.jit.utils.compile.toolchain as tool_mod

for mod in (arch_mod, tool_mod):
    print("PROBE file", mod.__name__, hashlib.md5(open(mod.__file__, "rb").read()).hexdigest(), mod.__file__, flush=True)

import inspect

for name, attr in (("sglang.srt.mem_cache.memory_pool", "_set_kv_buffer_impl"), ("sglang.kernels.ops.kvcache.kvcache", "_jit_kvcache_module")):
    try:
        module = __import__(name, fromlist=[attr])
        source = inspect.getsource(getattr(module, attr))
        digest = hashlib.md5(open(module.__file__, "rb").read()).hexdigest()
        print(f"PROBE source {name}.{attr} md5={digest} {module.__file__}\n{source[:900]}", flush=True)
    except Exception as exc:
        print(f"PROBE source {name} failed: {exc!r}"[:300], flush=True)

try:
    arch = arch_mod.get_jit_cuda_arch()
    print("PROBE jit arch", arch, "target", arch.target_name, "pdl", arch_mod.is_arch_support_pdl(), arch_mod.get_default_target_flags(), flush=True)
    for label, call in (
        ("device_compiler_path", tool_mod.device_compiler_path),
        ("host_compiler_path", tool_mod.host_compiler_path),
        ("compilers", tool_mod.compilers),
        ("gpu_arch_name", tool_mod.gpu_arch_name),
        ("base_cuda_flags", tool_mod.base_cuda_flags),
        ("base_cxx_flags", tool_mod.base_cxx_flags),
        ("target_flags", tool_mod.target_flags),
    ):
        try:
            print("PROBE toolchain", label, call(), flush=True)
        except Exception as exc:
            print("PROBE toolchain", label, f"<fail {exc!r}>"[:200], flush=True)
except Exception as exc:
    print("PROBE jit arch failed", repr(exc)[:300], flush=True)

try:
    from sglang.kernels.ops.kvcache.kvcache import can_use_store_cache, store_cache

    print("PROBE can_use_store_cache(4096,4096)", can_use_store_cache(4096, 4096), flush=True)
    k = torch.ones(4, 2048, dtype=torch.bfloat16, device="cuda:0")
    v = torch.full((4, 2048), 2.0, dtype=torch.bfloat16, device="cuda:0")
    k_cache = torch.zeros(8, 2048, dtype=torch.bfloat16, device="cuda:0")
    v_cache = torch.zeros(8, 2048, dtype=torch.bfloat16, device="cuda:0")
    indices = torch.tensor([1, 2, 3, 4], device="cuda:0", dtype=torch.int64)
    start = time.time()
    store_cache(k, v, k_cache, v_cache, indices)
    torch.cuda.synchronize()
    print(f"PROBE STORE OK k[1]={k_cache[1].float().sum().item()} v[2]={v_cache[2].float().sum().item()} {time.time() - start:.1f}s", flush=True)
except Exception as exc:
    print("PROBE STORE FAIL", repr(exc)[:400], flush=True)

for root in (pathlib.Path.home() / ".cache", pathlib.Path("/tmp"), pathlib.Path("/root/.cache"), pathlib.Path("/flagos/.cache")):
    if not root.exists():
        continue
    for built in sorted(root.rglob("build.ninja"), key=lambda p: p.stat().st_mtime)[-2:]:
        print(f"PROBE ninja {built}:\n" + built.read_text()[:1500], flush=True)
print("PROBE done", flush=True)
PY

export PROBE KLX_OLD_IMAGE="$OLD"
echo "KLX-DIAG host=$(hostname) date=$(date -u +%FT%TZ)"
echo "=== KLX-DIAG probe: this image (card 1 only) ==="
CUDA_VISIBLE_DEVICES=1 timeout -k 10 420 bash -c 'printf %s "$PROBE" > /tmp/klx_probe.py; python /tmp/klx_probe.py' 2>&1 | grep -v -E 'KLRM:|\]= [0-9a-f]+$'
echo "KLX-DIAG this image rc=${PIPESTATUS[0]}"

echo "=== KLX-DIAG probe: previous CI image through docker.sock (card 1 only) ==="
timeout -k 10 900 python - <<'PY' 2>&1 | grep -v -E 'KLRM:|\]= [0-9a-f]+$'
import http.client
import json
import os
import socket
import time


class Unix(http.client.HTTPConnection):
    def __init__(self):
        super().__init__("localhost", timeout=120)

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.connect("/var/run/docker.sock")


def call(method, path, body=None):
    conn = Unix()
    data = json.dumps(body).encode() if body is not None else None
    conn.request(method, path, data, {"Content-Type": "application/json"})
    response = conn.getresponse()
    return response.status, response.read()


image = os.environ["KLX_OLD_IMAGE"]
status, raw = call("GET", "/images/" + image + "/json")
print("KLX-DIAG old image on node:", status)
if status >= 300:
    status, raw = call("POST", "/images/create?fromImage=" + image)
    print("KLX-DIAG old image pull status", status, raw[-300:])
name = "klx-diag-old-image-" + str(int(time.time()))
body = {
    "Image": image,
    "Cmd": ["bash", "-c", 'printf %s "$PROBE" > /tmp/klx_probe.py; python /tmp/klx_probe.py'],
    "Env": ["PROBE=" + os.environ["PROBE"], "CUDA_VISIBLE_DEVICES=1"],
    "HostConfig": {"Privileged": True, "NetworkMode": "host", "IpcMode": "host"},
}
status, raw = call("POST", f"/containers/create?name={name}", body)
print("KLX-DIAG create status", status, raw[:300])
if status >= 300:
    raise SystemExit(0)
cid = json.loads(raw)["Id"]
try:
    status, raw = call("POST", f"/containers/{cid}/start")
    print("KLX-DIAG start status", status, raw[:300])
    deadline = time.time() + 800
    while time.time() < deadline:
        _, raw = call("GET", f"/containers/{cid}/json")
        state = json.loads(raw).get("State", {})
        if not state.get("Running", True):
            print("KLX-DIAG old container exit", state.get("ExitCode"))
            break
        time.sleep(5)
    else:
        print("KLX-DIAG old container still running; killing")
        call("POST", f"/containers/{cid}/kill")
    _, raw = call("GET", f"/containers/{cid}/logs?stdout=1&stderr=1")
    # Docker multiplexes the stream: 8-byte header (type, size) per frame.
    parts = []
    offset = 0
    while offset + 8 <= len(raw):
        size = int.from_bytes(raw[offset + 4 : offset + 8], "big")
        parts.append(raw[offset + 8 : offset + 8 + size])
        offset += 8 + size
    print(b"".join(parts).decode(errors="replace")[-14000:])
finally:
    call("DELETE", f"/containers/{cid}?force=1")
PY
echo "KLX-DIAG old image rc=${PIPESTATUS[0]}"

echo "=== KLX-DIAG runner host toolchains (read-only bind of /) ==="
timeout -k 10 180 python - <<'PY' 2>&1
import http.client
import json
import socket
import time


class Unix(http.client.HTTPConnection):
    def __init__(self):
        super().__init__("localhost", timeout=60)

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.connect("/var/run/docker.sock")


def call(method, path, body=None):
    conn = Unix()
    data = json.dumps(body).encode() if body is not None else None
    conn.request(method, path, data, {"Content-Type": "application/json"})
    response = conn.getresponse()
    return response.status, response.read()


SCRIPT = r"""
echo host-list /opt: $(ls /host/opt 2>/dev/null | paste -sd' ' -)
echo host-list /usr/local: $(ls /host/usr/local 2>/dev/null | paste -sd' ' -)
for d in /host/opt /host/usr/local; do
  find "$d" -maxdepth 5 \( -name nvcc -o -name xpucc -o -name clang++ -o -name xcc \) -type f 2>/dev/null | head -n 12
done
"""


def demux(raw):
    parts, offset = [], 0
    while offset + 8 <= len(raw):
        size = int.from_bytes(raw[offset + 4 : offset + 8], "big")
        parts.append(raw[offset + 8 : offset + 8 + size])
        offset += 8 + size
    return b"".join(parts).decode(errors="replace")


try:
    _, raw = call("GET", "/containers/json?all=1")
    mine = sorted(
        (c for c in json.loads(raw) if c.get("Command", "").startswith("tail -f") and c.get("State") == "running"),
        key=lambda c: c["Created"],
    )
    image = mine[-1]["Image"] if mine else ""
    print("KLX-DIAG self image", image[:110])
    name = "klx-diag-host-" + str(int(time.time()))
    status, raw = call(
        "POST",
        f"/containers/create?name={name}",
        {
            "Image": image,
            "Cmd": ["bash", "-c", SCRIPT],
            "HostConfig": {"Privileged": True, "Binds": ["/:/host:ro"], "NetworkMode": "none"},
        },
    )
    print("KLX-DIAG host-scan create status", status)
    if status < 300:
        cid = json.loads(raw)["Id"]
        try:
            call("POST", f"/containers/{cid}/start")
            deadline = time.time() + 120
            while time.time() < deadline:
                _, raw = call("GET", f"/containers/{cid}/json")
                if not json.loads(raw).get("State", {}).get("Running", True):
                    break
                time.sleep(3)
            _, raw = call("GET", f"/containers/{cid}/logs?stdout=1&stderr=1")
            print(demux(raw)[-3000:])
        finally:
            call("DELETE", f"/containers/{cid}?force=1")
except Exception as exc:
    print(f"KLX-DIAG host scan failed: {exc!r}")
PY
echo "KLX-DIAG host scan rc=$?"

echo "=== KLX-DIAG done; failing the job here on purpose (TEMP) ==="
exit 1
