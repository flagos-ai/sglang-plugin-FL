#!/bin/bash
# TEMP DIAGNOSTIC (PR #215, revert before merge): the device smoke hangs on its
# first kernel with driver status 299 and a host Xid KL_XID_KERNEL_EXCEPTION,
# with or without LD_PRELOAD. Record what the node is running, which cards run
# a kernel at all, and the driver sides, each step bounded in time.
LIBS=/flagos/lib/python3.12/site-packages/sglang_fl_kunlunxin_libs/lib
ORDER="libunwind.so.8.0.1 libgflags.so.2.2.2 libglog.so.0.4.0 libnl-3.so.200.26.0 libnl-route-3.so.200.26.0 libibverbs.so.1.14.39.0"

smoke() {
    timeout -k 10 45 python - <<'PY'
import time

import torch

start = time.time()
for index in range(torch.cuda.device_count()):
    total = torch.arange(4, device=f"cuda:{index}", dtype=torch.float32).square().sum().item()
    torch.cuda.synchronize(index)
    print(f"KLX-DIAG smoke cuda:{index}={total} {time.time() - start:.1f}s", flush=True)
print(f"KLX-DIAG SMOKE OK {time.time() - start:.1f}s", flush=True)
PY
    rc=$?
    echo "KLX-DIAG rc=$rc ($1)"
    return $rc
}

echo "KLX-DIAG host=$(hostname) date=$(date -u +%FT%TZ) uptime=$(cut -d' ' -f1 /proc/uptime)s"

echo "=== KLX-DIAG host containers (docker.sock) ==="
timeout 60 python - <<'PY'
import http.client
import json
import socket
import time


class Unix(http.client.HTTPConnection):
    def __init__(self):
        super().__init__("localhost")

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(20)
        self.sock.connect("/var/run/docker.sock")


def get(path):
    conn = Unix()
    conn.request("GET", path)
    response = conn.getresponse()
    return response.status, response.read()


try:
    status, raw = get("/info")
    info = json.loads(raw)
    print(
        f"info status={status} name={info.get('Name')} containers={info.get('Containers')} "
        f"running={info.get('ContainersRunning')} kernel={info.get('KernelVersion')}"
    )
    status, raw = get("/containers/json?all=1")
    containers = json.loads(raw)
    print(f"containers status={status} count={len(containers)}")
    for container in containers:
        created = time.strftime("%m-%dT%H:%MZ", time.gmtime(container["Created"]))
        names = ",".join(container.get("Names", []))
        print(
            f"  {created} {container.get('State')} {container.get('Status', '')[:40]} "
            f"{container['Image'][:70]} {names[:80]} cmd={container.get('Command', '')[:60]}"
        )
except Exception as exc:
    print(f"docker.sock query failed: {exc!r}")
PY

echo "=== KLX-DIAG device tooling ==="
for tool in xpu-smi kl-smi klenv xpumcli; do
    if command -v "$tool" >/dev/null 2>&1; then
        echo "--- $tool"
        timeout 30 "$tool" 2>&1 | head -n 60 | cut -c1-200
    fi
done
ls /usr/local | head -n 30 | paste -sd' ' -
for f in /usr/local/xpu/version /usr/local/xpu/VERSION /usr/local/xcudart/version; do
    [ -f "$f" ] && echo "$f: $(head -c 200 "$f")"
done
dpkg -l 2>/dev/null | grep -i -E 'xpu|kunlun|klrm|xre' | awk '{print $2, $3}' | head -n 20

echo "=== KLX-DIAG dmesg ==="
echo "Xid total: $(dmesg 2>/dev/null | grep -c KL_XID_KERNEL_EXCEPTION)"
dmesg 2>/dev/null | grep KL_XID_KERNEL_EXCEPTION | awk '{print $1, $5, $6, $9, $NF}' | sort | uniq -c | sort -k2 | tail -n 40
dmesg 2>/dev/null | grep -i -E 'klrm.*(version|ver )|driver version|xre' | head -n 8 | cut -c1-220
dmesg 2>/dev/null | tail -n 400 | grep -B12 -m1 'cut here' | cut -c1-220

echo "=== KLX-DIAG devices (no kernel) ==="
timeout 60 python - <<'PY'
import torch

print("count", torch.cuda.device_count())
for index in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(index)
    fields = {
        name: getattr(props, name)
        for name in ("name", "uuid", "pci_bus_id", "pci_device_id", "pci_domain_id", "total_memory")
        if hasattr(props, name)
    }
    free, total = torch.cuda.mem_get_info(index)
    print(f"cuda:{index} {fields} free={free} total={total}", flush=True)
PY
echo "KLX-DIAG devices rc=$?"

echo "=== KLX-DIAG A: without LD_PRELOAD ==="
(unset LD_PRELOAD; smoke A)
A=$?

if [ "$A" -ne 0 ]; then
    for card in 1 2 3 4 5 6 7 0; do
        echo "--- card $card alone"
        (unset LD_PRELOAD; CUDA_VISIBLE_DEVICES=$card smoke "card $card")
    done
    dmesg 2>/dev/null | grep KL_XID_KERNEL_EXCEPTION | tail -n 12 | cut -c1-200
    echo "=== KLX-DIAG done (A failed) ==="
    exit 0
fi

echo "=== KLX-DIAG B: with the container LD_PRELOAD ==="
smoke B
B=$?
[ "$B" -eq 0 ] && { echo "=== KLX-DIAG both pass this time ==="; exit 0; }
for lib in $ORDER; do
    LD_PRELOAD="$LIBS/$lib" smoke "single $lib"
done
echo "=== KLX-DIAG done ==="
exit 0
