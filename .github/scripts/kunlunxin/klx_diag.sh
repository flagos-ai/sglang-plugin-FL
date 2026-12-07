#!/bin/bash
# TEMP DIAGNOSTIC (PR #215, revert before merge): the device smoke times out
# with driver status 299 on the first kernel under LD_PRELOAD. Run the same
# smoke with and without the preloaded libraries, each bounded in time, so one
# job tells the container variable apart from the node state.
LIBS=/flagos/lib/python3.12/site-packages/sglang_fl_kunlunxin_libs/lib
ORDER="libunwind.so.8.0.1 libgflags.so.2.2.2 libglog.so.0.4.0 libnl-3.so.200.26.0 libnl-route-3.so.200.26.0 libibverbs.so.1.14.39.0"

smoke() {
    timeout -k 10 150 python - <<'PY'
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

echo "KLX-DIAG host=$(hostname) date=$(date -u +%FT%TZ)"
echo "KLX-DIAG LD_PRELOAD=${LD_PRELOAD:-<unset>}"
dmesg 2>/dev/null | tail -n 5 | cut -c1-200

for lib in $ORDER; do
    case "$LD_PRELOAD" in *"$lib"*) ;; *) echo "KLX-DIAG missing from LD_PRELOAD: $lib";; esac
done

echo "=== KLX-DIAG A: without LD_PRELOAD ==="
(unset LD_PRELOAD; smoke A)
A=$?
dmesg 2>/dev/null | grep -i -E 'kl|xpu|error|fail' | tail -n 25 | cut -c1-220

if [ "$A" -ne 0 ]; then
    echo "=== KLX-DIAG the smoke fails without LD_PRELOAD too: not the preload ==="
    exit 0
fi

echo "=== KLX-DIAG B: with the container LD_PRELOAD ==="
smoke B
B=$?
dmesg 2>/dev/null | grep -i -E 'kl|xpu|error|fail' | tail -n 25 | cut -c1-220

if [ "$B" -eq 0 ]; then
    echo "=== KLX-DIAG both pass this time ==="
    exit 0
fi

for lib in $ORDER; do
    echo "=== KLX-DIAG single: $lib ==="
    LD_PRELOAD="$LIBS/$lib" smoke "single $lib"
done
echo "=== KLX-DIAG done ==="
exit 0
