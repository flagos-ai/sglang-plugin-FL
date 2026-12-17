# GLM-5.2 FP8 on two s5 nodes

Use two isolated eight-device MP31 nodes with the same MUSA, SGLang and RDMA runtime. This example targets the image and library hashes in `runtime/pins.sh`, Python 3.10, FlagGems 5.3.0rc2 and FlagTree 0.7.1a2+mthreads3.6 (Triton 3.6.0). It uses PP2, TP8, EP8, DP1, attention CP8 and Decode Graph sizes 8, 16, 24 and 32.

## Build

Check out both review heads as sibling directories named `sglang-plugin-FL` and `FlagGems-sglang`. Inside a fresh copy of the pinned image with a free device, point WORK to an absolute staging directory. Supply the wheels listed in `runtime/dependencies.sha256` under `$WORK/deps`. Run from this example directory.

```bash
mkdir "$WORK/artifacts"
bash runtime/build.sh "$WORK/deps" "$WORK/artifacts"
python3 runtime/check_sources.py ../../.. "$WORK/artifacts/wheelhouse"
```

Build from trusted sources only. The build checks the DeepEP ABI, builds both wheels, exports two masked expert projections, compiles local DeepEP kernels and four C++ shims, and checks the migrated bmm and quantization routes. The shims are built from the plugin checkout. Keep both checkouts at the same revisions for launch. No device binaries or weights are included.

## Run

Stage the same dependencies, artifacts and source trees on both hosts. Provide `$WORK/triton-cache-seed` with a verified matching compiler cache and a relative `SHA256SUMS` file. To test cold startup, create an empty directory there and run `sha256sum /dev/null > "$WORK/triton-cache-seed/SHA256SUMS"` instead. Cold startup is a separate measurement.

Supply a trusted local shell config defining GLM52_RUN_ID, GLM52_DIST_ADDR (node 0 address and port), GLM52_PORT, GLM52_SOCKET_IFNAME, GLM52_IB_DEVICES, GLM52_IB_GID_INDEX, GLM52_MODEL_PATH and GLM52_FLAGCX_ROOT. Use a new run ID per test. The launcher uses host networking and trusted model code. Use a private network with restricted access. Run once on each host with RANK set to 0 or 1.

```bash
bash runtime/start.sh "$RANK" "$WORK" "$CONFIG"
```

The container installs both wheels and prioritizes FlagTree. For the PP clone route it modifies the hash-checked SGLang graph runner inside the disposable container. Keep the image's SGLang installation private to that container. DeepEP keeps native transport and synchronization. Only local operations use the preloaded shims. FlagCX handles PP0 TP collectives and pair (0, 8). Other groups stay native. Startup issues 64 synthetic 1024/32 requests and flushes the request cache. Stop the dedicated server after testing by creating `repro70.complete` in its per-rank results directory on each node. The launcher also limits service lifetime to four hours.

## Check the observed routes

Measure with profiling disabled. The reference run used 256 requests at concurrency 64, seed 4, 1024 output tokens and 1024, 4096, 16384 or 65536 input tokens. Collect a separate 64-request, 32-output-token trace. Place eight per-rank compressed traces under each result directory's `trace/` and retain the runtime manifest and compiler cache. Supply both formal FlagCX logs for the merge.

```bash
python3 runtime/audit_coverage.py stage "$RUN0" 0 "$WORK/artifacts/projections" pp0.json
python3 runtime/audit_coverage.py stage "$RUN1" 1 "$WORK/artifacts/projections" pp1.json
python3 runtime/audit_coverage.py merge pp0.json pp1.json "$LOG0" "$LOG1" observed.json
```

The default check expects 70 of 86 native IDs. Use `--without-router-mm` on merge for the 16k and 64k reference cases with 69 IDs. This changes only the expected set. The batch-32 BF16 router was absent in both long traces. An ID records an observed path and does not imply coverage for other shapes. The allowlist alone does not establish coverage.
