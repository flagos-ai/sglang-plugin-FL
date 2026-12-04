# syntax=docker/dockerfile:1.7
# SGLang 0.5.18 two-wheel CI image on the Hygon operations runtime: assembly
# only. Build, acceptance, evidence and removal gates: docker/hygon/README.md
# Moving semver tag per the Runtime owner; the build records the resolved digest.
ARG BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-hygon-dtk26.04:2.3.0
# Vendor kernel source: the Hygon CI image dev/0.5.18 used before this
# two-wheel image, tag 0.5.18-hygon-ci-20261015 (pushed 2026-10-15), pinned
# by digest. It is the only published copy of the HCU operator package
# sglang_kernel 0.4.2.post2+das.dtk2604 (torch 2.10.0, DTK 26.04, Python
# 3.10); the package is not on flagos-pypi-hygon. Only the two sgl_kernel
# directories below are taken from it; nothing else of that image enters this
# one. Provenance and removal gate: docker/hygon/README.md.
ARG VENDOR_KERNEL_IMAGE=harbor.baai.ac.cn/plugin/sglang-plugin-fl@sha256:d21327c133c4abd40297cf717278bd9190397916a544dc84cbfe9068f09b6c96
FROM ${VENDOR_KERNEL_IMAGE} AS vendor_kernel
FROM ${BASE_IMAGE}

# Vendor sgl_kernel package and its dist-info, copied from the vendor_kernel
# stage into the Runtime's site-packages (same Python 3.10 line on both images).
COPY --from=vendor_kernel \
    /usr/local/lib/python3.10/dist-packages/sgl_kernel \
    /flagos/lib/python3.10/site-packages/sgl_kernel
COPY --from=vendor_kernel \
    /usr/local/lib/python3.10/dist-packages/sglang_kernel-0.4.2.post2+das.dtk2604.torch2100.2607100943.gd00664.dist-info \
    /flagos/lib/python3.10/site-packages/sglang_kernel-0.4.2.post2+das.dtk2604.torch2100.2607100943.gd00664.dist-info

# Index strategy unsafe-first-match: first-index stops at the Hygon index for
# a name it carries without a matching version (evidence: docker/hygon/README.md).
ARG FLAGOS_INDEX=https://resource.flagos.net/repository/flagos-pypi-hygon/simple
ARG TENCENT_INDEX=https://mirrors.cloud.tencent.com/pypi/simple
ARG PROXY_INDEX=https://resource.flagos.net/repository/pypi-proxy/simple

# One uv resolver install: constraints, excludes and wheels are read-only bind
# mounts that never enter an image layer, and no standalone triton is installed
# (the base /opt/flagtree tree is the compiler). Evidence: docker/hygon/README.md
RUN --mount=type=bind,source=artifacts,target=/tmp/artifacts,readonly \
    /usr/local/bin/uv pip install --python /flagos/bin/python3 \
      --no-cache \
      --index "$FLAGOS_INDEX" \
      --index "$TENCENT_INDEX" \
      --default-index "$PROXY_INDEX" \
      --index-strategy unsafe-first-match \
      --constraints /tmp/artifacts/runtime-constraints.txt \
      --excludes /tmp/artifacts/runtime-0.5.18.excludes.txt \
      '/tmp/artifacts/xgrammar-0.2.1+flagos.hcu1-cp310-cp310-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl' \
      '/tmp/artifacts/sglang-0.5.18+flagos.hcu1-cp310-cp310-linux_x86_64.whl[srt_empty,runtime_common]' \
      '/tmp/artifacts/sglang_fl-0.1.0-py3-none-any.whl[hygon]' \
      # pytest is not a plugin dependency. Added 2026-12-03 by owner decision:
      # bare containers need it because the Runtime's flash_attn wheel imports
      # pytest at module level without declaring it (build-infra#1708), and
      # downstream runs pytest suites of its own. Remove once the runtime
      # wheel drops the undeclared import and the owner signs off.
      pytest==9.1.1
