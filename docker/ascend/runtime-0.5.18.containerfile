# syntax=docker/dockerfile:1.7
# SGLang 0.5.18 two-wheel CI image on the Ascend 910C operations runtime
# (CANN 9.2.1, torch_npu 2.13, FlagTree under /opt/flagtree).
# Assembly only; build and evidence are recorded in docker/ascend/README.md.
# Moving semver tag per the Runtime owner; the build records the resolved
# digest in staging-record.txt.
ARG BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-ascend-cann9.2.1-910c:2.3.0
# Vendor kernel source: the Ascend 910C CI image dev/0.5.18 used before this
# two-wheel image, tag 0.2.0-ascend-cann921-flagtree070-pyarrow25-20261120
# (pushed 2026-11-20), pinned by digest. It is the only published copy of the
# NPU operator package sgl_kernel_npu 2026.9.0 (torch_npu 2.13, CANN 9.2.1,
# Python 3.12); the package is on no FlagOS index. Only the two
# sgl_kernel_npu directories below are taken from it; nothing else of that
# image enters this one. Provenance and removal gate: docker/ascend/README.md.
ARG VENDOR_KERNEL_IMAGE=harbor.baai.ac.cn/plugin/sglang-plugin-fl@sha256:037caa98e33bedd7d1652b0c513bff0721b5a309e8b18754583d419d0cd4b5ab
FROM ${VENDOR_KERNEL_IMAGE} AS vendor_kernel
FROM ${BASE_IMAGE}

# Vendor sgl_kernel_npu package and its dist-info, copied from the
# vendor_kernel stage into the Runtime's site-packages (same Python 3.12 line
# on both images).
COPY --from=vendor_kernel \
    /flagos/lib/python3.12/site-packages/sgl_kernel_npu \
    /flagos/lib/python3.12/site-packages/sgl_kernel_npu
COPY --from=vendor_kernel \
    /flagos/lib/python3.12/site-packages/sgl_kernel_npu-2026.9.0.dist-info \
    /flagos/lib/python3.12/site-packages/sgl_kernel_npu-2026.9.0.dist-info

# The public PyPI mirror the resolver uses; the Runtime configures no index
# of its own (only a trusted host for its file store). Override with
# --build-arg RUNTIME_INDEX=<url> if the mirror is unreachable from the
# build host.
ARG RUNTIME_INDEX=https://mirrors.cloud.tencent.com/pypi/simple

# One uv resolver install. The constraints and wheels are read-only bind
# mounts, so they never enter an image layer (the vendor sgl_kernel_npu above
# is the only build input that does); the constraints are the
# Runtime's own `pip freeze --all` read from the exact base, so the resolver
# can never replace a Runtime distribution. No standalone triton resolves on
# this Runtime (its compiler is the /opt/flagtree module tree), and no
# exclusion list is needed. The Runtime's Bash environment (BASH_ENV) exposes
# that slot to every non-interactive bash; plugin activation happens through
# SGLang's entry points when torch_npu reports devices.
RUN --mount=type=bind,source=artifacts,target=/tmp/artifacts,readonly \
    /usr/local/bin/uv pip install --python /flagos/bin/python3 \
      --no-cache \
      --default-index "$RUNTIME_INDEX" \
      --constraints /tmp/artifacts/runtime-constraints.txt \
      '/tmp/artifacts/sglang-0.5.18-py3-none-any.whl[srt_empty,runtime_common]' \
      '/tmp/artifacts/sglang_fl-0.1.0-py3-none-any.whl[ascend]' \
      # pytest is not a plugin dependency. Added 2026-12-03 by owner decision,
      # in lockstep with the other two-wheel images: bare containers need it
      # because the Hygon Runtime's flash_attn wheel imports pytest at module
      # level without declaring it (build-infra#1708), and downstream runs
      # pytest suites of its own. Remove once the runtime wheel drops the
      # undeclared import and the owner signs off.
      pytest==9.1.1
