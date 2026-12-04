# syntax=docker/dockerfile:1.7
# SGLang 0.5.18 two-wheel CI image on the T-Head PPU operations runtime.
# Assembly only; build and evidence are recorded in docker/thead/README.md.
# Moving semver tag per the Runtime owner; the build records the resolved digest.
ARG BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-thead-ppu2.1.0:2.3.0
# Vendor kernel source: the T-Head CI image dev/0.5.18 used before this
# two-wheel image, tag 0.5.18-thead-20261028 (pushed 2026-10-28), pinned by
# digest. It is the only published copy of the PPU operator package
# sglang_kernel 0.4.2.post2+v0.1.0.ppu2.1.0 (torch 2.10.0, Python 3.12); the
# package is not on any FlagOS index. Only the two sgl_kernel directories
# below are taken from it; nothing else of that image enters this one.
# Upstream SGLang 0.5.18 asserts sglang-kernel >= 0.4.6.post1 on CUDA-like
# platforms, so the CI configuration sets
# SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1 alongside the other container env
# (see .github/configs/thead.yml). Provenance and removal gate:
# docker/thead/README.md.
ARG VENDOR_KERNEL_IMAGE=harbor.baai.ac.cn/plugin/sglang-plugin-fl@sha256:fbf1fb254dd0382ffc38229342987472a626a19a66f511e89dd341f051bd648b
FROM ${VENDOR_KERNEL_IMAGE} AS vendor_kernel
FROM ${BASE_IMAGE}

# Vendor sgl_kernel package and its dist-info, copied from the vendor_kernel
# stage into the Runtime's site-packages (same Python 3.12 line on both
# images).
COPY --from=vendor_kernel \
    /usr/local/lib/python3.12/site-packages/sgl_kernel \
    /flagos/lib/python3.12/site-packages/sgl_kernel
COPY --from=vendor_kernel \
    /usr/local/lib/python3.12/site-packages/sglang_kernel-0.4.2.post2+v0.1.0.ppu2.1.0.dist-info \
    /flagos/lib/python3.12/site-packages/sglang_kernel-0.4.2.post2+v0.1.0.ppu2.1.0.dist-info

# The Runtime's own package index (its PIP_INDEX_URL) serves the SGLang closure.
ARG RUNTIME_INDEX=https://mirrors.cloud.tencent.com/pypi/simple

# One uv resolver install. The constraints, exclusion list and wheels are
# read-only bind mounts, so they never enter an image layer; no standalone
# triton is installed (the Runtime's /opt/flagtree tree is the compiler). The
# Runtime's Bash environment (BASH_ENV) exposes PYTHONPATH; the plugin
# activation variables live with the test configuration
# (tests/platforms/thead.yaml, env_defaults).
RUN --mount=type=bind,source=artifacts,target=/tmp/artifacts,readonly \
    /usr/local/bin/uv pip install --python /flagos/bin/python3 \
      --no-cache \
      --default-index "$RUNTIME_INDEX" \
      --constraints /tmp/artifacts/runtime-constraints.txt \
      --excludes /tmp/artifacts/runtime-0.5.18.excludes.txt \
      '/tmp/artifacts/sglang-0.5.18-py3-none-any.whl[srt_empty,runtime_common]' \
      '/tmp/artifacts/sglang_fl-0.1.0-py3-none-any.whl[thead]' \
      # pytest is not a plugin dependency. Added 2026-12-03 by owner decision,
      # in lockstep with the other two-wheel images: bare containers need it
      # because the Hygon Runtime's flash_attn wheel imports pytest at module
      # level without declaring it (build-infra#1708), and downstream runs
      # pytest suites of its own. Remove once the runtime wheel drops the
      # undeclared import and the owner signs off.
      pytest==9.1.1
