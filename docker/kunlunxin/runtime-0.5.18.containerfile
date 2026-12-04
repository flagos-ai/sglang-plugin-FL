# syntax=docker/dockerfile:1.7
# SGLang 0.5.18 two-wheel CI image on the Kunlunxin XPU operations runtime.
# Assembly only; build and evidence are recorded in docker/kunlunxin/README.md.
# Moving semver tag per the Runtime owner; the build records the resolved digest.
ARG BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-kunlunxin-xre5.37.1:2.3.0
FROM ${BASE_IMAGE}

# The FlagOS Kunlunxin index serves the vendor kernel wheels of the kunlunxin
# extra; the Tencent mirror serves the rest of the SGLang closure. Neither
# index serves the whole install and each carries names the other resolves
# differently, so uv takes the first index that has a matching version
# (evidence: docker/kunlunxin/README.md).
ARG KUNLUNXIN_INDEX=https://resource.flagos.net/repository/flagos-pypi-kunlunxin/simple
ARG PYPI_INDEX=https://mirrors.cloud.tencent.com/pypi/simple

# One uv resolver install. The constraints, exclusion list and wheels are
# read-only bind mounts, so they never enter an image layer; no standalone
# triton is installed (the Runtime's /opt/flagtree tree is the compiler). The
# shared libraries the vendor kernel needs are a staged wheel, not on any
# index yet, preloaded through LD_PRELOAD in the CI configuration
# (.github/configs/kunlunxin.yml); the Runtime's Bash
# environment (BASH_ENV) exposes PYTHONPATH, and the plugin activation
# variables live with the CI configuration (.github/configs/kunlunxin.yml).
RUN --mount=type=bind,source=artifacts,target=/tmp/artifacts,readonly \
    /usr/local/bin/uv pip install --python /flagos/bin/python3 \
      --no-cache \
      --index "$KUNLUNXIN_INDEX" \
      --default-index "$PYPI_INDEX" \
      --index-strategy unsafe-first-match \
      --constraints /tmp/artifacts/runtime-constraints.txt \
      --excludes /tmp/artifacts/runtime-0.5.18.excludes.txt \
      '/tmp/artifacts/sglang-0.5.18-py3-none-any.whl[srt_empty,runtime_common]' \
      '/tmp/artifacts/sglang_fl-0.1.0-py3-none-any.whl[kunlunxin]' \
      '/tmp/artifacts/sglang_fl_kunlunxin_libs-0.1.0-py3-none-linux_x86_64.whl'
