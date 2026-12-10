# syntax=docker/dockerfile:1.7
# SGLang 0.5.18 two-wheel CI image for Enflame S60: the previous Enflame CI
# image as the base, with the two application wheels under test installed on
# top. The base is the vendor stack the 0.5.18 backend is written against
# (driver userland 1.9.29, TopsRider 3.8.20260714, torch 2.11, torch_gcu
# 3.8.20260713, sglang-kernel 0.4.1) and the only published stack that carries
# a vendor sgl_kernel those hosts can run; no flagos-runtime release does
# (docker/enflame/README.md). Repo tag of the pinned digest:
# flagos-dev/flagrelease-qwen3-enflame-tree_0.7.0_enflame3.6-gems_5.5.0.dev0-sglang_0.5.18-plugin_0.1.0-cx_0.15.0.dev60_20261103-python_3.12.8-torch_2.11.0_cpu-torch_gcu_2.11.0_3.8.20260713-gpu_s60-arc_amd64-driver_1.10.6:latest
ARG BASE_IMAGE=harbor.baai.ac.cn/flagos-dev/sglang-plugin-fl@sha256:b6cc02d01b6d8dce1325f39c008ffbf5b377243a5c11fc179dd8f7dcfa708614
ARG UV_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-enflame-tops1.9.10@sha256:cf80f5ad904528ca24499acf9d5736c49a2f2eed9f281401a08fca2cd37cdef1
FROM ${UV_IMAGE} AS uv

FROM ${BASE_IMAGE}
# The base predates uv in the image; the resolver binary comes from a Runtime.
COPY --from=uv /usr/local/bin/uv /usr/local/bin/uv

ARG RUNTIME_INDEX=https://resource.flagos.net/repository/flagos-pypi-enflame/simple
ARG CLOSURE_INDEX=https://resource.flagos.net/repository/pypi-proxy/simple

RUN --mount=type=bind,source=artifacts,target=/tmp/artifacts,readonly \
    /usr/local/bin/uv pip install --python /usr/bin/python3 \
      --no-cache \
      --default-index "$RUNTIME_INDEX" \
      --extra-index-url "$CLOSURE_INDEX" \
      --constraints /tmp/artifacts/runtime-constraints.txt \
      --excludes /tmp/artifacts/runtime-0.5.18.excludes.txt \
      --reinstall-package sglang \
      --reinstall-package sglang_fl \
      '/tmp/artifacts/sglang-0.5.18-py3-none-any.whl[srt_empty,runtime_common]' \
      '/tmp/artifacts/sglang_fl-0.1.0-py3-none-any.whl[enflame]' \
      pytest==9.1.1 pytest-timeout==2.4.0 iniconfig==2.3.1 pluggy==1.7.0

# The pytest line is the pinned test runner at the exact versions of
# .github/scripts/enflame/test-requirements.txt, baked in by owner decision
# (2026-12-03), in lockstep with the other two-wheel images: a Runtime wheel
# imports pytest at module level without declaring it (build-infra#1708), so a
# bare container fails at import. The two plugins and their two libraries are
# pinned with it because this base carries older copies, and installing the
# runner at job time would otherwise replace four base distributions. It is not
# a plugin dependency; remove it once the Runtime wheel drops the undeclared
# import and the owner signs off. The pin also covers pytest-timeout and its
# two libraries (iniconfig, pluggy): this base carries older copies, so the
# job-time install would otherwise replace four base distributions.
