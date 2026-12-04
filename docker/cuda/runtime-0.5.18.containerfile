# syntax=docker/dockerfile:1.7
# NVIDIA SGLang 0.5.18 two-wheel image on the operations Runtime.
# Assembly only, plus the CUDA Toolkit view the JIT consumers need (bottom of
# file; why it is here: docker/cuda/README.md). Build inputs are recorded in
# docker/cuda/README.md.
# Moving semver tag per the Runtime owner; the build records the resolved digest.
ARG BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-nvidia-cuda13.3:2.3.0
FROM ${BASE_IMAGE}

# The public PyPI mirror the resolver uses.
ARG RUNTIME_INDEX=https://mirrors.cloud.tencent.com/pypi/simple

# One uv resolver install. The wheels, constraints and exclusion list are
# read-only bind mounts, so they never enter an image layer. The single
# excluded distribution is triton: the Runtime provides the compiler as the
# /opt/flagtree module tree, and its FlagGems 5.4.0 is incompatible with
# standalone Triton 3.7.x. Nothing is installed, uninstalled or stubbed for it.
RUN --mount=type=bind,source=artifacts,target=/tmp/artifacts,readonly \
    /usr/local/bin/uv pip install --python /flagos/bin/python3 \
      --no-cache \
      --default-index "$RUNTIME_INDEX" \
      --constraints /tmp/artifacts/runtime-constraints.txt \
      --excludes /tmp/artifacts/runtime-0.5.18.excludes.txt \
      '/tmp/artifacts/sglang-0.5.18-cp312-cp312-manylinux_2_34_x86_64.whl' \
      '/tmp/artifacts/sglang_fl-0.1.0-py3-none-any.whl[nvidia]' \
      # pytest is not a plugin dependency. Added 2026-12-03 by owner decision,
      # in lockstep with the other two-wheel images: bare containers need it
      # because the Hygon Runtime's flash_attn wheel imports pytest at module
      # level without declaring it (build-infra#1708), and downstream runs
      # pytest suites of its own. Remove once the runtime wheel drops the
      # undeclared import and the owner signs off.
      pytest==9.1.1

# The [nvidia] extra installs cuda-toolkit[nvcc] under site-packages/nvidia/cu13,
# a layout no JIT consumer treats as a Toolkit root (they read CUDA_HOME, then
# nvcc on PATH, then /usr/local/cuda, which on the Runtime base has no bin/).
# Export that root and add the two names the wheel layout lacks: lib64 (the
# JIT links -L${CUDA_HOME}/lib64 -lcudart) and the unversioned libcudart.so.
ENV CUDA_HOME=/flagos/lib/python3.12/site-packages/nvidia/cu13 \
    CUDA_PATH=/flagos/lib/python3.12/site-packages/nvidia/cu13
RUN ln -sfn lib "${CUDA_HOME}/lib64" \
 && ln -sfn libcudart.so.13 "${CUDA_HOME}/lib/libcudart.so"
ENV PATH="${CUDA_HOME}/bin:${PATH}"
