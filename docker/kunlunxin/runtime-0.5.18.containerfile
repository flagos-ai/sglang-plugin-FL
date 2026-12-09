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
# index yet; the ENV below preloads them. The Runtime's Bash environment
# (BASH_ENV) exposes PYTHONPATH.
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

# What every process in this image needs, so that a container started
# without the CI configuration behaves the same (docker/kunlunxin/README.md).
#   LD_PRELOAD  the six shared libraries the vendor sglang_kernel wheel links
#               against and the Runtime does not ship, in dependency order.
#               LD_PRELOAD rather than LD_LIBRARY_PATH: the Runtime sets
#               LD_LIBRARY_PATH for its own stack and a container variable
#               replaces it instead of extending it.
#   CUDA_HOME   the Runtime ships NVIDIA's nvcc and no Kunlunxin compiler;
#               a CUDA_HOME without one makes each SGLang JIT load fail and
#               fall back to the non-JIT kernel, which the P800 can run.
#   SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK  upstream asserts sglang-kernel
#               >= 0.4.6.post1 on CUDA-like platforms; the vendor kernel is
#               pinned below that.
#   SGLANG_FL_DIST_BACKEND  FlagCX is a Runtime wheel: selected by name.
#   SGLANG_FORCE_COARSE_WAR_BARRIER  the scheduler waits on the forward
#               stream instead of the shared-read event.
ENV LD_PRELOAD=/flagos/lib/python3.12/site-packages/sglang_fl_kunlunxin_libs/lib/libunwind.so.8.0.1:/flagos/lib/python3.12/site-packages/sglang_fl_kunlunxin_libs/lib/libgflags.so.2.2.2:/flagos/lib/python3.12/site-packages/sglang_fl_kunlunxin_libs/lib/libglog.so.0.4.0:/flagos/lib/python3.12/site-packages/sglang_fl_kunlunxin_libs/lib/libnl-3.so.200.26.0:/flagos/lib/python3.12/site-packages/sglang_fl_kunlunxin_libs/lib/libnl-route-3.so.200.26.0:/flagos/lib/python3.12/site-packages/sglang_fl_kunlunxin_libs/lib/libibverbs.so.1.14.39.0
ENV CUDA_HOME=/usr/local/xpu \
    SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1 \
    SGLANG_FL_DIST_BACKEND=flagcx \
    SGLANG_FORCE_COARSE_WAR_BARRIER=1
