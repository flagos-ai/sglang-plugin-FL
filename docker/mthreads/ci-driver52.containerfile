# MUSA CI image for the z7hp7 runner pool (host driver 5.2.0).
#
# The old 0.2.0-musa-ci image is the validated SGLang 0.5.12 / torch 2.7.1 /
# MUSA 4.3.5 stack. It passes on the cfwcd pool (driver 3.3.5) but fails graph
# capture on z7hp7 (driver 5.2.0). Replacing only the toolkit is not enough:
# torch_musa 2.7.1 and the vendor extensions have a hard ABI dependency on the
# MUSA 4.x user-space libraries.
#
# Build the complete application stack on the MUSA 5.2 Runtime instead. The
# Runtime provides torch 2.9.1 + torch_musa 2.9.1 + torchada 0.1.117,
# FlagGems 5.4.0, FlagTree/Triton and the MUSA 5.2 toolkit. MATE, its
# FlashAttention/DeepGEMM wrappers, FlagCX, SGLang 0.5.12 and sgl-kernel are
# built against that exact stack.
ARG BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-mthreads-musa5.2.0@sha256:2e20f248539fcd0d3e22e7f2cdac752a0d1e6c02144b48c83780168ac893c763
ARG SHAREGPT_CACHE_IMAGE=harbor.baai.ac.cn/flagos-dev/sglang-plugin-fl@sha256:add2e610827d272f7255fbc14848819846f87a44eb18307daf44917b17637d87

FROM ${SHAREGPT_CACHE_IMAGE} AS sharegpt-cache

FROM ${BASE_IMAGE}

# The Runtime activates FlagTree through BASH_ENV; build steps need the same
# compiler environment as the CI shells.
SHELL ["/bin/bash", "-c"]

ENV PATH=/flagos/bin:${PATH} \
    PIP_INDEX_URL=https://resource.flagos.net/repository/flagos-pypi-mthreads/simple \
    PIP_EXTRA_INDEX_URL=https://mirrors.cloud.tencent.com/pypi/simple \
    PIP_TRUSTED_HOST=resource.flagos.net

RUN python -m pip install --no-cache-dir \
        "setuptools>=77" "setuptools-scm>=8,<10" wheel build \
        ninja "pybind11==3.0.3" packaging "mthreads-ml-py==2.4.3" && \
    PIP_EXTRA_INDEX_URL= python -m pip install --no-cache-dir --no-deps \
        --index-url https://dl.mthreads.com/repo/api/pypi/pypi/simple \
        "apache-tvm-ffi==0.1.11.post1+musa.1"

# MATE provides the MUSA attention/GEMM kernels and the FlashAttention-3 and
# DeepGEMM compatibility wrappers required by SGLang's srt_musa extra.
ARG MATE_VERSION=v0.2.0
RUN git clone --branch ${MATE_VERSION} --depth 1 \
        https://github.com/MooreThreads/mate /tmp/mate && \
    cd /tmp/mate && \
    git submodule update --init --recursive --depth 1 && \
    test "$(grep -c 'tvm_ffi_ext\._find_musa_home' mate/jit/cpp_ext.py)" -eq 3 && \
    sed -i 's|Path(tvm_ffi_ext\._find_musa_home())|Path(os.environ.get("MUSA_HOME", "/usr/local/musa"))|g' \
        mate/jit/cpp_ext.py && \
    ! grep -q 'tvm_ffi_ext\._find_musa_home' mate/jit/cpp_ext.py && \
    python -m build --wheel --no-isolation && \
    python -m pip install --no-cache-dir dist/mate-*.whl && \
    cd wrappers/flash-attention && \
    python -m build --wheel --no-isolation && \
    python -m pip install --no-cache-dir dist/flash_attn_3-*.whl && \
    cd ../DeepGEMM && \
    python -m build --wheel --no-isolation && \
    python -m pip install --no-cache-dir dist/deep_gemm-*.whl && \
    rm -rf /tmp/mate

# The plugin loads build/lib/libflagcx.so from FLAGCX_PATH and uses the
# packaged flagcx.api bindings shipped by the Runtime.
ARG FLAGCX_VERSION=v0.14.1
RUN git clone --branch ${FLAGCX_VERSION} --depth 1 \
        https://github.com/flagos-ai/FlagCX /opt/FlagCX && \
    cd /opt/FlagCX && \
    git submodule update --init --recursive --depth 1 && \
    make USE_MUSA=1 CCL_HOME=/usr/local/musa -j"$(nproc)" && \
    test -f build/lib/libflagcx.so && \
    python -c "from flagcx.api import FLAGCXLibrary; print('flagcx packaged API import OK')" && \
    rm -rf .git
ENV FLAGCX_PATH=/opt/FlagCX

# Preserve the Runtime package set while adding the SGLang closure. pip list
# emits name==version constraints; pip freeze would retain file:// URLs for
# the locally built MATE wheels after their source tree is removed.
RUN python -m pip list --format=freeze > /tmp/runtime-constraints.txt

# torchada and MATE JIT during the device-free sgl-kernel build. The Runtime
# ships GCC 11 headers, but mcc does not add them to its default include path.
ENV CPLUS_INCLUDE_PATH=/usr/include/c++/11:/usr/include/x86_64-linux-gnu/c++/11 \
    MATE_MUSA_ARCH_LIST=3.1 \
    TORCH_MUSA_ARCH_LIST=31

ARG SGLANG_VERSION=v0.5.12
RUN git clone --branch ${SGLANG_VERSION} --depth 1 --filter=blob:none --sparse \
        https://github.com/sgl-project/sglang /tmp/sglang && \
    cd /tmp/sglang && \
    git sparse-checkout set python sgl-kernel && \
    cd /tmp/sglang/python && \
    rm -f pyproject.toml && \
    mv pyproject_other.toml pyproject.toml && \
    printf 'triton\n' > /tmp/triton.excludes.txt && \
    uv pip install --python /flagos/bin/python --no-cache \
        --default-index https://resource.flagos.net/repository/flagos-pypi-mthreads/simple \
        --index https://mirrors.cloud.tencent.com/pypi/simple \
        --index-strategy unsafe-best-match \
        --excludes /tmp/triton.excludes.txt \
        -c /tmp/runtime-constraints.txt ".[srt_musa]" && \
    rm -rf /tmp/sglang/.git && \
    cd /tmp/sglang/sgl-kernel && \
    rm -f pyproject.toml && \
    mv pyproject_musa.toml pyproject.toml && \
    if ! grep -q '#include <flashinfer/sampling\.muh>' csrc/musa/top_k_top_p_sampling.mu; then \
        echo 'ERROR: flashinfer sampling.muh include not found; flashinfer pin changed?' >&2; exit 1; \
    fi && \
    sed -i 's|#include <flashinfer/sampling\.muh>|#include <flashinfer/sampling.cuh>|' \
        csrc/musa/top_k_top_p_sampling.mu && \
    mkdir -p /tmp/sgl-kernel-musa-deps && \
    git init -q /tmp/sgl-kernel-musa-deps/mutlass && \
    git -C /tmp/sgl-kernel-musa-deps/mutlass remote add origin \
        https://github.com/MooreThreads/mutlass.git && \
    git -C /tmp/sgl-kernel-musa-deps/mutlass fetch -q --depth 1 --filter=blob:none origin \
        3abd6a728aacd190df0d922514aca8a8bc3c46b7 && \
    git -C /tmp/sgl-kernel-musa-deps/mutlass checkout -q \
        3abd6a728aacd190df0d922514aca8a8bc3c46b7 && \
    git init -q /tmp/sgl-kernel-musa-deps/flashinfer && \
    git -C /tmp/sgl-kernel-musa-deps/flashinfer remote add origin \
        https://github.com/flashinfer-ai/flashinfer.git && \
    git -C /tmp/sgl-kernel-musa-deps/flashinfer fetch -q --depth 1 --filter=blob:none origin \
        bc29697ba20b7e6bdb728ded98f04788e16ee021 && \
    git -C /tmp/sgl-kernel-musa-deps/flashinfer checkout -q \
        bc29697ba20b7e6bdb728ded98f04788e16ee021 && \
    SETUPTOOLS_SCM_PRETEND_VERSION=0.4.2.post2 \
        SGLANG_MUSA_SKIP_THIRD_PARTY=1 MTGPU_TARGET=mp_31 \
        SGLANG_MUSA_THIRD_PARTY_DIR=../../sgl-kernel-musa-deps \
        python setup_musa.py install && \
    rm -rf /tmp/sglang /tmp/sgl-kernel-musa-deps /tmp/runtime-constraints.txt /tmp/triton.excludes.txt

ENV TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    PYTHONPATH=/opt/flagtree \
    MTHREADS_VISIBLE_DEVICES=all \
    SGLANG_USE_MUSA_FUSED_KERNEL=1 \
    TORCH_COMPILE_DISABLE=1 \
    HF_HOME=/opt/hf-cache \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

RUN python -m pip install --no-cache-dir \
        pytest pytest-cov pytest-timeout pytest-json-report pytest-metadata \
        numpy requests ruff pyyaml

# Reuse the exact ShareGPT cache baked into the validated CI image.
COPY --from=sharegpt-cache /opt/hf-cache /opt/hf-cache

WORKDIR /workspace

RUN python -c "import importlib.metadata as m; \
        print('torch', m.version('torch')); \
        print('torch_musa', m.version('torch_musa')); \
        print('torchada', m.version('torchada')); \
        print('mate', m.version('mate')); \
        print('flash_attn_3', m.version('flash_attn_3')); \
        print('deep-gemm', m.version('deep-gemm')); \
        print('sglang', m.version('sglang')); \
        print('sglang-kernel', m.version('sglang-kernel')); \
        print('flag_gems', m.version('flag_gems'))"
