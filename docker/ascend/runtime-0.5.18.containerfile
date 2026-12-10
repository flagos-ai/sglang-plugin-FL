# SGLang 0.5.18 two-wheel CI image on the Ascend 910C operations Runtime
# (CANN 9.0.0, torch_npu 2.10, Python 3.11, FlagTree under /opt/flagtree).
# Assembly only; build and evidence are recorded in docker/ascend/README.md.
# Moving semver tag per the Runtime owner; the build records the resolved
# digest in staging-record.txt.
ARG BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-ascend-cann9.0.0-910c:2.3.0
FROM ${BASE_IMAGE}

# The public PyPI mirror the resolver uses; the Runtime configures no index
# of its own (only a trusted host for its file store). Override with
# --build-arg RUNTIME_INDEX=<url> if the mirror is unreachable from the
# build host.
ARG RUNTIME_INDEX=https://mirrors.cloud.tencent.com/pypi/simple

# The Runtime ships no sgl_kernel_npu distribution. The public A3 release
# 2026.9.0.post12 matches this Runtime exactly: torch 2.10, Python 3.11 and
# CANN 9.0.0. Install only the vendor kernel wheel; the archive and extraction
# directory stay outside the image layer through a read-only bind mount and
# an EXIT trap. Provenance and the optional companion assets are documented
# in docker/ascend/README.md.
RUN --mount=type=bind,source=artifacts,target=/tmp/artifacts,readonly \
    set -eu; \
    work="$(mktemp -d)"; \
    trap 'rm -rf "$work"' EXIT; \
    cd "$work"; \
    /flagos/bin/python3 -m zipfile -e /tmp/artifacts/vendor-kernel.zip kernel; \
    set -- kernel/sgl_kernel_npu-*.whl; \
    test "$#" -eq 1; \
    test -f "$1"; \
    /usr/local/bin/uv pip install --python /flagos/bin/python3 \
      --no-cache --no-deps --no-index "$1"

# One uv resolver install. The constraints and wheels are read-only bind
# mounts, so they never enter an image layer; the constraints are the
# Runtime's own distribution inventory read from the exact base, so the
# resolver can never replace a Runtime distribution. No standalone triton
# resolves on this Runtime (its compiler is the /opt/flagtree module tree),
# and no exclusion list is needed. The Runtime's Bash environment (BASH_ENV)
# exposes that slot to every non-interactive bash; plugin activation happens
# through SGLang's entry points when torch_npu reports devices.
RUN --mount=type=bind,source=artifacts,target=/tmp/artifacts,readonly \
    /usr/local/bin/uv pip install --python /flagos/bin/python3 \
      --no-cache \
      --default-index "$RUNTIME_INDEX" \
      --constraints /tmp/artifacts/runtime-constraints.txt \
      --constraints /tmp/artifacts/product-constraints.txt \
      '/tmp/artifacts/sglang-0.5.18-py3-none-any.whl[srt_empty,runtime_common]' \
      '/tmp/artifacts/sglang_fl-0.1.0-py3-none-any.whl[ascend]' \
      # pytest is not a plugin dependency. Added 2026-12-03 by owner decision,
      # in lockstep with the other two-wheel images: bare containers need it
      # because the Hygon Runtime's flash_attn wheel imports pytest at module
      # level without declaring it (build-infra#1708), and downstream runs
      # pytest suites of its own. Remove once the runtime wheel drops the
      # undeclared import and the owner signs off.
      pytest==9.1.1
