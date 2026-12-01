# syntax=docker/dockerfile:1.7
# SGLang 0.5.18 two-wheel CI image on the Enflame TOPS 1.10.6 operations runtime
# (torch_gcu 2.11, FlagTree under /opt/flagtree).
# Assembly only; build and evidence are recorded in docker/enflame/README.md.
# Moving semver tag per the Runtime owner; the build records the resolved digest.
ARG BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-enflame-tops1.10.6:2.3.0
FROM ${BASE_IMAGE}

# The platform Nexus index is searched first (vendor builds: numpy, flash-attn,
# flagcx); the Nexus PyPI proxy serves the rest of the SGLang closure. Both are
# reachable without credentials.
ARG RUNTIME_INDEX=https://resource.flagos.net/repository/flagos-pypi-enflame/simple
ARG CLOSURE_INDEX=https://resource.flagos.net/repository/pypi-proxy/simple

# One uv resolver install. The constraints, exclusion list and wheels are
# read-only bind mounts, so they never enter an image layer; the constraints are
# the Runtime's own `pip freeze --all` read from the exact base, so the resolver
# can never replace a Runtime distribution. The exclusions are resolver policy
# for two requirements the Runtime cannot satisfy (see the excludes file). No
# standalone triton is installed (the Runtime's /opt/flagtree tree is the
# compiler). The image sets no environment variable: the Runtime's Bash
# environment (BASH_ENV) exposes PYTHONPATH, and plugin activation lives with
# the test configuration (tests/platforms/enflame.yaml, env_defaults).
RUN --mount=type=bind,source=artifacts,target=/tmp/artifacts,readonly \
    /usr/local/bin/uv pip install --python /flagos/bin/python3 \
      --no-cache \
      --default-index "$RUNTIME_INDEX" \
      --extra-index-url "$CLOSURE_INDEX" \
      --constraints /tmp/artifacts/runtime-constraints.txt \
      --excludes /tmp/artifacts/runtime-0.5.18.excludes.txt \
      '/tmp/artifacts/sglang-0.5.18-py3-none-any.whl[srt_empty,runtime_common]' \
      '/tmp/artifacts/sglang_fl-0.1.0-py3-none-any.whl[enflame]' \
      # The vendor operator package the Enflame backend calls directly. The
      # only GCU build on the platform index carries the stale dependency
      # closure of an older SGLang, which no resolver can satisfy next to
      # SGLang 0.5.18; the derived wheel below is that build with only its
      # Requires-Dist removed. Identity and removal gate: docker/enflame/README.md.
      /tmp/artifacts/sgl_kernel-0.3.20+torch.2.8.0.gcu.3.6.20260309.flagos1-cp312-cp312-linux_x86_64.whl \
      # pytest is not a plugin dependency. Added 2026-12-03 by owner decision,
      # in lockstep with the other two-wheel images: bare containers need it
      # because a Runtime wheel imports pytest at module level without
      # declaring it (build-infra#1708), and downstream runs pytest suites of
      # its own. Remove once the runtime wheel drops the undeclared import and
      # the owner signs off.
      pytest==9.1.1
