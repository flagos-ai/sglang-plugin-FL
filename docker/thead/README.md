# T-Head PPU: SGLang 0.5.18 two-wheel CI image

[`runtime-0.5.18.containerfile`](runtime-0.5.18.containerfile) assembles the
CI image on the T-Head operations Runtime: the Runtime base (moving tag
`2.3.0`, resolved to a digest at build time) plus one uv resolver install of
`sglang[srt_empty,runtime_common]` and `sglang_fl[thead]`. The image sets no
environment variable and ships no platform artifact.

## Build

The build context carries only the inputs the containerfile mounts, under
`artifacts/`; none of them is committed:

| Input | Content |
|---|---|
| `sglang-0.5.18-py3-none-any.whl` | SGLang 0.5.18 built from upstream commit `71de97b` (`python/pyproject_other.toml`) |
| `sglang_fl-0.1.0-py3-none-any.whl` | this repository, built from the commit under test |
| `runtime-constraints.txt` | `pip freeze --all` of the exact Runtime base, so the resolver can never replace a Runtime distribution |
| `runtime-0.5.18.excludes.txt` | copy of the file in this directory |

```bash
docker build --build-arg BASE_IMAGE=<runtime@digest> \
  -f docker/thead/runtime-0.5.18.containerfile -t <image-tag> <context>
```

The moving Runtime tag is resolved to a digest first; the constraints are read
from that same digest and it is the `BASE_IMAGE` of the build.

## What the image relies on

| Need | Owner | Where |
|---|---|---|
| `PYTHONPATH=/opt/flagtree` | Runtime | `BASH_ENV=/etc/bash_env.sh`, exported by every non-interactive bash; the test steps declare `shell: bash` because container steps default to `sh` |
| PPU collective library | Runtime | torch links the SDK's `libnccl.so.2`; nothing to add to `LD_LIBRARY_PATH` |
| plugin activation (`SGLANG_PLUGINS`, `USE_FLAGGEMS`, `SGLANG_FL_THEAD_MOE_FLAGGEMS`) | tests | `tests/platforms/thead.yaml`, `env_defaults` |
| `sgl_kernel` | plugin | semantic placeholder (`vendor/thead/import_guard.py`) |
| HF offline switches | CI | `.github/configs/thead.yml`, `container_options` |

At job time `.github/scripts/thead/setup.sh` installs the pinned test runner
(`test-requirements.txt`) and proves the installed-wheel contract
(`verify_environment.py`): the plugin under test is the installed wheel, never
the checkout, and the test tooling install left the Runtime inventory untouched.
