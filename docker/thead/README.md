# T-Head PPU: SGLang 0.5.18 two-wheel CI image

[`runtime-0.5.18.containerfile`](runtime-0.5.18.containerfile) assembles the
CI image on the T-Head operations Runtime: the Runtime base (moving tag
`2.3.0`, resolved to a digest at build time), the vendor `sglang_kernel`
package copied from the previous CI image, and one uv resolver install of
`sglang[srt_empty,runtime_common]`, `sglang_fl[thead]` and the pinned
`pytest`. The image sets no environment variable and ships no platform
artifact. The plugin wheel is byte-identical to the target branch: per the
owner's 2026-12-03 ruling an image that carries the vendor operator runs the
plugin exactly as `dev/0.5.18` ships it.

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

### Vendor sgl_kernel

`sglang_kernel 0.4.2.post2+v0.1.0.ppu2.1.0` is on no FlagOS index; its only
published copy is the T-Head CI image dev/0.5.18 used before this one:
`harbor.baai.ac.cn/plugin/sglang-plugin-fl:0.5.18-thead-20261028@sha256:fbf1fb254dd0382ffc38229342987472a626a19a66f511e89dd341f051bd648b`
(pushed 2026-10-28). The containerfile brings it in as a stage
(`FROM ${VENDOR_KERNEL_IMAGE} AS vendor_kernel`, source pinned by digest) and
copies only the `sgl_kernel/` directory and its dist-info into the Runtime's
site-packages. Nothing else of that image enters this one. This is the one
`COPY` in the T-Head two-wheel recipe, decided by the repository owner; it
becomes a plain dependency of the `[thead]` extra once the package is
published to a FlagOS index. Upstream SGLang 0.5.18 asserts
`sglang-kernel >= 0.4.6.post1` on CUDA-like platforms, so the CI configuration
sets `SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1` alongside the other container
env (`.github/configs/thead.yml`, `container_options`) until the vendor kernel
reaches that version; the gate bypass is CI-owned configuration, not an image
variable. With the real wheel installed, the plugin's own semantic finder
(dev code, `vendor/thead/import_guard.py`) yields to it as designed.

## What the image relies on

| Need | Owner | Where |
|---|---|---|
| `PYTHONPATH=/opt/flagtree` | Runtime | `BASH_ENV=/etc/bash_env.sh`, exported by every non-interactive bash; the test steps declare `shell: bash` because container steps default to `sh` |
| PPU collective library | Runtime | torch links the SDK's `libnccl.so.2`; nothing to add to `LD_LIBRARY_PATH` |
| plugin activation (`SGLANG_PLUGINS`, `USE_FLAGGEMS`, `SGLANG_FL_THEAD_MOE_FLAGGEMS`) | tests | `tests/platforms/thead.yaml`, `env_defaults` |
| `sgl_kernel` | image | vendor package copied from the previous CI image at build time; the dev plugin's semantic finder yields to the real wheel |
| HF offline switches | CI | `.github/configs/thead.yml`, `container_options` |

At job time `.github/scripts/thead/setup.sh` installs the pinned test runner
(`test-requirements.txt`) and proves the installed-wheel contract
(`verify_environment.py`): the plugin under test is the installed wheel, never
the checkout, and the test tooling install left the Runtime inventory untouched.
