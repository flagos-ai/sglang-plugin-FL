# Ascend 910C: SGLang 0.5.18 two-wheel CI image

[`runtime-0.5.18.containerfile`](runtime-0.5.18.containerfile) assembles the
CI image on the Ascend operations Runtime (`flagos-runtime-ascend-cann9.0.0-910c`,
moving tag `2.3.0`, resolved to a digest at build time): the Runtime base, the
matching vendor `sgl_kernel_npu` wheel, and one uv resolver install of
`sglang[srt_empty,runtime_common]`, `sglang_fl[ascend]` and the pinned `pytest`
a bare container needs. The image sets no environment variable.

## The sgl_kernel_npu gap

The Runtime ships no `sgl_kernel_npu` distribution. SGLang 0.5.18 imports it
module-level while loading the NPU attention backends and the MoE top-k. The
image closes the gap with the real vendor wheel; the plugin wheel stays
byte-identical to the target branch and ships no placeholder or fallback for
it. An image without the wheel fails at the eager import exactly as upstream
behaves. Every CI case runs `*_nograph`; graph mode is outside this image
contract.

## Build

The build context carries only the inputs the containerfile mounts, under
`artifacts/`; none of them is committed:

| Input | Content |
|---|---|
| `sglang-0.5.18-py3-none-any.whl` | SGLang 0.5.18 built from upstream commit `71de97b` (`python/pyproject_other.toml`) |
| `sglang_fl-0.1.0-py3-none-any.whl` | this repository, built from the commit under test |
| `vendor-kernel.zip` | public `sgl-kernel-npu 2026.9.0.post12` A3 archive for torch 2.10 / Python 3.11 / CANN 9.0.0 |
| `runtime-constraints.txt` | distribution inventory of the exact Runtime base, so the resolver can never replace a Runtime distribution |
| `product-constraints.txt` | product resolver policy for this Runtime/SGLang pairing; currently `pandas~=2.2` because the Runtime's `ms-service-profiler` declares that range |

The Runtime constraints are generated from the exact base image's own Python
environment. Product constraints are separate: SGLang's closure resolves
`pandas` 3.x, while the Runtime's `ms-service-profiler` requires `pandas~=2.2`.
The product policy keeps that Runtime-owned requirement intact without changing
the Runtime or adding a plugin dependency.

```bash
docker build --build-arg BASE_IMAGE=<runtime@digest> \
  -f docker/ascend/runtime-0.5.18.containerfile -t <image-tag> <context>
```

### Vendor sgl_kernel_npu

The public release is
[`sgl-project/sgl-kernel-npu 2026.9.0.post12`](https://github.com/sgl-project/sgl-kernel-npu/releases/tag/2026.9.0.post12).
The main archive is:

```text
sgl-kernel-npu-2026.9.0.post12-torch2.10.0-py311-cann9.0.0-a3-aarch64.zip
sha256:474aa98b8f7115dd89a962533d1f1a594e15606f8ac626af4300e8f9f7c6a10d
```

The containerfile extracts only the `sgl_kernel_npu-*.whl` from that archive
and installs it with `--no-deps`. The archive also contains matching `deep_ep`,
`attentions` and `torch_memory_saver` wheels; they are not installed because
SGLang's DeepEP dispatcher is optional and the current CI matrix does not
select it. The archive and extraction directory are read-only bind-mount
inputs and are removed by an EXIT trap in the same layer; they do not remain
in the image.

The release also publishes companion `custom-ops` and `ops-transformer`
archives. They are not installed by this recipe: the two-wheel contract carries
the `sgl_kernel_npu` distribution, and the companion installers would add CANN
OPP mutations that the Runtime-owned image contract avoids. They are recorded
as optional A/B inputs, not shipped dependencies:

```text
custom-ops-2026.9.0.post12-torch2.10.0-cann9.0.0-a3-aarch64.zip
sha256:a413b672c09fd0ed6de8103152df9f2f2740e4ba685213ed8306345bca6c913d

ops-transformer-2026.9.0.post12-torch2.10.0-cann9.0.0-a3-aarch64.zip
sha256:f318c700a0ccfae0297a03dc34429affee67f251fcc3ce2614cf3086440037b0
```

Once the package is published to a FlagOS index it becomes a plain dependency
of the `[ascend]` extra and this vendor-kernel installation step is removed.

The moving Runtime tag is resolved to a digest first; the constraints are read
from that same digest and it is the `BASE_IMAGE` of the build. Build and
verification scripts are not part of the repository.

## What the image relies on

| Need | Owner | Where |
|---|---|---|
| `/opt/flagtree` compiler slot (`BASH_ENV=/etc/bash_env.sh` sources it into `sys.path`) | Runtime | exported by every non-interactive bash; the test steps declare `shell: bash` because container steps default to `sh` |
| CANN / torch_npu / FlagGems / FlagCX / shmem | Runtime | printed by the job-time verifier, never pinned |
| plugin activation | tests | SGLang entry points, loaded once `torch_npu` reports devices |
| `sgl_kernel_npu` | image | matching public vendor wheel installed at build time; the plugin wheel is byte-identical to the target branch and ships no placeholder or fallback |
| HF offline switches | CI | `.github/configs/ascend.yml`, `container_options` |

At job time `.github/scripts/ascend/setup.sh` installs the pinned test runner
(`test-requirements.txt`) and proves the installed-wheel contract
(`verify_environment.py`): the plugin under test is the installed wheel, never
the checkout, and the test tooling install left the Runtime inventory
untouched.
