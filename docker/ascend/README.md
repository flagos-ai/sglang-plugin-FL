# Ascend 910C: SGLang 0.5.18 two-wheel CI image

[`runtime-0.5.18.containerfile`](runtime-0.5.18.containerfile) assembles the
CI image on the Ascend operations Runtime (`flagos-runtime-ascend-cann9.2.1-910c`,
moving tag `2.3.0`, resolved to a digest at build time): the Runtime base, the
vendor `sgl_kernel_npu` package copied from the previous CI image, and one uv
resolver install of `sglang[srt_empty,runtime_common]` and `sglang_fl[ascend]`.
The image sets no environment variable.

## The sgl_kernel_npu gap

The Runtime ships no `sgl_kernel_npu` wheel. SGLang 0.5.18 imports it
module-level while loading the NPU attention backends and the MoE top-k, so
the plugin wheel carries the gap (`vendor/ascend/`). The image itself carries
the vendor `sgl_kernel_npu` (see [Vendor sgl_kernel_npu](#vendor-sgl_kernel_npu));
a real wheel always wins over the placeholder, so the guard and the fallbacks
below only act in an image without it:

- `import_guard.py` — a placeholder finder (real wheel always wins) that lets
  the imports succeed; unknown operators fail loudly when called;
- `sgl_kernel_npu_fallbacks.py` — real implementations for the operators the
  CI matrix calls: SGLang's own Triton GDN kernels (chunk, gating, fused
  decode) and plain-PyTorch `l1_norm` / `npu::causal_conv1d`;
- `early.py` — installs both during platform discovery, before SGLang imports
  its layers.

Not implemented, by the same policy as Hygon: the MTP/speculative operators
(`fused_gdn_gating_kernel_without_sigmoid`, `causal_conv1d_verify`,
`mamba_state_update_triton`, the `kda_*` family, `solve_tril`). The Ascend CI
matrix (`tests/platforms/ascend.yaml`) is nograph eager without MTP and does
not reach them; the placeholder raises on first use instead of mis-answering.
`torchair` (graph mode only) is likewise absent on this Runtime; every CI
case runs `*_nograph` and the plugin's compile-backend hook raises loudly if
graph mode is requested. Both gaps are Runtime-owned.

## Build

The build context carries only the inputs the containerfile mounts, under
`artifacts/`; none of them is committed:

| Input | Content |
|---|---|
| `sglang-0.5.18-py3-none-any.whl` | SGLang 0.5.18 built from upstream commit `71de97b` (`python/pyproject_other.toml`) |
| `sglang_fl-0.1.0-py3-none-any.whl` | this repository, built from the commit under test |
| `runtime-constraints.txt` | `pip freeze --all` of the exact Runtime base, so the resolver can never replace a Runtime distribution |

```bash
docker build --build-arg BASE_IMAGE=<runtime@digest> \
  -f docker/ascend/runtime-0.5.18.containerfile -t <image-tag> <context>
```

### Vendor sgl_kernel_npu

`sgl_kernel_npu 2026.9.0` is on no FlagOS index; its only published copy is the
Ascend 910C CI image dev/0.5.18 used before this one:
`harbor.baai.ac.cn/plugin/sglang-plugin-fl:0.2.0-ascend-cann921-flagtree070-pyarrow25-20261120@sha256:037caa98e33bedd7d1652b0c513bff0721b5a309e8b18754583d419d0cd4b5ab`
(pushed 2026-11-20). The containerfile brings it in as a stage
(`FROM ${VENDOR_KERNEL_IMAGE} AS vendor_kernel`, source pinned by digest) and
copies only the `sgl_kernel_npu/` directory and its dist-info into the
Runtime's site-packages. The build needs no local file and is the same on any
host. Nothing else of that image enters this one.

This is the one `COPY` in the Ascend two-wheel recipe, decided by the
repository owner. Once the package is published to a FlagOS index it becomes
a plain dependency of the `[ascend]` extra and the `COPY` is removed.

The moving Runtime tag is resolved to a digest first; the constraints are read
from that same digest and it is the `BASE_IMAGE` of the build. Build and
verification scripts are not part of the repository.

## What the image relies on

| Need | Owner | Where |
|---|---|---|
| `/opt/flagtree` compiler slot (`BASH_ENV=/etc/bash_env.sh` sources it into `sys.path`) | Runtime | exported by every non-interactive bash; the test steps declare `shell: bash` because container steps default to `sh` |
| CANN / torch_npu / FlagGems / FlagCX / shmem | Runtime | printed by the job-time verifier, never pinned |
| plugin activation | tests | SGLang entry points, loaded once `torch_npu` reports devices |
| `sgl_kernel_npu` | image | vendor package copied from the previous CI image at build time; the plugin's placeholder + fallbacks (`vendor/ascend/`) only act without it |
| HF offline switches | CI | `.github/configs/ascend.yml`, `container_options` |

At job time `.github/scripts/ascend/setup.sh` installs the pinned test runner
(`test-requirements.txt`) and proves the installed-wheel contract
(`verify_environment.py`): the plugin under test is the installed wheel, never
the checkout, and the test tooling install left the Runtime inventory
untouched.
