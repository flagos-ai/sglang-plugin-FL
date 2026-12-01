# Ascend 910C: SGLang 0.5.18 two-wheel CI image

[`runtime-0.5.18.containerfile`](runtime-0.5.18.containerfile) assembles the
CI image on the Ascend operations Runtime (`flagos-runtime-ascend-cann9.2.1-910c`,
moving tag `2.3.0`, resolved to a digest at build time): the Runtime base plus
one uv resolver install of `sglang[srt_empty,runtime_common]` and
`sglang_fl[ascend]`. The image sets no environment variable and ships no
platform artifact.

## The sgl_kernel_npu gap

The Runtime ships no `sgl_kernel_npu` wheel. SGLang 0.5.18 imports it
module-level while loading the NPU attention backends and the MoE top-k, so
the plugin wheel carries the gap (`vendor/ascend/`):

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

The moving Runtime tag is resolved to a digest first; the constraints are read
from that same digest and it is the `BASE_IMAGE` of the build. Build and
verification scripts are not part of the repository.

## What the image relies on

| Need | Owner | Where |
|---|---|---|
| `/opt/flagtree` compiler slot (`BASH_ENV=/etc/bash_env.sh` sources it into `sys.path`) | Runtime | exported by every non-interactive bash; the test steps declare `shell: bash` because container steps default to `sh` |
| CANN / torch_npu / FlagGems / FlagCX / shmem | Runtime | printed by the job-time verifier, never pinned |
| plugin activation | tests | SGLang entry points, loaded once `torch_npu` reports devices |
| `sgl_kernel_npu` | plugin | placeholder + fallbacks (`vendor/ascend/`) |
| HF offline switches | CI | `.github/configs/ascend.yml`, `container_options` |

At job time `.github/scripts/ascend/setup.sh` installs the pinned test runner
(`test-requirements.txt`) and proves the installed-wheel contract
(`verify_environment.py`): the plugin under test is the installed wheel, never
the checkout, and the test tooling install left the Runtime inventory
untouched.
