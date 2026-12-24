# Enflame GCU: SGLang 0.5.18 two-wheel CI image

[`runtime-0.5.18.containerfile`](runtime-0.5.18.containerfile) assembles the
CI image for Enflame S60: the previous Enflame CI image as the base, plus one
uv resolver install of `sglang[srt_empty,runtime_common]` and
`sglang_fl[enflame]`, reinstalled over the base's copies. The plugin in the
image is the wheel built from this repository and nothing else. The image sets
no environment variable of its own; the ones it has are inherited from the
base.

Published as `harbor.baai.ac.cn/flagos-dev/sglang-plugin-fl:0.5.18-enflame-ci-20261204`
(observed digest
`sha256:073ecb3abe2b73bfefd352adabcbe5354ceb563714e53f931592808ce42c413d`).

## Why the previous CI image is the base

The Enflame backend calls the vendor `sgl_kernel` package directly
(`rmsnorm`, `fused_add_rmsnorm`, `merge_state_v2`, `apply_rope_with_cos_sin_cache_inplace`,
`mrotary_embedding`, the fused-MoE and rotary operators, ...), so the image
must carry a real GCU build that the backend's operators exist in. Two things
have to hold at once on the CI hosts, which run the Enflame 1.9.29 kernel
driver: the image's driver userland must be able to create a device context
there, and the image must carry a vendor `sgl_kernel` with those operators
that loads against its torch.

Measured on the Harbor catalogue (2026-12-08 to 2026-12-10):

| Base | Driver userland | torch | Vendor `sgl_kernel` the backend can use | On the CI hosts |
|---|---|---|---|---|
| previous CI image (`sha256:b6cc02d01b6d8dce1325f39c008ffbf5b377243a5c11fc179dd8f7dcfa708614`) | 1.9.29 | 2.11.0 | yes: `sglang-kernel 0.4.1+torch.2.11.0.gcu.3.8.20260713` | yes, the full matrix is green |
| `flagos-runtime-enflame-tops1.9.10` 2.2.0 / 2.3.0 | 1.9.10 | 2.10.0 | no: no kernel in the image, and the 0.4.1 build needs an ATen operator set these releases do not export | device check passes, kernel import fails |
| `flagos-runtime-enflame-tops1.9.29` 2.3.0 | 1.9.29 | 2.13.0 | no: no kernel in the image; the 0.4.1 build predates the torch 2.13 C++ ABI | not run |
| `flagos-runtime-enflame-tops1.10.6` (all releases) | 1.10.6 | 2.11.0 | no kernel in the image | `import torch_gcu` fails: `dtu_context_create fail` |
| vendor vLLM image `plugin/enflame002-gcu300-…-pt213-x64-driver1.9.10:202612071554` | 1.5.20260929 | 2.13.0 | no kernel in the image; the 0.4.1 build predates the torch 2.13 C++ ABI | not run |

The platform index (`flagos-pypi-enflame`) serves one other GCU build,
`sgl-kernel 0.3.20+torch.2.8.0.gcu.3.6.20260309`; it lacks nine operators the
backend calls and aborts at import on every Runtime above, so it is not a
candidate. The torch 2.13 incompatibility is not bridgeable by a forwarder:
torch 2.13 moved `at::Tag` to `torch::headeronly::Tag` and inserted three
enumerators, so a 2.11-built kernel would pass misnumbered operator tags.

The base's repo tag is
`flagos-dev/flagrelease-qwen3-enflame-tree_0.7.0_enflame3.6-gems_5.5.0.dev0-sglang_0.5.18-plugin_0.1.0-cx_0.15.0.dev60_20261103-python_3.12.8-torch_2.11.0_cpu-torch_gcu_2.11.0_3.8.20260713-gpu_s60-arc_amd64-driver_1.10.6:latest`
(the `driver_1.10.6` in the name is a label; the image's userland is 1.9.29).

What the base carries beyond the two wheels stays as it is: the vendor stack
(torch 2.11, torch_gcu, TopsRider, ATen libraries, `sglang-kernel`, FlagGems,
flash_attn, transformers). Moving to a `flagos-runtime` base needs a
vendor `sgl-kernel` GCU build with the backend's operators against the
Runtime's torch, which belongs with the vendor and the Runtime owner.

## Build

The build context is assembled outside the repository: it carries only the
containerfile and a staged `artifacts/` directory, mounted read-only.

| Input | Content |
|---|---|
| `sglang-0.5.18-py3-none-any.whl` | SGLang 0.5.18 built from upstream commit `71de97b` (`python/pyproject_other.toml`) |
| `sglang_fl-0.1.0-py3-none-any.whl` | this repository, built from the commit under test |
| `runtime-constraints.txt` | `pip freeze --all` of the exact base, minus the eight lines the install pins itself (`pytest` and its plugins, `pytest-timeout`, `iniconfig`, `pluggy`), so the resolver can never replace another base distribution |
| `runtime-0.5.18.excludes.txt` | copy of the file in this directory |

```bash
docker build --platform linux/amd64 --provenance=false --sbom=false \
  -f docker/enflame/runtime-0.5.18.containerfile -t <image-tag> <context>
```

On an Apple Silicon host the three flags are required: without them the pushed
index carries only an arm64 manifest and the amd64 runners cannot pull it.
Check `docker buildx imagetools inspect <image-tag>` shows a single manifest
before publishing.

Packages resolve from the platform Nexus index first (`flagos-pypi-enflame`,
the vendor builds) and the Nexus PyPI proxy (`pypi-proxy`) for the rest of the
SGLang closure. Nothing is taken from a public mirror. The resolver binary is
copied from a Runtime image because the base predates uv.

## What the image adds

`pytest==9.1.1` is baked in by owner decision (2026-12-03), in lockstep with
the other two-wheel images: a Runtime wheel imports pytest at module level
without declaring it (build-infra#1708), so a bare container fails at import.
It is pinned together with `pytest-timeout`, `iniconfig` and `pluggy` at the
exact versions of `.github/scripts/enflame/test-requirements.txt`, because the
base carries older copies and the job-time install would otherwise replace
them. It is not a plugin dependency; remove it once the Runtime wheel drops
the undeclared import and the owner signs off.

The `enflame` extra of `pyproject.toml` carries `pyarrow<26`: SGLang's
`datasets` dependency resolves pyarrow 26, which refuses to import on the
base's numpy 1.x.

## Job time

`.github/scripts/enflame/setup.sh` installs the pinned test runner
(`test-requirements.txt`; a no-op against the image) and proves the
installed-wheel contract with `verify_environment.py`: the SGLang and
sglang_fl wheels, the entry points SGLang resolves them by, the real vendor
`sgl_kernel` with every operator the backend calls, and that the test tooling
left the image's distributions untouched. What the base owns (torch_gcu,
FlagGems, FlagCX, flash_attn, transformers versions) is printed, never
asserted.

## Resolver exclusions

`runtime-0.5.18.excludes.txt` drops one package from resolution:

- `triton` — `xgrammar` requires it, but the base ships the compiler as the
  `/opt/flagtree` module tree without a pip distribution.
