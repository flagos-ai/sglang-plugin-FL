# Enflame GCU: SGLang 0.5.18 two-wheel CI image

[`runtime-0.5.18.containerfile`](runtime-0.5.18.containerfile) assembles the
CI image on the Enflame operations Runtime (`flagos-runtime-enflame-tops1.10.6`,
moving tag `2.3.0`, resolved to a digest at build time): the Runtime base plus
one uv resolver install of `sglang[srt_empty,runtime_common]`,
`sglang_fl[enflame]`, the vendor operator wheel (below) and `pytest==9.1.1`.
The image sets no environment variable.

## The vendor operator wheel

The Enflame backend calls the vendor `sgl_kernel` package directly
(`rmsnorm`, `fused_add_rmsnorm`, `merge_state_v2`, ...), so the image must
carry a real GCU build; nothing is stubbed. The platform index
(`flagos-pypi-enflame`) serves exactly one, under the name `sgl-kernel`;
`sglang-kernel` does not exist there. Its wheel metadata still carries the
dependency closure of an older SGLang (`black==25.1.0`, `openai==1.99.1`,
...), which no resolver can satisfy next to SGLang 0.5.18, so the build
installs a derived copy:

| Wheel | Derivation | SHA256 |
|---|---|---|
| `sgl_kernel-0.3.20+torch.2.8.0.gcu.3.6.20260309.flagos1-cp312-cp312-linux_x86_64.whl` | input `sgl_kernel-0.3.20+torch.2.8.0.gcu.3.6.20260309-cp312-cp312-linux_x86_64.whl` from `flagos-pypi-enflame` (SHA256 `501ef7cb7196ea8345ecc40666c8477b5184aa5616982c78807e09b8d10dd51e`); every `Requires-Dist` line removed, `Version` set to the local version in the file name; every other file is byte-identical to the input | `59c4e3839bbc13ffc89c2deee7b002a311d50c1cee91ca611274a2d1c8f2b334` |

The derivation tool is not shipped with this repository. The derived wheel
is a probe artifact pending the owner's decision: the long-term fix is a
GCU `sgl-kernel` build published by the vendor with current metadata, which
the `enflame` extra would then declare.

`pytest` is baked in by owner decision (2026-12-03), in lockstep with the
other two-wheel images: a Runtime wheel imports pytest at module level
without declaring it (build-infra#1708), so a bare container fails at
import. It is not a plugin dependency; remove it once the Runtime wheel
drops the undeclared import and the owner signs off.

## Build

The build context is assembled outside the repository: it carries only this
containerfile and the staged `artifacts/` directory, all mounted read-only.

| Input | Content |
|---|---|
| `sglang-0.5.18-py3-none-any.whl` | SGLang 0.5.18 built from upstream commit `71de97b` (`python/pyproject_other.toml`) |
| `sglang_fl-0.1.0-py3-none-any.whl` | this repository, built from the commit under test |
| `runtime-constraints.txt` | `pip freeze --all` of the exact Runtime base, so the resolver can never replace a Runtime distribution |
| `runtime-0.5.18.excludes.txt` | copy of the file in this directory |
| `sgl_kernel-0.3.20+torch.2.8.0.gcu.3.6.20260309.flagos1-cp312-cp312-linux_x86_64.whl` | the vendor operator wheel, see below |

```bash
docker build --build-arg BASE_IMAGE=<runtime@digest> \
  -f docker/enflame/runtime-0.5.18.containerfile -t <image-tag> <context>
```

The moving Runtime tag is resolved to a digest first; the constraints are read
from that same digest and it is the `BASE_IMAGE` of the build.

Packages resolve from the platform Nexus index first (`flagos-pypi-enflame`,
the vendor builds) and the Nexus PyPI proxy (`pypi-proxy`) for the rest of the
SGLang closure. Nothing is taken from a public mirror.

## What the image relies on

| Need | Owner | Where |
|---|---|---|
| `PYTHONPATH=/opt/flagtree` | Runtime | `BASH_ENV=/etc/bash_env.sh`, exported by every non-interactive bash; the test steps declare `shell: bash` because container steps default to `sh` |
| torch_gcu, flash_attn, flag_gems, flagcx | Runtime | preinstalled |
| `sgl_kernel` | vendor wheel | the derived operator wheel above |
| plugin activation (`SGLANG_PLATFORM`, `SGLANG_PLUGINS`, `SGLANG_FL_DIST_BACKEND`) | tests | `tests/platforms/enflame.yaml`, `env_defaults` |

At job time `.github/scripts/enflame/setup.sh` installs the pinned test runner
(`test-requirements.txt`) and proves the installed-wheel contract: the plugin
under test is the installed wheel, never the checkout, and the test tooling
install left the Runtime inventory untouched.

## Resolver exclusions

`runtime-0.5.18.excludes.txt` drops two packages from resolution because the
Runtime cannot satisfy them and must stay untouched:

- `triton` — `xgrammar==0.2.1` requires it, but the Runtime ships the compiler
  as the `/opt/flagtree` module tree without a pip distribution;
- `transformers` — sglang requires `==5.12.1`, the Runtime's vendor package
  `enflame-modelopt` requires `<=4.57.6`. sglang runs on the Runtime's
  transformers; `pip check` reports the unsatisfied sglang requirement.
