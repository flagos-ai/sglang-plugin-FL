# Kunlunxin XPU: SGLang 0.5.18 two-wheel CI image

[`runtime-0.5.18.containerfile`](runtime-0.5.18.containerfile) assembles the
CI image on the Kunlunxin operations Runtime: the Runtime base (moving tag
`2.3.0`, resolved to a digest at build time) plus one uv resolver install of
`sglang[srt_empty,runtime_common]` and `sglang_fl[kunlunxin]`. The image sets
no environment variable and builds nothing.

## Build

The build context carries only the inputs the containerfile mounts, under
`artifacts/`; none of them is committed:

| Input | Content |
|---|---|
| `sglang-0.5.18-py3-none-any.whl` | SGLang 0.5.18 built from upstream commit `71de97b` (`python/pyproject_other.toml`); the Kunlunxin backend needs no SGLang patch |
| `sglang_fl-0.1.0-py3-none-any.whl` | this repository, built from the commit under test |
| `runtime-constraints.txt` | `pip freeze --all` of the exact Runtime base, so the resolver can never replace a Runtime distribution |
| `runtime-0.5.18.excludes.txt` | copy of the file in this directory |
| `sglang_fl_kunlunxin_libs-0.1.0-py3-none-linux_x86_64.whl` | the shared libraries `sglang_kernel` links against and the Runtime does not ship; not on any index, so not in the extra |

```bash
docker build --build-arg BASE_IMAGE=<runtime@digest> \
  -f docker/kunlunxin/runtime-0.5.18.containerfile -t <image-tag> <context>
```

The moving Runtime tag is resolved to a digest first; the constraints are read
from that same digest and it is the `BASE_IMAGE` of the build.

## Wheels beyond the two application wheels

The Kunlunxin backend is built on the vendor `sgl_kernel` package (the
`torch.ops.sgl_kernel.klx_*` ops) and on `fla_xpu_ops`; the Runtime ships
neither. The extra names both exactly; the third is listed by the
containerfile by path because no index serves it yet:

| Wheel | Content | SHA256 |
|---|---|---|
| `sglang_kernel-0.4.5+31f0f9249-cp39-abi3-linux_x86_64.whl` | Kunlunxin SGLang kernel build for the Runtime's Python 3.12 and XRE line, from the FlagOS Kunlunxin index | `d6c05242af1a16501aa5b5eae6be2be0011dcd17442c7d6ab68b3fd9352be4e7` |
| `flash_linear_attention-0.4.2+7227d7e-cp312-cp312-linux_x86_64.whl` | ships the top-level `fla_xpu_ops` module, from the same index | `f22ec142b7f28c444e42df7af776af052189119b03479f8d5283262cf52477cd` |
| `sglang_fl_kunlunxin_libs-0.1.0-py3-none-linux_x86_64.whl` | the shared libraries `sglang_kernel` links against and the Runtime does not ship (below) | `afff707eea069c18c5dbf2974d6e127bca60faaa60e45ed64d67d3667e3cbb8f` |

The kernel's native modules need `libglog.so.0` and `libibverbs.so.1`, which
no path of the Runtime provides. `sglang_fl_kunlunxin_libs` carries them and
their own `readelf -d` NEEDED closure, extracted from Ubuntu 22.04 (the
Runtime's distribution); everything else they need is already in the base:

| Library | Ubuntu 22.04 package |
|---|---|
| `libglog.so.0` | `libgoogle-glog0v5` `0.5.0+really0.4.0-2` |
| `libgflags.so.2.2` | `libgflags2.2` `2.2.2-2` |
| `libunwind.so.8` | `libunwind8` `1.3.2-2build2.1` |
| `libibverbs.so.1` | `libibverbs1` `39.0-1` |
| `libnl-3.so.200` | `libnl-3-200` `3.5.0-0.1` |
| `libnl-route-3.so.200` | `libnl-route-3-200` `3.5.0-0.1` |

The dynamic loader searches system directories only. The plugin is not
modified for this: the containerfile sets `LD_PRELOAD` to the six libraries
in dependency order, so every process in the image has them before
`import sgl_kernel`. `LD_PRELOAD` rather than `LD_LIBRARY_PATH` because the
Runtime already sets `LD_LIBRARY_PATH` for its own XPU stack and a container
variable replaces it rather than extending it (an `LD_LIBRARY_PATH` holding
only the wheel breaks `torch_xmlir`).

The containerfile `ENV` carries everything the image needs to run outside
CI: `LD_PRELOAD`, `CUDA_HOME`, `SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK`,
`SGLANG_FL_DIST_BACKEND` and `SGLANG_FORCE_COARSE_WAR_BARRIER`. The operator
list for FlagGems lives in the plugin itself
(`sglang_fl/dispatch/config/kunlunxin.yaml`). `.github/configs/kunlunxin.yml`
adds only what belongs to a CI job.

## What the image relies on

| Need | Owner | Where |
|---|---|---|
| `PYTHONPATH=/opt/flagtree` | Runtime | `BASH_ENV=/etc/bash_env.sh`, exported by every non-interactive bash; the test steps declare `shell: bash` because container steps default to `sh` |
| FlagCX | Runtime | pip wheel; the image selects it with `ENV SGLANG_FL_DIST_BACKEND=flagcx` |
| the kernel's shared libraries | this repository | `sglang_fl_kunlunxin_libs` wheel; the image preloads them with `ENV LD_PRELOAD` |
| plugin activation (`SGLANG_PLUGINS`, `USE_FLAGGEMS`) | CI | `.github/configs/kunlunxin.yml`, `container_options` |
| `SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1` | image | `ENV` in the containerfile: upstream SGLang 0.5.18 asserts sglang-kernel >= 0.4.6.post1 on CUDA-like platforms (`srt/entrypoints/engine.py`), the vendor kernel is 0.4.5; dropped when the vendor publishes a newer build |
| `flashinfer`, `deep_gemm` | plugin | import placeholders (`vendor/kunlunxin/import_guard.py`); SGLang imports both eagerly and the Runtime ships neither |

At job time `.github/scripts/kunlunxin/setup.sh` installs the pinned test
runner (`test-requirements.txt`) and proves the installed-wheel contract
(`verify_environment.py`): the plugin under test is the installed wheel, never
the checkout; the test tooling install left the Runtime inventory untouched;
the extra's wheels are present and `sgl_kernel` imports with its klx ops.
What the Runtime owns (torch, FlagTree, FlagGems, FlagCX versions) is printed,
not asserted.

## Resolver policy

| Block | Observed failure without it | Owner | Removal gate |
|---|---|---|---|
| `--index-strategy unsafe-first-match` with the FlagOS Kunlunxin index before the Tencent mirror | The default `first-index` stops at the first index that carries a name: with either index first the resolution fails (`xgrammar==0.2.1` is not on the Kunlunxin index, `sglang-kernel==0.4.5+31f0f9249` is not on the Tencent mirror); the Kunlunxin index alone cannot serve the SGLang closure | this repository | one index serving the whole install, or uv resolving per requirement |
| `--excludes triton` | `xgrammar==0.2.1` requires triton on Linux x86_64, but the Runtime's compiler is the `/opt/flagtree` module tree without a pip distribution | this repository | the same closure resolving identically without the exclusion |

Consequence of the index order, recorded rather than hidden: two closure
packages that both indexes carry come from the Kunlunxin index,
`compressed-tensors==0.17.0+flagos` and `filelock==3.29.0` (the Tencent-only
plan gives `0.15.0.1` and `4.3.2`). No Runtime distribution changes: the
install adds 126 packages and upgrades, downgrades or removes none. `pip
check` reports one line after the install, the excluded
`xgrammar 0.2.1 requires triton`.

## Run

```bash
docker run -itd --name kunlunxin-sglang-ci-verify \
  --network=host --ipc=host --privileged --shm-size=512g \
  -v /data/models:/data/models \
  -v /data/models/Qwen:/models \
  <image-tag> bash
```

## GitHub CI

Kunlunxin shares the unit / functional / benchmark / e2e workflows. See
[kunlunxin.yml](../../.github/configs/kunlunxin.yml). Model trees are mounted
from the host `/data/models` to `/data/models`.

Current CI image:
`harbor.baai.ac.cn/flagos-dev/sglang-plugin-fl@sha256:66f8e7b22cd1bf38c0c6d41092fe26496040e7ae2080b8221bf98eedeaae5610`
on Runtime `sha256:185c1f3d548585f6c643ee125ec2f9e414d070def9e568df829cf52612be884d`.
