# NVIDIA: SGLang 0.5.18 two-wheel image on the operations Runtime

[`runtime-0.5.18.containerfile`](runtime-0.5.18.containerfile) assembles the
image on the NVIDIA operations Runtime: the Runtime base (moving tag `2.3.0`,
resolved to a digest at build time) plus one uv resolver install of the
SGLang 0.5.18 wheel and `sglang_fl[nvidia]`. The image sets no environment
variable and ships no platform artifact.

## Build

The build context carries only the inputs the containerfile mounts, under
`artifacts/`; none of them is committed:

| Input | Content |
|---|---|
| `sglang-0.5.18-cp312-cp312-manylinux_2_34_x86_64.whl` | the published SGLang 0.5.18 wheel, SHA256 `fba7bb31a5de4c014945cbc50e9357c9253cc965a423736c324b2aaccd2270dc` |
| `sglang_fl-0.1.0-py3-none-any.whl` | this repository, built from the commit under test |
| `runtime-constraints.txt` | `pip freeze --all` of the exact Runtime base, so the resolver can never replace a Runtime distribution |
| `runtime-0.5.18.excludes.txt` | copy of the file in this directory |

```bash
docker build --build-arg BASE_IMAGE=<runtime@digest> \
  -f docker/cuda/runtime-0.5.18.containerfile -t <image-tag> <context>
```

The moving Runtime tag is resolved to a digest first; the constraints are read
from that same digest and it is the `BASE_IMAGE` of the build. Build and
verification scripts are not part of the repository.

## What the image relies on

| Need | Owner | Where |
|---|---|---|
| Triton compiler (`/opt/flagtree`, 3.6.0) | Runtime | its login profile puts the slot on `PYTHONPATH`; `setup.sh` selects it for the job |
| CUDA compiler for JIT (FlashInfer, SGLang JIT) | `sglang_fl[nvidia]` | the extra installs `cuda-toolkit[nvcc]`; the containerfile exports its layout as `CUDA_HOME`/`CUDA_PATH` and adds `lib64/libcudart.so`, so every process sees the Toolkit, not only the one that imported the plugin |
| `sglang_fl` activation | tests | SGLang entry points; `tests/platforms/nvidia.yaml` |
| HF offline switches | CI | `.github/configs/nvidia.yml`, `container_options` |

At job time `.github/scripts/nvidia/setup.sh` installs the pinned test runner
(`test-requirements.txt`) and proves the installed-wheel contract
(`verify_environment.py`): the plugin under test is the installed wheel, never
the checkout.
