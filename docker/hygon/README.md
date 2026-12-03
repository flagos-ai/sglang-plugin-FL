# 海光 BW1000：SGLang 0.5.18 empty 环境运行说明

[容器配方](empty-0.5.18.containerfile)保留原镜像的 DTK Torch、FlagTree、
FlagGems 和 native FlagCX。运行前需要设置以下环境变量；在宿主机直跑和进入
容器后执行 Python 时都应检查这些设置。

## 构建与启动

在海光宿主机的仓库根目录构建。安装、构建和模型验收耗时较长，应在 `tmux`
会话中运行。可以通过 `PIP_INDEX_URL` 指定可用的包镜像；不要设置全局 HTTP
代理。容器配方会保存并核对基底设备栈版本与 FlagTree 编译器文件 SHA256，
依赖冲突时构建失败，避免覆盖厂商 Torch 或安装独立 Triton。

```bash
tmux new -s hygon-upgrade

docker build --network=host \
  -f docker/hygon/empty-0.5.18.containerfile \
  -t sglang-fl:hygon-0.5.18 .

# 仅使用实际分配的空闲设备。此处以 2、3 号卡为例。
docker run -d --name hygon-sglang-0518 \
  --network=host --ipc=host --privileged \
  --group-add video --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
  --device=/dev/kfd --device=/dev/mkfd --device=/dev/dri \
  -v /opt/hyhal:/opt/hyhal:ro \
  -v /public-flash/models:/models:ro \
  -e HIP_VISIBLE_DEVICES=2,3 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
  --entrypoint /usr/bin/env sglang-fl:hygon-0.5.18 \
  -u ROCR_VISIBLE_DEVICES -u CUDA_VISIBLE_DEVICES sleep infinity

docker exec -it hygon-sglang-0518 bash
```

清除设备筛选变量的操作只作用于上面的容器主进程。每次 `docker exec` 执行
Python 时也应检查环境，或使用下面的形式显式清除：

```bash
docker exec hygon-sglang-0518 /usr/bin/env \
  -u ROCR_VISIBLE_DEVICES -u CUDA_VISIBLE_DEVICES \
  python .github/scripts/hygon/verify_environment.py \
    --plugin-root /opt/sglang-plugin-fl \
    --baseline /opt/hygon-vendor-baseline.json --require-gpu --min-gpus 2
```

已在原始 empty 基底上保留并验证的版本：

| 组件 | 海光版本 |
|---|---|
| Python | 3.10.12 |
| SGLang | 0.5.18（应用本目录 HCU 源码补丁） |
| Torch | 2.10.0+das.opt1.dtk2604.2606151054.g98b1a8 |
| FlagTree | 0.6.1+hcu3.6 |
| FlagGems | 5.4.0.dev0 |
| sglang-kernel | 0.4.2.post2+das.dtk2604.torch2100.2607100943.gd00664 |
| flash-attn | 2.8.3+das.opt1.dtk2604.torch2100.2606131113.gebb4fa |

## 安装前应用 SGLang 源码补丁

必须对 **SGLang v0.5.18 源码**应用
[`sglang-v0.5.18-hcu.patch`](sglang-v0.5.18-hcu.patch)，然后再安装 SGLang。
仅安装或更新插件无法修复这一上游导入问题：量化注册表在插件补丁执行前就会
根据 HIP 标记导入 AMD Quark/AITER 内核；HCU 同样使用 HIP，但不提供这些内核。

容器配方负责这一安装顺序。手动从源码部署时，在安装 SGLang 前执行：

```bash
export PLUGIN_ROOT=/opt/sglang-plugin-fl
export SGLANG_SOURCE_ROOT=/opt/sglang-0.5.18
cd "$SGLANG_SOURCE_ROOT"
git apply --check "$PLUGIN_ROOT/docker/hygon/sglang-v0.5.18-hcu.patch"
git apply "$PLUGIN_ROOT/docker/hygon/sglang-v0.5.18-hcu.patch"
```

之后按容器配方安装该 SGLang 源码与插件。补丁仅让海光跳过三个不适用的 AMD
Quark 量化入口；HCU 的 HIP 判别保留，AMD 原有分支不变。若显式选择这些
Quark MXFP4/Int4FP8 路径，会得到说明 HCU 不支持的错误。BF16 模型导入不再
依赖这些 AMD 内核。不要通过安装 AMD AITER 覆盖基底设备栈。

源码 gate 回归可以在不加载 GPU 库的情况下执行；这不替代完整 Engine 验收：

```bash
cd "$PLUGIN_ROOT"
SGLANG_HCU_UPSTREAM_SOURCE="$SGLANG_SOURCE_ROOT" \
  python -m pytest -q tests/unit_tests/hygon/test_quark_source_guard.py
```

## Torch 自动加载与设备选择

基底镜像还安装了名为 `flagcx` 的 pip 包，其可选 Torch device extension 是
CUDA 构建。Torch 自动加载该扩展时会尝试加载 `libcudart.so.12`，导致海光环境
中 `import torch` 失败。必须在启动 Python 前设置：

```bash
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
```

插件显式加载自己的 native FlagCX wrapper；上述设置用于关闭 Torch 的可选设备
扩展自动加载，不会关闭插件的 FlagCX 通信路径。容器配方与
[`hygon` 测试配置](../../tests/platforms/hygon.yaml)均提供此默认值。
测试配置保留 shell 中已设置的值，因此仍应确认外部环境没有将它覆盖为 `1`。

海光设备筛选统一使用 `HIP_VISIBLE_DEVICES`。清除其它筛选变量，避免同一设备
列表被重复过滤。以下示例使用空闲的 2、3 号设备；按实际分配替换编号。
容器内编号取决于容器挂载的设备及其可见性映射。

```bash
unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES
export HIP_VISIBLE_DEVICES=2,3
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export FLAGCX_PATH=/sgl-workspace/FlagCX
export SGLANG_FL_DIST_BACKEND=flagcx
```

## 环境检查与模型验收

在仓库根目录执行。`--baseline` 对应镜像构建时从原始设备栈保存的版本文件及
相邻 `.modules.json`；版本与模块 SHA256 检查不代表模型推理已经通过。

```bash
python .github/scripts/hygon/verify_environment.py \
  --plugin-root "$PWD" \
  --baseline /opt/hygon-vendor-baseline.json \
  --require-gpu --min-gpus 2

# TP2/PP1，eager decode；依次运行 inference、serving、concurrent。
python tests/run.py --platform hygon --device bw1000 --scope e2e

# TP2/PP1，标准 full decode graph；prefill 保持 eager。
python tests/run.py --platform hygon --device bw1000_graph --scope e2e
```

`--require-gpu` 实际比较海光 BF16 Torch、FlagOS `silu_and_mul` 和 reference
GemmaRMSNorm 的数值结果。empty 策略不选用 native `rms_norm`，验证器不会把
native RMSNorm ABI 或执行结果声称为已验证。完整 Engine、图重放及 TP/PP
通信应由相应模型验收确认。

保留上面的设备筛选和 Torch 环境设置后，也可以运行仓库示例：

```bash
MODEL_PATH=/models/Qwen3.6-27B TP_SIZE=2 \
  python examples/qwen3_6_27b_offline_inference.py

MODEL_PATH=/models/Qwen3.6-35B-A3B TP_SIZE=2 \
  python examples/qwen3_6_35b_a3b_offline_inference.py
```

这些验收配置不会自动选择 GPU。运行前确认 `HIP_VISIBLE_DEVICES` 对应已分配的
空闲设备；直接运行示例同样需要在 `import torch` 之前设置自动加载开关。

## MTP：Qwen3.6-27B / 35B-A3B（单机 eager 已验收）

本节对应 [PR #149](https://github.com/flagos-ai/sglang-plugin-FL/pull/149) 的单机海光 MTP 实现。
已验运行时代码为 `c46d2258b2362f0ea171b30781683138f8c8de1b`；PR 当前尚未合并。
两款正式 BF16 模型在下述 eager 配置完成了批量与 MTP/baseline 文本回归。
设备栈沿用原镜像，插件需要使用包含本次改动的源码。在已准备的容器内取得该版本：

```bash
git clone --no-checkout https://github.com/flagos-ai/sglang-plugin-FL.git sglang-plugin-FL-mtp
cd sglang-plugin-FL-mtp
git fetch origin refs/pull/149/head
git checkout --detach c46d2258b2362f0ea171b30781683138f8c8de1b
```

从该 checkout 按上文配方构建；已发布的
`0.5.18-hygon-ci-20261015` 镜像提供设备栈，需要另行安装当前插件源码。
沿用该镜像时，在 `docker run` 中挂载当前仓库
`-v "$PWD":/opt/sglang-plugin-fl`，并在容器内安装，保留厂商依赖：

```bash
cd /opt/sglang-plugin-fl
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
python -m pip install --no-deps --no-build-isolation -e .
```

两模型均需包含完整 MTP head 的正式 BF16 checkpoint；配置中的 MTP 字段不能
代替实际权重。插件会检查真实 loader 加载的参数及融合分片，缺失即失败。
模型分别只读挂载到 `/models/Qwen3.6-27B` 与 `/models/Qwen3.6-35B-A3B`。
例如，35B 位于 `/public-flash/lishuaiao/models-hf-bf16/Qwen3.6-35B-A3B` 时，
在 `docker run` 中另加
`-v /public-flash/lishuaiao/models-hf-bf16/Qwen3.6-35B-A3B:/models/Qwen3.6-35B-A3B:ro`。

在宿主机 `tmux` 会话中使用已准备的容器，先完成上文 GPU 环境检查，再逐模型
执行完整示例。`HIP_VISIBLE_DEVICES` 必须是实际分配的两张空闲卡；保留每次日志
和原始退出码。

```bash
set -euo pipefail
cd /opt/sglang-plugin-fl
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES
: "${HIP_VISIBLE_DEVICES:?先指定已分配的两张海光卡}"
export SGLANG_PLUGINS=sglang_fl
export SGLANG_FL_DIST_BACKEND=flagcx
export FLAGCX_PATH=/sgl-workspace/FlagCX

MODEL_PATH=/models/Qwen3.6-27B TP_SIZE=2 \
  python examples/qwen3_6_27b_mtp_inference.py \
    --disable-cuda-graph --disable-piecewise-cuda-graph \
    --disable-overlap-schedule

MODEL_PATH=/models/Qwen3.6-35B-A3B TP_SIZE=2 \
  python examples/qwen3_6_27b_mtp_inference.py \
    --disable-cuda-graph --disable-piecewise-cuda-graph \
    --disable-overlap-schedule
```

受控配置为单机 TP2/PP1、BF16 模型及 KV、HCU attention、同步 eager 执行，
使用 `EAGLE`、3 steps、topk=1、4 draft tokens，同一 checkpoint 提供 MTP head。
这里的 3 steps 不是 `EAGLE3` 算法。示例固定 page64、context4096、
`mem_fraction_static=0.70`、`max_running_requests=16`、`chunked_prefill_size=4096`，
关闭 radix cache、两阶段 graph 与 overlap scheduling。每次创建 MTP 或 baseline
Engine 前都会重设 Torch 自动加载开关；启动 Python 前仍需设置上述环境。

当前实现明确拒绝 MTP graph、topk>1 分叉树和启用 overlap 的配置。
Engine B4 批量文本已验收；其它拓扑及 MTP 视觉、C64 高并发和 HTTP 入口尚未验收。这些边界来自当前软件实现与
验证范围。普通非 MTP decode graph 的既有使用方式保持不变。

完整验收保留 baseline 比较，要求语义契约、64-token teacher-forced 检查、
实际 speculative 计数和各 scheduler 接受长度严格大于 2 的检查全部通过，
并核对原始退出与资源清理。不要用 `--skip-baseline` 的局部结果、权重覆盖日志
或组件测试代替完整验收；示例的单请求 tok/s 仅用于诊断。

### 实机回归（2026-10-23）

| 检查 | Qwen3.6-27B | Qwen3.6-35B-A3B |
|---|---|---|
| MTP / baseline 完整文本示例 | 30 次调用、24 项语义检查通过 | 30 次调用、24 项语义检查通过 |
| 教师强制数值检查 | 64 token；最大 logprob 差 0.242519；近似并列 0、违规 0 | 64 token；最大 logprob 差 0.331164；近似并列 1、违规 0 |
| 完整示例 scheduler 窗口平均接受长度 | 2.9916667 | 2.8444444 |
| 批量 MTP | 4 批 × 4 请求，16 项语义、token、logprob、top5 与实际 speculative 计数通过 | 4 批 × 4 请求，16 项语义、token、logprob、top5 与实际 speculative 计数通过 |
| 独立统计探针 | 实际 256 输出 token、91 次 verify；不计入 16 条批量请求 | 实际 256 输出 token、100 次 verify；不计入 16 条批量请求 |

236 项海光单元测试与 19 项真实 GPU 数值测试均通过、无跳过。两模型的原始
驱动/docker-exec 退出码均为 0，完整响应和源码哈希经独立审计；本任务容器
停止前后已分配 GPU 均释放至约 2 MiB。scheduler 诊断和 resource_tracker
警告保留，不能据此宣称每个 rank 自然退出或没有 IPC 泄漏。

批量统计与独立探针分开计数，scheduler 窗口均值与整段 token/verify 比值分开记录。
全部生成请求核对了实际 output IDs 和长度；数值重评分范围为每模型 64 个
teacher-forced token。示例的单请求 tok/s 仅用于诊断，没有受控 MTP 加速比结论。

海光 speculative logprob 另修复了合法 `-1` padding 的高级索引语义，并复用上游
稳定行归一化计算，保留温度、输出 dtype、top-k 和指定 token 概率等行为。
原 GPU 输入和 `rtol=1e-5`、`atol=2e-5` 门槛保持不变。

## 已验证范围（2026-10-14）

SGLang v0.5.18 tag 对应 `71de97b264b04dcd514cf904003028aefe9775c8`。
本次验收保留原始 empty 镜像的 DTK、FlagTree、FlagGems、厂商 kernel 和
native FlagCX；7 个厂商 wheel 版本及 FlagTree 三个编译器文件 SHA256 均一致。

| 验收项 | 源码 | 范围与结果 |
|---|---|---|
| 插件与环境回归 | `32f4411` | 本地 183 项插件测试、32 项验证器测试及 5 个子检查通过；另 5 项依赖实际 SGLang 的 API 用例在 HCU 环境通过 |
| 两模型完整 TP2/PP1 矩阵 | `8029ba2` | Qwen3.6-27B、Qwen3.6-35B-A3B 各在 eager 与 full decode graph 下通过 inference、serving、concurrent，共 12/12 轮；包含文本、4 项图片语义、HTTP 插件激活/分发和 text/VL/mixed 各 16 请求并发 |
| 最终镜像复验 | `32f4411` | GPU 环境检查、27B graph 的 5020-token 长输入及 27B/35B graph 两题文本均通过，任务退出码为 0 |
| 原生 FlagCX | `8029ba2` / `32f4411` | 单机 2 rank，以及最终版本物理双机 4 rank 的 FP32/BF16 AllReduce、FP32 AllGather 误差均为 0，禁止回退，显式释放 communicator |
| 页表专项 | `a6706de` | 真实 GPU 对 4097/8192 长度、非顺序请求索引、尾部清理和稳定 int32 缓冲通过逐元素校验 |
| 单机 TP1/PP2 | 27B `a6706de`；35B `8029ba2` | 两模型均通过两题文本和 Engine shutdown |
| 最终版本物理双节点 TP2/PP2 | `32f4411` | 两模型各通过 54 个语义请求（2 text、4 VL、text/VL/mixed 各 16 并发）；四 rank 同步并自然退出，两端原始进程退出码为 0，四卡显存均恢复约 99.5% 空闲 |

`a6706de` 与 `8029ba2` 的 attention、FLA、MoE 实现相同；后者补充了 CLI
解析前的 HCU 注册。最终运行时代码 `32f4411` 另外修复 PP 退出时尚未完成的
通信：先排空流水线和通信队列，同步 GPU 与全部 scheduler，再执行退出。
首次双机 27B 的 54 个语义请求虽通过，但从节点退出码为 137，故该次整体验收
判为失败，不能作为自然退出通过的证据。

完整矩阵的共同父镜像为 `codex-hygon-sglang:0.5.18-8029ba2`，ID：
`sha256:f514c23b69f9e7249035979e7921c6e741371c81bb8ec7447f318d834e107063`。
最终版本在三台测试机上从该父镜像及同一份 LF 源码归档派生，tag 均为
`codex-hygon-sglang:0.5.18-32f4411`。三次构建时间不同，image ID 分别为：

| SSH 别名 | 最终 image ID |
|---|---|
| `hy_10` | `sha256:284fa4821b36a719deb228d3429ef3d703807748b800925d1baae12ed0fb2947` |
| `hy_11` | `sha256:4fc739c4ed8473b579a49fba79cf547882eb5843d8f4cc4731c446e2b9a48775` |
| `hy_12` | `sha256:bced5ccadb2f788328e34d3514108d510bcf452fd93da3a8cf1507a4939e39f4` |

这些是测试机上的本地镜像。派生源码归档 SHA256 为
`275e9a0524aea5da4215bfb242f8962dce16be421f36c13966584970f4a53fcd`；
部署到其它机器可按前面的容器配方重新构建。没有将本地镜像推送到 registry。

物理双机测试使用 `hy_11` 和 `hy_12` 各自分配的 2、3 号卡、`--uts=host`，
以及绑定实际网卡 `bond1` 的 Gloo/FlagCX。日志显示跨机数据走 `NET/Socket`，
机内走 `P2P/IPC`。双节点验收额外要求发送真实 `ShutdownReq` 后，四个
scheduler 自然退出、本地进程退出码均为 0、从节点原始 CLI 退出码为 0，
且清理容器前显存已释放；同时拒绝含 scheduler 异常或 SIGQUIT 的日志。

本次双节点 TP2/PP2 使用 eager 模式；没有验证该拓扑的 graph 或 RDMA。
未执行文档中 1K/4K/16K 输入、1K 输出、64 请求的 empty/non-empty 性能对照。

## GitHub CI

海光运行在 self-hosted runner 上（labels `self-hosted`、`Linux`、`X64`、`hygon`），
沿用共享的 unit/functional/E2E 流程。两-wheel 镜像跟的是 Runtime 当前的驱动线，
原 `ci-sglang-plugin-fl-hygon` 池的驱动更旧，尚未用该镜像验证过；待池子升级驱动后
再评估启用。CI 配置见 [hygon.yml](../../.github/configs/hygon.yml)；
模型目录从宿主机 `/data/models/Qwen` 只读映射到 `/models`。

已发布的 CI tag 为
`harbor.baai.ac.cn/plugin/sglang-plugin-fl:0.5.18-hygon-ci-20261015`，工作流固定为：

```text
harbor.baai.ac.cn/plugin/sglang-plugin-fl@sha256:d21327c133c4abd40297cf717278bd9190397916a544dc84cbfe9068f09b6c96
```

该镜像从已验证运行时派生，只增加 `pytest-timeout==2.4.0`，构建后重新核对
厂商包版本与编译器文件哈希；发布时已核对匿名 registry manifest 与实际镜像 ID。
复现构建先按上文生成 `sglang-fl:hygon-0.5.18`，再执行：

```bash
docker build -f docker/hygon/ci-0.5.18.containerfile -t sglang-fl:hygon-0.5.18-ci .
```

CI 在安装插件前拒绝旧的 SGLang 0.5.11 镜像。安装只使用
`--no-deps --no-build-isolation`，并核对基底版本、编译器哈希和真实 GPU 数值路径。
设备分配以 `HIP_VISIBLE_DEVICES` 为准；仅有 ROCR/CUDA 分配时保留其顺序转为
HIP，存在不一致的双重映射时明确失败。CI 不自动挑选或抢占其它 GPU。

E2E 保留 eager/graph × inference/serving/concurrent 的原六组，新增仅 eager 的
`mtp` 两模型组，共七组、十四个 model case，同平台组串行执行。MTP 组核对
真实 speculative counters、B4 输出和原 64-token teacher-force 门禁；graph
不选择 MTP。分配好设备后可单独执行：

```bash
python tests/run.py --platform hygon --device bw1000 --scope e2e --task mtp
```

benchmark 保持显式启用。上面的 MTP 结果来自手动实机验收；工作流配置完成和
镜像发布不代表 GitHub 硬件 CI 通过，应以对应 PR 最新提交的实际 job 结果为准。

## 两-wheel CI 镜像

[`runtime-0.5.18.containerfile`](runtime-0.5.18.containerfile) 只做镜像组装：
Runtime 基底（moving semver tag `2.3.0`，构建时解析成 repo digest）、从上一个 CI
镜像拷入的厂商 `sgl_kernel`，加一次 uv 解析安装。镜像不设置任何环境变量：Runtime 的 Bash 初始化负责暴露 FlagTree、DTK
loader 路径和 `ROCM_PATH`。

构建上下文只需 `artifacts/` 下的输入，均为只读 bind mount，不进入镜像层，也不入库：

| 输入 | 内容 |
|---|---|
| `sglang-0.5.18+flagos.hcu1-cp310-cp310-linux_x86_64.whl` | 派生 SGLang wheel，见下节 |
| `xgrammar-0.2.1+flagos.hcu1-cp310-cp310-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl` | 派生 xgrammar wheel，见下节 |
| `sglang_fl-0.1.0-py3-none-any.whl` | 本仓库，从受测提交构建 |
| `runtime-constraints.txt` | 该基底的 `pip freeze --all`，保证 resolver 不替换任何 Runtime distribution |
| `runtime-0.5.18.excludes.txt` | 本目录同名文件的副本 |

```bash
docker build --build-arg BASE_IMAGE=<runtime@digest> \
  -f docker/hygon/runtime-0.5.18.containerfile -t <tag> <context>
```

### 厂商 sgl_kernel

HCU 的算子包 `sglang_kernel-0.4.2.post2+das.dtk2604.torch2100.2607100943.gd00664`
不在 `flagos-pypi-hygon` 上，唯一已发布的来源是此前的研发 CI 镜像
`plugin/sglang-plugin-fl:0.5.18-hygon-ci-20261015`（2026-10-15 推送）。containerfile 以
`FROM ${VENDOR_KERNEL_IMAGE} AS vendor_kernel` 引入它，再用 `COPY --from=vendor_kernel` 只取
`sgl_kernel/` 和它的 dist-info 两个目录放进 Runtime 的 site-packages；源镜像以 digest 钉在
`VENDOR_KERNEL_IMAGE` 里，构建不依赖任何本地文件，任何主机构建结果相同。
这是四个两-wheel 配方里唯一带 `COPY` 的一处，由仓库 owner 决定。厂商包发布到
`flagos-pypi-hygon` 后，改为 `[hygon]` extra 里的普通依赖并删除 `COPY`。

### 两个派生 wheel

镜像安装的是普通 wheel，不在构建期 patch site-packages。两个派生 wheel 各由一个已发布
wheel 加一处审阅过的改动得到，一个版本号绑定一份内容：

| wheel | 相对输入的变化 | SHA256 |
|---|---|---|
| `sglang-0.5.18+flagos.hcu1` | 输入 `sglang-0.5.18+flagos`（SHA256 `1fe8a560353fd15aea7194869f1fd50e1fdbedd8fc1074db52b9a13028756800`）应用 [`sglang-v0.5.18-hcu.patch`](sglang-v0.5.18-hcu.patch)；除补丁触及的文件、METADATA `Version`、dist-info 目录名和 RECORD 外逐字节一致 | `edcae8c0678290ec68b83d8ec38537d0ef7852b3f8f183984126bba9e8639b5f` |
| `xgrammar-0.2.1+flagos.hcu1` | 输入官方 `xgrammar-0.2.1`，仅删除一行 `Requires-Dist: triton; platform_system == "Linux" and platform_machine == "x86_64"`，其余不变 | `c2deb2853ac98cbaf63ecfa7f55dd00c54e25c9c43a34e9edb234f84e316d1a2` |

派生与构建工具不随本仓库交付。发布镜像应消费 `resource.flagos.net` 上已发布的
不可变派生 wheel，而不是在 staging 期现场派生。

### 当前 CI 镜像

`.github/configs/hygon.yml` 的 `ci_image` 指向
`harbor.baai.ac.cn/flagos-dev/sglang-plugin-fl@sha256:e4f9302b86c2bd28365a9b46bfd6d8adebb04efa8c5441a0c6a3dd5b6be05390`：
镜像带厂商 `sgl_kernel`，`sglang_fl` 来自源提交 `ba908e9b`，两个派生 wheel 的内容与上表
一致，基底是 Runtime
`sha256:cfa5a5a36086e0f377297182c9771fb9f3c070b629631ad1cd218989748815f4`（`2.3.0`
标签在 2026-11-25 之后已移到别的构建，
重建时用 `--build-arg BASE_IMAGE` 钉住该 digest）。真机证据见本 PR 最新提交的 run。

### 插件自有的 kernel import guard

HCU Runtime 没有 `sgl-kernel` / FlashInfer wheel，而 SGLang 0.5.18 加载层模块时会
eager import 它们。镜像里带厂商 `sgl_kernel` 时 guard 不介入（见上节）；它和下面的
fallback 对照表只在镜像不含 `sgl_kernel` 时起作用。Hygon 平台发现（`early.py`）在 `sys.meta_path` 末尾追加一个只响应
`sgl_kernel`、`flashinfer` 两个根的 finder：真实已安装的包永远优先；
`sgl_kernel.scalar_type` 永不伪造（SGLang 的纯 Python fallback 依赖那个 ImportError）；
其它对象可 import，调用即抛 `RuntimeError`。镜像里没有任何 `.pth` 或物理 stub 包。

占位模块只保证 import 成功，不提供实现：被调用的算子要靠 dispatch 表转到 HCU 实现。
少数调用点不走 dispatch 表、直接调到占位模块——Triton fused-experts 的
`moe_align_block_size` 和门控激活，以及 EAGLE/MTP 的 `fast_topk`、建树和贪心校验——
由 `sgl_kernel_fallbacks.py` 的对照表顶上：`torch.topk`、FlagGems 的
`moe_align_block_size`、SGLang 在非 CUDA 后端上自己选的 Triton kernel。真实安装的
`sgl_kernel` 仍然优先，不被触碰。`tree_speculative_sampling_target_only` 没有对应的
替代实现，带采样的 MTP 在 HCU 上仍会抛占位错误。

### 剩余兼容债

四项原先位于容器文件中的环境设置已移除。当前镜像的 Hygon run
45370620025 通过 `shell: bash` 使用 Runtime 的 `/etc/bash_env.sh`，实证了
`PYTHONPATH=/opt/flagtree`、`ROCM_PATH=/opt/dtk` 和 DTK loader 路径均由 Runtime
提供，且不需要 `/opt/rocm` 别名或应用层 OCI ENV 覆盖。以下只保留仍有独立退出条件
的兼容项；CI 结论均按 job 级数据核对。

| 兼容块 | observed failure（首错误） | 证据 | owner | removal gate |
|---|---|---|---|---|
| 派生 SGLang wheel `0.5.18+flagos.hcu1` | `ModuleNotFoundError: No module named 'aiter'`（SGLang 把一切 HIP 当 AMD ROCm，eager 导入 AMD AITER） | 不打补丁时启动到达 eager import 的 Quark 模块即终止 | SGLang upstream | 上游 wheel 自带 HCU-vs-ROCm gating 后删除派生步骤 |
| 派生 xgrammar wheel `0.2.1+flagos.hcu1` | 官方 0.2.1 wheel 在 Linux/x86_64 无条件要求 standalone triton，而 Runtime 的编译器是 `/opt/flagtree` 模块树且无 distribution metadata | run 44465620210：镜像内没有 triton distribution，`triton.__file__` 位于 `/opt/flagtree` 下 | xgrammar/upstream 或 FlagOS artifact owner | 发布 metadata 正确且不可变的 HCU wheel 后删除派生步骤 |
| `--excludes triton`（暂留） | 无（过渡项） | 2026-11-23 多次真实索引重试停在 `flagos-pypi-hygon/simple/torch/` HTTP 500 | 本仓库 | 真实索引下无 excludes 的安装计划与有 excludes 的一致后删除 |
| `--index-strategy unsafe-first-match` | `first-index` 在第一个带该包名的索引处即穷尽：Hygon index 有 `xgrammar` 但没有 `xgrammar==0.2.1`，报 `No solution found` | 真实 Runtime 上的 dry-run 对照：只改策略后 `Resolved 154 packages` | 本仓库 | FlagOS index 能完整提供闭包时再评估 |
| 插件 import guard（不伪造 `sgl_kernel.scalar_type`） | `ModuleNotFoundError: No module named 'sgl_kernel.kvcacheio'`；伪造 scalar_type 后变成 `'function' object has no attribute 'uint4b8'` | CI run 43311162022 / job 131508435886（functional 失败） | SGLang / HCU kernel wheel owner | SGLang 改为 lazy/guarded import，或 HCU 提供经验证的真实 wheel |
