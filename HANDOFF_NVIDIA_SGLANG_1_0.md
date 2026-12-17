# NVIDIA SGLang 1.0 适配交接

更新时间：2026-12-17（Asia/Shanghai）

## 当前目标

完成草稿 PR #260 的 NVIDIA/SGLang 1.0 适配：构建并发布固定依赖的 NVIDIA CI 镜像，运行真实 GPU/双卡 FlagCX 验收，之后触发并核对 PR 的 NVIDIA CI。

## PR 与分支

- PR：<https://github.com/flagos-ai/sglang-plugin-FL/pull/260>
- 上游基线：`flagos-ai/sglang-plugin-FL:dev/1.0.0`
- 基线提交：`f9cae5fac74daa8f9179d114e06f9fc8c10c437d`
- fork 分支：`physics31415926/sglang-plugin-FL:adapt/nvidia-sglang-1.0.0`
- 当前 PR head：`dec1d42b10779bdb42c2e4e7f28ef62189a79658`
- PR 仍是 draft；本地工作区 `C:\Users\BAAI\Documents\GitHub\sglang-fl-nvidia-100` 干净。
- `dec1d42` 是 rebase 后的新 SHA；旧的 `80bfa71` 已被强制更新替换。构建时必须从 `flagos-ai/sglang-plugin-FL` 的 PR #260 或 fork 分支获取，不能查询 `sgl-project/sglang`。

## 已完成并已推送

- SGLang 1.0.0 NVIDIA platform/runtime 适配。
- NVIDIA CUDA dispatch/bridge 适配；保留原生 `forward_cuda`，避免 `BaseFusedOp` MRO 覆盖自定义实现。
- SGLang 1.0 PD/disaggregation 控制面复用上游，FlagCX 作为数据面；旧版 connector 保留。
- FlagGems 固定提交：`3d8fd1287ebed3259b9f752667cb6778c23993b5`。
- FlagTree 固定提交：`c6dac326cb4955ef4f5e5ed6065aa5cca2ea23c0`。
- FlagCX 固定提交：`5420beeddea4b83802fa01dab5c0f861c54b2400`。
- 官方基础镜像：`lmsysorg/sglang:v1.0.0@sha256:02dea624d027bf1ecd8bbab4638b7c8481f8bb90a882c5b187e609c6b7110c97`。
- 已核实官方 AMD64 子清单：`sha256:e48aa4d5616bcd0c6e817a91625b0664148b389be8d542fc987021ac8a0a2475`；config digest/image ID：`sha256:e21b633654406e021e6c9af832ccd5a6b2b07ea083f2b1b1e11c3a59ccbf1b4d`。
- `docker/cuda/containerfile`：官方 Torch/CUDA 基础；VCS 安装 FlagGems；卸载旧 Triton 后 VCS 安装 FlagTree；ci stage 复制并构建 FlagCX，安装 pytest，运行 verifier。
- `docker/cuda/build-flagcx.sh`：固定 SHA、递归子模块、NVIDIA+IBUC 构建、检查 collective/PD 原生符号。
- `docker/cuda/flagcx_smoke.py`：两 rank 直接 FlagCX all-reduce，禁止静默 NCCL/gloo 回退；期望每 rank 结果 `3.0`。
- `.github/scripts/nvidia/setup.sh` 已在插件安装和环境验证后执行：
  `timeout 180s torchrun --standalone --nproc-per-node=2 /usr/local/bin/sglang-fl-flagcx-smoke.py`
- 28 个 CUDA bridge 单测通过；另一组验收/平台测试报告 `135 passed, 1 skipped`；Ruff/diff-check/compileall 已通过。
- 已 rebase 到 `dev/1.0.0`，并使用 `--force-with-lease` 推送；当前 PR head 是 `dec1d42`。

## 尚未完成

1. 在 A100 BuildKit 节点完成真实 `ci` 镜像构建。
2. 在镜像内运行 verifier、双卡 FlagCX smoke、相关单测和至少一个可执行 GPU 验收。
3. 将验证通过的镜像推送到用户指定 Harbor 仓库，获取 immutable digest。
4. 更新 `.github/configs/nvidia.yml` 的 `ci_image` 为 Harbor immutable digest。
5. 触发上游 NVIDIA-only nightly/workflow，并核对 checkout 的确是 PR head `dec1d42`；不要声称这是 PR required gate。

## 已知构建阻塞与解决方向

### H100 节点 `gpu_1_30`

- Docker 20.10.5；官方基础镜像已存在，config digest 已核实。
- 容器内普通 `threading.Thread.start()` 失败：`RuntimeError: can't start new thread`。
- `docker build --security-opt` 不被该 daemon 支持；不要继续在此节点强行构建。

### A100 节点

- 节点别名：`a100_118`（p-kt-dgx-a100-08）。8×A100 40GB，之前空闲。
- Docker 29.2.1，Buildx v0.35，BuildKit v0.27.1。
- 已验证 BuildKit 容器内普通 Python 线程可创建；PyPI HTTP 读取可用；宿主 GitHub smart-HTTP 可读。
- 官方 52.6GB 镜像 pull 曾在进行中；停止前尚未收到完成/config digest 落盘确认。
- 尚未在 A100 启动正式 ci build。

## 继续操作建议

```bash
# 在 A100 上确认基础镜像和 Dockerfile
ssh a100_118
nvidia-smi
 docker version
 docker buildx version
 docker image inspect lmsysorg/sglang:v1.0.0 --format '{{.Id}} {{.RepoDigests}}'

# 获取精确 PR 代码（仓库必须是 flagos-ai/sglang-plugin-FL）
rm -rf /data/sglang-pr260
mkdir -p /data/sglang-pr260
git clone https://github.com/flagos-ai/sglang-plugin-FL.git /data/sglang-pr260
cd /data/sglang-pr260
git fetch origin refs/pull/260/head:pr-260
git checkout --detach dec1d42b10779bdb42c2e4e7f28ef62189a79658

git rev-parse HEAD  # 必须输出 dec1d42b10779bdb42c2e4e7f28ef62189a79658

# 先用本地标签/缓存摘要构建，保留日志
DOCKER_BUILDKIT=1 docker buildx build --load --target ci \
  -f docker/cuda/containerfile \
  -t sglang-fl:pr260-nvidia-100 \
  . 2>&1 | tee /data/sglang-pr260-build.log

# 构建后验证镜像
 docker run --rm --gpus all --entrypoint python3 sglang-fl:pr260-nvidia-100 \
   /usr/local/bin/verify-sglang-fl-cuda --require-ci
 docker run --rm --gpus all --ipc=host \
   sglang-fl:pr260-nvidia-100 \
   bash -lc 'timeout 180s torchrun --standalone --nproc-per-node=2 /usr/local/bin/sglang-fl-flagcx-smoke.py'
```

若 GitHub PR ref fetch 报 `not our ref`，先确认 remote 是 `https://github.com/flagos-ai/sglang-plugin-FL.git`，不是 `sgl-project/sglang`；也可用 fork 的 `adapt/nvidia-sglang-1.0.0` 分支，再核对 `git rev-parse HEAD` 必须等于 `dec1d42`。

## Harbor/CI 安全注意

- 不要把 Harbor 密码写入文件、命令日志、提交或最终回复。
- 镜像验证通过后再登录/推送；推送后记录 immutable digest，不只记录 tag。
- `.github/configs/nvidia.yml` 当前 `ci_image` 仍为空字符串，不能在未验证镜像前填入猜测 digest。
- 上游 nightly 手动入口（只在镜像发布后执行）：
  `gh workflow run nightly.yml -R flagos-ai/sglang-plugin-FL --ref dev/1.0.0 -f platforms=nvidia -f branch=dec1d42b10779bdb42c2e4e7f28ef62189a79658`
- 该入口是 NVIDIA-only nightly，不是 PR required check；触发前确认工作流 checkout 记录精确 head SHA。

## 交接验收标准

只有同时满足以下条件才能报告“完成”：

- 构建日志成功，镜像内固定三方提交可核验；
- verifier 成功；
- 两 rank FlagCX all-reduce 实际返回两个 `3.0`，且没有 NCCL fallback；
- 至少一组 NVIDIA unit/functional 或模型 smoke 成功；
- Harbor immutable digest 可拉取；
- PR #260 nightly 运行成功或明确记录失败原因和日志链接；
- 最终报告区分“本地 CPU/静态通过”“真实 GPU 通过”“CI 通过”“未验证/阻塞”。
