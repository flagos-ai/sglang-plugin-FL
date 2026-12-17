# SGLang 1.0.0：NVIDIA 手工验收

公共基线 `dev/0.5.18@a2192d1`；目标为上游正式标签 `v1.0.0`。不要将无 GPU 的单测、矩阵枚举或 `pytest` 全部跳过视为真机通过。无需恢复 GitHub Actions 即可手工验收。

从当前适配分支的仓库根目录执行 `docker build --target ci -f docker/cuda/containerfile -t sglang-fl:nvidia-1.0.0-test .`。容器内挂载本仓库后，执行 `python -m pip install --no-build-isolation --no-deps -e .`，再运行 `python .github/scripts/nvidia/verify_environment.py --require-gpu`。若独立解析 `.[cuda]` 而非使用镜像，FlagGems 5.4.0 需配置 FlagOS 包索引 `--extra-index-url https://resource.flagos.net/repository/flagos-pypi-hosted/simple`；必须复核解析结果，避免覆盖上游 Torch/Triton。

1. 准备 NVIDIA 测试节点。现有 A100 矩阵包含 TP4，至少需 4 张可用卡；按用例配置挂载模型权重。记录宿主驱动、镜像 digest、GPU/显存、模型 revision、SGLang/FL/FlagGems/Torch/Triton 版本和启动参数。
2. 在同一节点保存 0.5.18 基线结果，再用独立环境先验证纯上游 1.0.0 推理、后安装 FL。核对启动日志的 platform、插件加载和算子命中；不能把退回纯上游路径当成 FL 验收。
3. 在目标环境中执行以下入口（仓库根目录）。保留每个 stage 的测试明细、exit code 和 skip 原因；单项失败应先独立复现，同一用例因资源不足而跳过时须补跑。

   ```sh
   python tests/run.py --platform nvidia --device a100 --stage pr --scope all
   python tests/run.py --platform nvidia --device a100 --stage nightly --scope all
   python tests/run.py --platform nvidia --device a100 --stage weekly --scope all
   ```

4. 逐项核销：unit、functional（算子数值/graph/collective）、离线推理、在线服务、并发、throughput/latency/serve 三类 benchmark。确认 dense/MoE、TP2/TP4、graph 与 eager 均有实际执行记录。对 FlagCX 及 PD 的 KV 传输另行提供 smoke 证据，不以普通 TP 成功替代。按同卡同模型同并发记录精度、TTFT、TPOT、吞吐、显存及其相对 0.5.18 的差异。
5. 验收结果必须区分 **通过 / 失败 / 未执行**，附命令及日志；调试性降级、跳过、尚未实测的硬件均须显式标注。全部门槛核销后再单独讨论恢复 NVIDIA CI，其他后端不随本次适配启用。
