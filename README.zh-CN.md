# SafeSteer-VLA 中文说明

SafeSteer-VLA 是一个用于研究冻结式视觉-语言-动作模型的实验工程。项目目标不是从零训练 VLA，也不是大规模微调 backbone，而是在冻结现有 VLA policy 的基础上，训练轻量 critic，并在推理阶段做风险感知的候选动作选择。

核心思路：

```text
视觉观测 + 语言指令
  -> frozen VLA 生成动作
  -> 轻量 critic 预测 success / risk / language consistency
  -> SafeSteer 过滤高风险候选并重排动作
  -> 在仿真环境中执行最终动作
```

当前代码已经覆盖 Stage 1 到 Stage 4 的主要流程：

- Stage 1：OpenVLA-OFT + LIBERO baseline scaffold，以及 mock backend。
- Stage 2：rollout 采集、风险标注、critic parquet 数据集构建。
- Stage 3：监督式 MLP critic 训练。
- Stage 4：SafeSteer 推理闭环、HTML 诊断报告、调参质量门脚本。

## 环境分工

项目采用两个 conda 环境分工，避免 OpenVLA-OFT / LIBERO 的复杂依赖污染项目基础环境。

```text
safesteer-vla
  用于本项目依赖、mock pipeline、数据处理、critic 训练、测试、可视化。

openvla-oft
  用于真实 OpenVLA-OFT + LIBERO 推理和真实 rollout/eval。
```

常规项目依赖安装在 `safesteer-vla`：

```bash
conda run -n safesteer-vla python -m pip install -r requirements.txt
```

真实 OpenVLA-OFT、LIBERO、checkpoint、Hugging Face cache 放在 `third_party/` 下，由 `openvla-oft` 环境使用。`third_party/` 不提交到 git。

## 快速测试

运行所有单元测试：

```bash
conda run -n safesteer-vla python -m unittest discover -s tests
```

运行 Stage 1 mock baseline：

```bash
conda run -n safesteer-vla python scripts/run_stage1_baseline.py \
  --config configs/experiment/stage1_openvla_oft_libero.yaml
```

## Stage 2：轨迹采集与 critic 数据集

Stage 2 负责采集 base policy 和扰动 policy 的 rollout，生成风险标签，并写出 critic 训练/验证 parquet 数据。

运行 mock rollout 采集：

```bash
conda run -n safesteer-vla python scripts/collect_rollouts.py \
  --config configs/experiment/stage2_collect_rollouts.yaml
```

真实 LIBERO/OpenVLA-OFT rollout 在 `openvla-oft` 环境运行：

```bash
conda run -n openvla-oft python scripts/collect_rollouts.py \
  --config configs/experiment/stage2_collect_rollouts_libero_openvla.yaml
```

将 raw rollout 单独转为 critic parquet：

```bash
conda run -n safesteer-vla python scripts/build_critic_dataset.py \
  --raw-root data/raw_rollouts/libero_spatial \
  --processed-dir data/processed/libero_spatial_real_smoke \
  --train-fraction 0.8 \
  --seed 11
```

分析 rollout / dataset 质量：

```bash
conda run -n safesteer-vla python scripts/analyze_rollout_dataset.py \
  --raw-root data/raw_rollouts/libero_spatial \
  --processed-dir data/processed/libero_spatial_real_smoke
```

## Stage 3：训练 MLP critic

Stage 3 使用 parquet transition 数据训练一个轻量 MLP critic。critic 输出三个 head：

```text
success
risk
lang_consistency
```

训练命令：

```bash
conda run -n safesteer-vla python scripts/train_critic.py \
  --config configs/experiment/stage3_train_critic.yaml
```

默认输出：

```text
outputs/critics/stage3_mlp_real_mixed/
  checkpoint.pt
  config.yaml
  metrics.json
  train_log.jsonl
```

`outputs/` 是本地实验产物目录，不提交到 git。

## Stage 4：SafeSteer 推理

Stage 4 在推理时使用 critic 对候选动作进行评分、过滤和重排。

当前第一版真实候选策略是：

```text
OpenVLA-OFT base action + 多个扰动候选
```

运行真实 SafeSteer eval：

```bash
conda run -n openvla-oft python scripts/eval_safesteer.py \
  --config configs/experiment/stage4_eval_safesteer_libero_openvla.yaml
```

运行 base-only 对照：

```bash
conda run -n openvla-oft python scripts/eval_safesteer.py \
  --config configs/experiment/stage4_eval_safesteer_libero_openvla.yaml \
  --override eval.mode=base \
  --override run.output_dir=outputs/stage4_base_libero_openvla
```

Stage 4 eval 输出：

```text
outputs/<run_name>/
  config.yaml
  metrics.json
  episode_summary.csv
  decisions.jsonl
  logs/
```

## Stage 4 可视化报告

项目提供静态 HTML 报告，用于检查 SafeSteer 每一步为什么选择某个动作。

生成报告：

```bash
conda run -n safesteer-vla python scripts/visualize_safesteer_eval.py \
  --eval-dir outputs/stage4_safesteer_libero_openvla
```

默认输出：

```text
outputs/stage4_safesteer_libero_openvla/safesteer_report.html
```

报告包含：

- summary 指标卡片；
- episode 级结果表；
- candidate id 选择直方图；
- 每条 episode 的 risk / success / candidate timeline；
- fallback 和 risk filtering 诊断；
- suspicious decisions 表。

## Stage 4 调参质量门

调参质量门用于比较 base policy 和多组 SafeSteer 参数，判断 SafeSteer 是否伤害原始 OpenVLA-OFT。

运行命令：

```bash
conda run -n openvla-oft python scripts/run_stage4_tuning_gate.py
```

默认会运行 5 组真实 eval，每组 10 条 episode：

```text
base
A_default
B_low_noise
C_strict_filter
D_risk_weighted
```

输出目录：

```text
outputs/stage4_tuning_gate/
  base/
  A_default/
  B_low_noise/
  C_strict_filter/
  D_risk_weighted/
  tuning_summary.json
  tuning_summary.md
```

注意：真实质量门需要空闲 GPU 显存。如果 OpenVLA-OFT 加载 checkpoint 时出现 CUDA OOM，需要先释放或重置 GPU，再重新运行。

## 目录结构

```text
configs/                 实验、环境、policy、critic 配置
configs/experiment/      Stage 1-4 实验配置
configs/env/             环境配置
configs/policy/          policy 配置
configs/critic/          critic 配置

scripts/                 命令行入口
src/safesteer/           项目主 Python package
tests/                   单元测试
docs/                    方法、实验协议、backbone 说明

data/                    rollout 和 processed dataset，本地目录，不提交
outputs/                 训练/eval/可视化输出，本地目录，不提交
checkpoints/             项目 checkpoint 占位目录，不提交
third_party/             OpenVLA-OFT、LIBERO、外部 checkpoint/cache，不提交
```

`src/safesteer/` 内部模块：

```text
envs/                    LIBERO/mock 环境 wrapper 和 risk labeler
policies/                OpenVLA-OFT policy wrapper
data/                    rollout buffer、dataset 构建、数据分析
critics/                 MLP critic、feature、loss、training loop
steering/                SafeSteer action sampler、risk filter、reranker、agent
evaluation/              指标计算
visualization/           HTML 报告生成
utils/                   config、logging、seed、timer 等工具
```

## Git 约定

以下目录和产物不提交：

```text
.vscode/
data/
outputs/
third_party/
checkpoints/
__pycache__/
```

推荐提交内容只包括：

```text
src/
scripts/
configs/
tests/
docs/
README*.md
pyproject.toml
requirements.txt
```

## 当前注意事项

- 真实 LIBERO/OpenVLA-OFT 相关命令应在 `openvla-oft` 环境运行。
- 数据处理、训练、测试、可视化一般在 `safesteer-vla` 环境运行。
- Stage 4 当前还没有实现 Stage 5 failure recovery。
- 若 SafeSteer 的 success rate 低于 base policy，应优先检查 critic calibration、扰动幅度、risk threshold 和 reranking 权重。
