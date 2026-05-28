# SafeSteer-VLA 项目总说明书（给 Codex 使用）

> 本文件用于指导 Codex 完成一个完整的 VLA+RL 研究项目代码实现。  
> 项目目标不是从零训练或大规模微调 VLA，而是研究：**冻结已有 VLA backbone，仅训练轻量 risk/value critic，并在推理阶段对候选动作进行风险感知引导与失败恢复**。

---

## 0. 项目一句话目标

实现并验证一个面向机械臂仿真的 **SafeSteer-VLA** 框架：

> 给定视觉观测和语言指令，冻结的 VLA backbone 生成多个候选动作 chunk；轻量 risk/value/language critic 对候选动作进行评估；系统选择高价值、低风险、语言一致的动作执行；当所有候选动作风险过高时触发恢复策略。

核心关键词：

```text
Frozen VLA
Risk-aware policy steering
Offline RL critic
Language-conditioned action reranking
Failure detection
Failure recovery
Manipulation simulation
LIBERO / ManiSkill / RoboCasa compatible design
```

---

## 1. 研究背景与论文动机

### 1.1 当前 VLA+RL 的主要问题

最近 VLA+RL 工作表明，强化学习可以提升 VLA 的执行鲁棒性、泛化能力和长程任务能力。但是直接 RL 微调整个 VLA 存在以下问题：

1. **训练成本高**  
   7B 级 VLA 微调或 RL 后训练通常需要大量 GPU、并行仿真环境和 rollout。

2. **训练不稳定**  
   直接对大模型策略做在线 RL 容易出现 reward hacking、策略退化、不稳定更新等问题。

3. **真实交互成本高**  
   机器人 rollout 成本远高于语言模型 RLHF。

4. **安全风险建模不足**  
   许多方法只优化 success reward，但没有显式建模碰撞、抓错物体、不可恢复状态、动作风险等。

5. **失败恢复能力不足**  
   当前许多 VLA 在失败前无法及时停下，也缺少系统化的 recovery policy。

### 1.2 本项目的核心假设

我们不直接微调 VLA 主体，而是采用：

```text
Frozen VLA + Lightweight RL Critic + Test-time Action Steering + Recovery
```

假设是：

> VLA 已经具有较强的候选动作生成能力，但其动作选择并不总是安全、稳定、语言一致。  
> 如果在推理阶段用轻量 risk/value critic 对候选动作进行约束式选择，可以在不微调 VLA 的情况下提升成功率、安全性和 OOD 鲁棒性。

---

## 2. 拟定论文题目

中文题目可选：

```text
面向冻结视觉语言动作模型的风险感知策略引导与失败恢复方法
```

英文题目可选：

```text
SafeSteer-VLA: Risk-Aware Policy Steering with Failure Recovery for Frozen Vision-Language-Action Models
```

或者更正式：

```text
Constrained Risk-Aware Policy Steering for Frozen Vision-Language-Action Models
```

---

## 3. 核心方法概述

### 3.1 总体流程

```text
Language instruction l + observation o_t
        ↓
Frozen VLA backbone
        ↓
Generate K candidate action chunks:
A_t = {a_t^1, a_t^2, ..., a_t^K}
        ↓
Risk / Value / Language Critic
        ↓
Constrained action selection:
    maximize task value + language consistency
    subject to risk < threshold
        ↓
Execute selected action
        ↓
If no safe candidate:
    trigger recovery policy
```

---

## 4. 方法模块设计

### 4.1 Frozen VLA Candidate Generator

作用：

- 输入当前观测和语言指令；
- 输出一个或多个候选动作；
- VLA 主体必须被冻结；
- 不在第一阶段进行 VLA 微调；
- 必须设计统一接口，方便后续接入不同 backbone。

统一接口建议：

```python
class VLAPolicy:
    def reset(self, instruction: str) -> None:
        ...

    def sample_actions(
        self,
        observation: dict,
        instruction: str,
        num_samples: int,
        horizon: int,
        temperature: float = 1.0,
    ) -> dict:
        '''
        Return:
            {
                "actions": np.ndarray,   # [K, H, action_dim]
                "logprobs": Optional[np.ndarray],
                "features": Optional[dict],
                "metadata": dict
            }
        '''
        ...
```

### 4.2 推荐 VLA Backbone

项目需要先支持插件式 backbone，不要写死某个模型。第一阶段只跑通一个 backbone，后续再扩展。

#### 4.2.1 第一优先级：OpenVLA-OFT

用途：

- 第一阶段主 backbone；
- 优先适配 LIBERO；
- 用于跑通 baseline、rollout logging、候选动作采样和后续 critic 引导。

原因：

- OpenVLA-OFT 是 OpenVLA 的优化微调版本；
- 结合 parallel decoding、action chunking、continuous action representation 和 L1 objective；
- 项目生态对 LIBERO 较友好；
- 适合作为机械臂仿真的第一主干。

参考：

```text
https://github.com/moojink/openvla-oft
https://openvla-oft.github.io/
```

#### 4.2.2 第二优先级：π0 / π0-FAST via openpi

用途：

- 第二阶段加入；
- 验证 SafeSteer-VLA 对不同动作生成机制是否有效。

原因：

- π0 是 flow-based VLA；
- π0-FAST 是 autoregressive VLA + FAST action tokenizer；
- 与 OpenVLA-OFT 架构差异明显，适合做 backbone 泛化实验。

参考：

```text
https://github.com/Physical-Intelligence/openpi
https://www.pi.website/blog/openpi
```

#### 4.2.3 第三优先级：SmolVLA / LeRobot

用途：

- 轻量化补充实验；
- 验证方法在小模型和消费级硬件环境下是否有效。

原因：

- 参数量小；
- 工程生态较友好；
- 适合快速调试和资源受限实验。

参考：

```text
https://github.com/huggingface/lerobot
https://huggingface.co/docs/lerobot/en/smolvla
```

#### 4.2.4 暂不优先考虑

暂时不要把以下模型作为第一阶段目标：

```text
RT-1 / RT-2
GR00T N1 / N1.5
人形机器人 VLA
无人车 VLA
真实机器人平台
```

这些可以在项目后期作为扩展，不要影响第一阶段跑通。

---

## 5. Critic 模块设计

### 5.1 三分支 critic

建议实现一个统一 critic，输出三个分数：

```text
Q_task：候选动作对任务成功的价值
Q_risk：候选动作的风险程度
Q_lang：候选动作与语言目标的一致性
```

形式化：

```text
Q_task(o_t, l, h_t, a_t^k)
Q_risk(o_t, h_t, a_t^k)
Q_lang(o_t, l, h_t, a_t^k)
```

其中：

- `o_t`：当前观测；
- `l`：语言指令；
- `h_t`：历史状态；
- `a_t^k`：第 k 个候选动作 chunk。

### 5.2 动作选择策略

不要只做简单 weighted sum。优先实现约束式选择：

```text
choose argmax_a [Q_task(a) + lambda_lang * Q_lang(a)]
subject to Q_risk(a) < risk_threshold
```

如果没有候选动作满足风险约束：

```text
trigger recovery policy
```

### 5.3 Critic 输入特征

第一版允许简单输入：

```text
image feature
language feature
candidate action chunk
robot proprio state
previous action
```

后续增强：

```text
VLA internal hidden states
VLA action head features
object detection features
depth / segmentation / contact / collision flags
```

为了稳定实现，先写统一 feature extractor 接口：

```python
class FeatureExtractor:
    def encode(
        self,
        observation: dict,
        instruction: str,
        action_chunk: np.ndarray,
        vla_outputs: Optional[dict] = None,
    ) -> dict:
        ...
```

### 5.4 Critic 网络结构

第一阶段不追求复杂模型，优先稳定：

```text
视觉特征：预训练视觉 encoder 或 frozen VLA feature
语言特征：text embedding 或 frozen VLA language feature
动作特征：MLP / temporal encoder
融合模块：MLP / small Transformer
输出头：
    task_value_head
    risk_head
    lang_consistency_head
```

建议先实现：

```text
MLP-based critic
```

再预留：

```text
Transformer-based critic
```

---

## 6. 风险定义

### 6.1 机械臂仿真风险类型

项目第一阶段聚焦机械臂，因此优先定义以下 risk label：

```text
collision_risk:
    与桌面、障碍物、非目标物体发生不合理碰撞

wrong_object_risk:
    接近或抓取了非目标物体

target_push_away_risk:
    把目标物体推远、推倒或推到不可达位置

out_of_workspace_risk:
    动作超出机械臂工作空间

drop_risk:
    目标物体被抓取后掉落

no_progress_risk:
    动作执行后任务进展没有改善，甚至变差

irreversible_risk:
    执行动作后进入难以恢复状态
```

### 6.2 Risk 标注来源

优先使用仿真自动标注：

```text
collision flag
object pose change
target distance
gripper-object contact
task success/failure
workspace boundary
episode termination reason
```

如环境不直接提供，需要写 wrapper 从仿真状态中计算。

---

## 7. 训练数据设计

### 7.1 轨迹来源

训练 critic 需要收集以下数据：

```text
1. Base VLA successful rollouts
2. Base VLA failed rollouts
3. Random action perturbation rollouts
4. Expert / demonstration trajectories if available
5. Intentionally risky trajectories
```

### 7.2 每条 transition 保存内容

建议保存为统一格式：

```python
transition = {
    "episode_id": str,
    "t": int,
    "instruction": str,
    "observation": dict,
    "action": np.ndarray,
    "action_chunk": np.ndarray,
    "next_observation": dict,
    "reward": float,
    "done": bool,
    "success": bool,
    "risk_labels": dict,
    "task_progress": float,
    "metadata": dict,
}
```

### 7.3 数据存储格式

建议第一阶段用简单可靠格式：

```text
data/
  raw_rollouts/
    libero_object/
      episode_000001.pkl
      episode_000002.pkl
  processed/
    critic_train.parquet
    critic_val.parquet
```

后续如数据量变大，可支持：

```text
HDF5
Zarr
RLDS
LeRobotDataset
```

第一阶段不需要过度工程化。

---

## 8. Offline RL / Critic 训练目标

### 8.1 基础监督目标

先实现最稳定的 supervised critic：

```text
task success prediction:
    BCE(Q_task, success_label)

risk prediction:
    BCE(Q_risk, risk_label)

language consistency:
    BCE(Q_lang, lang_consistency_label)
```

### 8.2 后续加入 TD / Offline RL

第二阶段再加入：

```text
TD learning
IQL
CQL
Cal-QL
advantage-weighted regression
```

不要第一阶段就把 RL 算法写复杂。第一阶段目标是跑通完整闭环。

### 8.3 奖励函数草案

```text
r_t = r_success
      + alpha * r_progress
      + beta * r_language
      - gamma * c_collision
      - delta * c_wrong_object
      - eta * c_irreversible
      - mu * c_action_cost
```

其中：

```text
r_success:
    episode success reward

r_progress:
    task-specific progress, e.g., distance to target decreases

r_language:
    selected object / action matches language target

c_collision:
    collision cost

c_wrong_object:
    wrong target manipulation cost

c_irreversible:
    irreversible state cost

c_action_cost:
    action magnitude or step cost
```

---

## 9. Recovery Policy 设计

### 9.1 Recovery 触发条件

当出现以下情况时触发：

```text
1. all candidate actions have Q_risk > threshold
2. best safe action score is lower than score_threshold
3. task progress stagnates for N steps
4. failure likelihood continues increasing
5. same action pattern repeats for N steps
6. gripper or robot enters unsafe pose
```

### 9.2 第一阶段 Recovery 策略

先实现规则型 recovery，不要一开始训练复杂 policy：

机械臂可选 recovery action：

```text
reobserve:
    不执行操作动作，仅刷新观测并重新采样

retreat:
    机械臂回退到上一安全位姿或预抓取位姿

open_gripper:
    如果错误抓取或风险过高，释放夹爪

resample:
    提高 sampling temperature 或重新采样候选动作

reset_to_safe_pose:
    回到预设安全姿态
```

### 9.3 后续学习型 Recovery

后续可训练：

```text
pi_recover(o_t, l, h_t) -> recovery action
```

指标：

```text
Recovery Success Rate
Average Recovery Steps
Irreversible Failure Rate
```

---

## 10. 实验设计

### 10.1 第一阶段实验环境

第一阶段优先选择：

```text
LIBERO
```

原因：

- 机械臂语言条件操作 benchmark；
- OpenVLA-OFT 已经适配；
- 适合快速跑通 baseline。

备选：

```text
ManiSkill
RoboCasa
CALVIN
```

但第一阶段不要同时适配多个环境。

### 10.2 任务集合

优先从简单到复杂：

```text
LIBERO-Spatial
LIBERO-Object
LIBERO-Goal
LIBERO-Long
```

第一阶段建议先从：

```text
LIBERO-Object 或 LIBERO-Spatial
```

选择少量任务跑通。

### 10.3 Baseline

必须预留以下 baseline：

```text
Base VLA:
    frozen VLA direct execution

VLA + random sampling:
    sample K candidates but randomly select

VLA + confidence selection:
    select highest VLA confidence / logprob action if available

VLA + value-only reranking:
    only Q_task used

VLA + risk-only filtering:
    only risk threshold used

VLA + value + risk:
    no recovery

Full SafeSteer-VLA:
    value + risk + language consistency + recovery
```

后续可加入：

```text
V-GPS-style value guidance baseline
Oracle safety filter
SafeRL-finetuned baseline if available
```

### 10.4 核心指标

不要只看 success rate。

必须记录：

```text
Success Rate
Unsafe Action Rate
Collision Rate
Wrong Target Rate
Irreversible Failure Rate
Recovery Trigger Rate
Recovery Success Rate
Average Episode Length
Average Recovery Steps
Average VLA Query Count
Average Inference Latency
OOD Success Rate
```

### 10.5 消融实验

预留以下消融：

```text
w/o risk critic
w/o language critic
w/o recovery
different K candidate numbers
different risk thresholds
different action chunk horizons
different critic data sizes
with / without VLA internal features
IID vs OOD tasks
single-task critic vs multi-task critic
```

---

## 11. 代码工程要求

### 11.1 总体原则

Codex 实现时必须遵守：

```text
1. 不要写成一次性脚本
2. 不要把环境、模型、训练逻辑耦合在一个文件中
3. 所有路径、模型名、环境名、超参数必须配置化
4. 每个模块要有清晰接口
5. 第一阶段先跑通，但代码结构要为后续多 backbone、多环境、多 critic 扩展预留
6. 避免过度封装，也避免重复代码
7. 日志、随机种子、checkpoint、metrics 保存必须规范
8. 任何外部开源项目代码只能参考接口和组织方式，不要盲目复制；注意 license
```

### 11.2 推荐目录结构

```text
safesteer-vla/
  README.md
  PROJECT_SPEC_FOR_CODEX.md
  pyproject.toml
  requirements.txt
  .gitignore

  configs/
    env/
      libero.yaml
      maniskill.yaml
    policy/
      openvla_oft.yaml
      pi0_fast.yaml
      smolvla.yaml
    critic/
      mlp_critic.yaml
      transformer_critic.yaml
    experiment/
      stage1_openvla_oft_libero.yaml
      stage2_collect_rollouts.yaml
      stage3_train_critic.yaml
      stage4_safesteer_eval.yaml

  scripts/
    setup_env.sh
    download_checkpoints.sh
    run_stage1_baseline.py
    collect_rollouts.py
    train_critic.py
    eval_safesteer.py
    analyze_results.py

  src/
    safesteer/
      __init__.py

      envs/
        __init__.py
        base_env.py
        libero_env.py
        wrappers.py
        risk_labelers.py

      policies/
        __init__.py
        base_policy.py
        openvla_oft_policy.py
        pi0_policy.py
        smolvla_policy.py
        random_policy.py

      critics/
        __init__.py
        base_critic.py
        mlp_critic.py
        transformer_critic.py
        losses.py
        train_loop.py

      steering/
        __init__.py
        action_sampler.py
        risk_filter.py
        reranker.py
        recovery.py
        safesteer_agent.py

      data/
        __init__.py
        rollout_buffer.py
        dataset.py
        transforms.py
        storage.py

      evaluation/
        __init__.py
        metrics.py
        evaluator.py
        ood_suites.py

      utils/
        __init__.py
        config.py
        logging.py
        seed.py
        checkpoint.py
        timer.py
        distributed.py

  tests/
    test_policy_interface.py
    test_reranker.py
    test_risk_labeler.py
    test_metrics.py
    test_config_loading.py

  notebooks/
    inspect_rollouts.ipynb
    plot_results.ipynb

  outputs/
    .gitkeep

  data/
    .gitkeep

  checkpoints/
    .gitkeep

  docs/
    method.md
    experiment_protocol.md
    backbone_notes.md
```

### 11.3 配置系统

建议用：

```text
OmegaConf / Hydra 风格配置
```

如果暂时不引入 Hydra，也要至少用 YAML + dataclass。

所有实验入口都应该支持：

```bash
python scripts/run_stage1_baseline.py --config configs/experiment/stage1_openvla_oft_libero.yaml
```

---

## 12. 核心类接口建议

### 12.1 BaseEnv

```python
class BaseManipulationEnv:
    def reset(self, task_id: str | None = None) -> dict:
        ...

    def step(self, action) -> tuple[dict, float, bool, dict]:
        ...

    def get_task_instruction(self) -> str:
        ...

    def compute_task_progress(self) -> float:
        ...

    def get_risk_info(self) -> dict:
        ...
```

### 12.2 BasePolicy

```python
class BaseVLAPolicy:
    def reset(self, instruction: str) -> None:
        ...

    def sample_actions(
        self,
        observation: dict,
        instruction: str,
        num_samples: int,
        horizon: int,
        **kwargs,
    ) -> dict:
        ...
```

### 12.3 BaseCritic

```python
class BaseCritic:
    def forward(
        self,
        observation_features,
        language_features,
        action_chunk,
        history_features=None,
    ) -> dict:
        '''
        Return:
            {
                "q_task": Tensor,
                "q_risk": Tensor,
                "q_lang": Tensor
            }
        '''
        ...
```

### 12.4 SafeSteerAgent

```python
class SafeSteerAgent:
    def act(self, observation: dict, instruction: str) -> dict:
        '''
        1. sample candidate actions from frozen VLA
        2. score with critic
        3. filter by risk threshold
        4. rerank
        5. trigger recovery if needed
        6. return selected action and diagnostics
        '''
        ...
```

---

## 13. 第一阶段任务：先跑通 baseline

Codex 现在首先要完成 **第一阶段**，不要直接实现完整论文所有模块。

### 13.1 第一阶段目标

第一阶段只做：

```text
OpenVLA-OFT + LIBERO baseline evaluation scaffold
```

核心目标：

1. 建立项目目录；
2. 建立统一配置；
3. 建立 environment wrapper；
4. 建立 policy wrapper；
5. 跑通 OpenVLA-OFT 在 LIBERO 上的单任务或少量任务评测；
6. 保存 rollout；
7. 保存基础 metrics；
8. 代码结构为后续 critic 和 SafeSteer 扩展预留。

### 13.2 第一阶段不要做的事

第一阶段暂时不要做：

```text
1. 不要训练 critic
2. 不要实现复杂 offline RL
3. 不要适配多个 backbone
4. 不要适配多个环境
5. 不要实现学习型 recovery
6. 不要做论文级所有 baseline
```

但是文件结构和接口必须预留这些功能。

### 13.3 第一阶段必须产出

第一阶段完成后，项目应至少包含：

```text
1. README.md
2. configs/experiment/stage1_openvla_oft_libero.yaml
3. scripts/run_stage1_baseline.py
4. src/safesteer/envs/libero_env.py
5. src/safesteer/policies/openvla_oft_policy.py
6. src/safesteer/data/rollout_buffer.py
7. src/safesteer/evaluation/metrics.py
8. src/safesteer/utils/config.py
9. src/safesteer/utils/logging.py
10. tests/test_config_loading.py
11. tests/test_policy_interface.py
```

### 13.4 第一阶段运行方式

目标命令：

```bash
python scripts/run_stage1_baseline.py \
  --config configs/experiment/stage1_openvla_oft_libero.yaml
```

运行后至少输出：

```text
outputs/
  stage1_openvla_oft_libero/
    config.yaml
    metrics.json
    rollout_summary.csv
    rollouts/
      episode_000001.pkl
      episode_000002.pkl
    logs/
      run.log
```

### 13.5 第一阶段 metrics.json 示例

```json
{
  "num_episodes": 10,
  "success_rate": 0.7,
  "avg_episode_length": 124.5,
  "avg_inference_latency_ms": 85.2,
  "num_failures": 3,
  "failure_reasons": {
    "timeout": 2,
    "wrong_object": 1
  }
}
```

### 13.6 第一阶段成功标准

第一阶段视为成功，当且仅当：

```text
1. 能够通过统一脚本启动 LIBERO 环境
2. 能够加载或调用 OpenVLA-OFT policy wrapper
3. 能够执行至少一个任务的完整 episode
4. 能够保存 rollout 数据
5. 能够保存 metrics.json
6. 代码结构清晰，后续能继续加入 critic 和 reranking
7. 不出现大段重复代码
8. 基础测试能通过
```

---

## 14. 第二阶段：采集轨迹与风险标注

第二阶段目标：

```text
用 frozen OpenVLA-OFT 采集成功/失败轨迹，并自动生成初步 risk labels。
```

要实现：

```text
scripts/collect_rollouts.py
src/safesteer/envs/risk_labelers.py
src/safesteer/data/dataset.py
```

输出：

```text
data/raw_rollouts/
data/processed/critic_train.parquet
data/processed/critic_val.parquet
```

---

## 15. 第三阶段：训练 risk/value critic

第三阶段目标：

```text
训练第一版 MLP critic。
```

要实现：

```text
scripts/train_critic.py
src/safesteer/critics/mlp_critic.py
src/safesteer/critics/losses.py
src/safesteer/critics/train_loop.py
```

第一版训练目标：

```text
BCE(success)
BCE(risk)
BCE(language_consistency)
```

---

## 16. 第四阶段：实现 SafeSteer 推理

第四阶段目标：

```text
VLA 多采样 + critic 评分 + risk filtering + action reranking。
```

要实现：

```text
scripts/eval_safesteer.py
src/safesteer/steering/action_sampler.py
src/safesteer/steering/risk_filter.py
src/safesteer/steering/reranker.py
src/safesteer/steering/safesteer_agent.py
```

---

## 17. 第五阶段：加入 failure recovery

第五阶段目标：

```text
当所有候选动作风险过高时，触发 recovery。
```

第一版 recovery 用规则：

```text
reobserve
resample
retreat
reset_to_safe_pose
open_gripper
```

要实现：

```text
src/safesteer/steering/recovery.py
```

---

## 18. 第六阶段：完整实验与消融

第六阶段目标：

```text
完成论文主实验和消融。
```

实验组：

```text
Base VLA
Random sampling
Confidence selection
Value-only
Risk-only
Value + Risk
Value + Risk + Recovery
Full SafeSteer-VLA
```

消融：

```text
K candidate number
risk threshold
critic data size
with/without recovery
with/without language branch
IID/OOD tasks
```

---

## 19. 第七阶段：多 backbone 扩展

第七阶段再考虑：

```text
π0 / π0-FAST
SmolVLA
Octo if needed
```

要求：

```text
所有 backbone 必须实现同一个 BaseVLAPolicy 接口。
```

不要让后续 backbone 破坏第一阶段已经稳定的 OpenVLA-OFT pipeline。

---

## 20. 写给 Codex 的最终执行要求

Codex 请注意：

1. 当前不要试图一次性完成整个项目。
2. 请先完成 **第一阶段：OpenVLA-OFT + LIBERO baseline 跑通**。
3. 但是写代码时必须有整个项目的整体意识：
   - 目录结构要清晰；
   - 接口要稳定；
   - 配置要规范；
   - 不要写死模型路径和环境路径；
   - 不要让第一阶段代码变成一次性脚本；
   - 后续必须能自然加入 critic、reranking、recovery、多 backbone 和多环境。
4. 代码应参考优秀开源项目的组织习惯，例如：
   - OpenVLA-OFT 的 LIBERO evaluation 组织方式；
   - openpi 的 policy/config/checkpoint 思路；
   - LeRobot 的 dataset/policy 规范化思路；
   但不要盲目复制代码，必须保持本项目结构简洁、稳定、可维护。
5. 第一阶段优先保证：
   - 可运行；
   - 可复现；
   - 可记录；
   - 可扩展；
   - 不冗余。
6. 如果遇到外部依赖复杂、OpenVLA-OFT 环境无法立即安装的问题，请先实现 mock policy 和 smoke test，保证项目框架能运行，再接真实 OpenVLA-OFT。
7. 第一阶段完成后，再开始第二阶段数据采集与风险标注。

---

## 21. 第一阶段的最高优先级 TODO

```text
[ ] Create project skeleton
[ ] Implement config loading
[ ] Implement logging and seed utilities
[ ] Implement BaseManipulationEnv
[ ] Implement LiberoEnv wrapper scaffold
[ ] Implement BaseVLAPolicy
[ ] Implement OpenVLAOFTPolicy wrapper scaffold
[ ] Implement rollout data structure
[ ] Implement metrics computation
[ ] Implement run_stage1_baseline.py
[ ] Implement mock mode for smoke testing
[ ] Save config.yaml, metrics.json, rollout_summary.csv, rollouts/*.pkl
[ ] Add basic tests
[ ] Update README with setup and stage-1 usage
```

**请先完成第一阶段。**
