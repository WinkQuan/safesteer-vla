# Stage 4 Conservative SafeSteer Results

本文记录 Stage 4 conservative SafeSteer 在 `libero_spatial` 10-task
设置上的调参结论。目标是解释为什么当前默认配置采用强保守策略，而不是继续进入
Stage 5 recovery。

## 实验设置

- Suite: `libero_spatial`
- Tasks: `0-9`
- Evaluation size: `100 episodes`
- Seed: `13`
- Base policy: frozen OpenVLA-OFT
- Critic: `outputs/critics/stage3_mlp_multitask/checkpoint.pt`
- VLA checkpoint: `third_party/checkpoints/openvla-oft/libero-spatial`

所有实验产物位于 `outputs/`，该目录为本地 ignored 目录，不进入 Git。

## 推荐配置

当前推荐的 conservative SafeSteer 配置是：

```yaml
risk_filter:
  risk_threshold: 0.65
  max_action_delta: 0.15
  keep_base_candidate: true

reranker:
  success_weight: 1.0
  lang_consistency_weight: 0.5
  risk_weight: 1.0
  deviation_weight: 1.0
  base_switch_margin: 0.05
```

工程含义：

- `keep_base_candidate=true`: base candidate 永远可选。critic 可以标记 base
  为高风险用于诊断，但不能把 base action 踢出候选集。
- `max_action_delta=0.15`: 非 base 候选距离 base action 过大时直接过滤。
- `deviation_weight=1.0`: reranker 对偏离 base 的动作施加显式惩罚。
- `base_switch_margin=0.05`: 非 base 候选必须明显优于 base 才能切换。

## 100-Episode 对照

| Run | Success | Failures | Fallback | Base Selected | Non-Base Selected | Avg Delta | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Base | 1.00 | 0 | 0.0000 | 1.0000 | 0.0000 | 0.000000 | OpenVLA-OFT base policy |
| F keep-base | 0.98 | 2 | 0.0000 | 0.9884 | 0.0116 | 0.002031 | 2 task-5 timeouts |
| H keep-base | 0.99 | 1 | 0.0000 | 0.9969 | 0.0031 | 0.000536 | 1 task-5 timeout |
| H delta0.15 keep-base | 1.00 | 0 | 0.0000 | 0.9993 | 0.0007 | 0.000097 | Current conservative default |

对应输出目录：

- `outputs/stage4_base_spatial_10task_100ep_seed13`
- `outputs/stage4_multitask_critic_F_keep_base_spatial_10task_100ep_seed13`
- `outputs/stage4_multitask_critic_H_keep_base_spatial_10task_100ep_seed13`
- `outputs/stage4_multitask_critic_H_delta015_keep_base_spatial_10task_100ep_seed13`

## 关键观察

1. `keep_base_candidate` 解决了 fallback 问题。旧 F/H 配置中 fallback 约为
   `0.11`，keep-base 后降到 `0.0`。
2. `F keep-base` 和 `H keep-base` 仍会轻微伤害 base policy。失败都集中在
   task 5 timeout，且失败 episode 中出现接近 `max_action_delta=0.2` 的非
   base 选择。
3. `max_action_delta=0.15` 加 `deviation_weight=1.0` 后，100 episodes 达到
   `100/100` 成功，但 non-base selected rate 只有 `0.0007`，基本是
   base-preserving mode。
4. Critic calibration 仍有问题。诊断中 base action 在 task 9 和 task 4
   经常被 critic 判为高风险，但 keep-base 策略避免了这些误判触发 fallback。

## 当前结论

Stage 4 当前应固化为 base-preserving conservative mode。它的主要价值是提供
SafeSteer 推理闭环、候选评分、过滤、重排和诊断日志，同时尽量不伤害已经稳定的
base OpenVLA-OFT policy。

当前不建议进入 Stage 5 recovery。原因是现阶段的主要问题不是 recovery 缺失，
而是 critic 对部分 task 的风险校准不可靠，以及对少量扰动动作的失败风险识别不足。

## 后续方向

推荐顺序：

1. 在 `libero_object` / `libero_goal` 上先跑 base 对照。
2. 用当前 conservative 默认配置跑对应 SafeSteer 对照。
3. 如果 conservative SafeSteer 不伤害 base，再考虑扩大数据采集和 critic
   calibration。
4. 只有当 critic 能稳定识别危险扰动，并且 SafeSteer 在多个 suite 上不伤害 base
   后，再进入 Stage 5 recovery。

