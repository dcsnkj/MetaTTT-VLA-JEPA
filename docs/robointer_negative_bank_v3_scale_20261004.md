# robottt v3 规模实验 10/20/50

日期：2026-10-04（Asia/Shanghai）

## 数据构造

从修正后的 v3 negative bank 构造 instruction-stratified 子集：

- related：10、20、40（40 是唯一训练集上限，held-out 10 条不得用于训练）；
- harmful contact：10、20、50；
- harmful noncontact：10、20、50；
- irrelevant noncontact：10、20、50。

子集由 `metattt/scripts/build_robointer_scale_subsets_v3.py` 确定性生成，
选择规则为按 instruction 分组后 round-robin，不允许按结果反选。

## 实验范围

使用 8 张 Ascend910B3 运行：

- 12 个条件 × 5 seeds = 60 个独立任务；
- 全部使用 `r2-k16-s6`；
- 每个视频 2.5 token mass；
- `completed=60`、`failed=0`。

## 结果

| 条件 | 提交率 | 平均 phase improvement | SD |
|---|---:|---:|---:|
| `related_n10` | 3/5 | `+1.2088e-5` | `2.3719e-5` |
| `related_n20` | 2/5 | `-0.2265e-5` | `2.2269e-5` |
| `related_n40` | 4/5 | `+2.0480e-5` | `2.1434e-5` |
| `harmful_contact_n10` | 2/5 | `+0.5221e-5` | `3.6860e-5` |
| `harmful_contact_n20` | 2/5 | `+0.3743e-5` | `2.0223e-5` |
| `harmful_contact_n50` | 4/5 | `+1.8907e-5` | `1.9075e-5` |
| `harmful_noncontact_n10` | 3/5 | `-0.3767e-5` | `2.0534e-5` |
| `harmful_noncontact_n20` | 2/5 | `+0.1717e-5` | `1.6564e-5` |
| `harmful_noncontact_n50` | 3/5 | `+1.8287e-5` | `3.5268e-5` |
| `irrelevant_noncontact_n10` | 4/5 | `+2.0862e-5` | `2.4677e-5` |
| `irrelevant_noncontact_n20` | 3/5 | `+1.1563e-5` | `1.7228e-5` |
| `irrelevant_noncontact_n50` | 3/5 | `+0.2980e-5` | `2.7677e-5` |

同 seed 配对差值：

| 比较 | 平均 |
|---|---:|
| related_n10 - irrelevant_n10 | `-0.8774e-5` |
| related_n20 - irrelevant_n20 | `-1.3828e-5` |
| related_n40 - irrelevant_n50 | `+1.7500e-5` |

## 判定

规模扩大后仍没有稳定的 selection advantage：

1. related 没有随视频数单调提升；
2. irrelevant noncontact 在小规模下反而高于对应 related；
3. 只有 related_n40 相对 irrelevant_n50 的平均配对差值转正，但另外两档为负；
4. harmful contact 在 n50 上虽然提交率较高，仍不构成稳定正迁移结论。

最终判定仍为 **NO-GO for source selection under masked future-latent loss**。
v3 数据集和规模子集构造通过，但当前 loss 不应再用于扩大 selection 实验。
下一步必须转向 action-related 或显式对抗/对比目标。

## 证据

- 本地状态：
  `.runtime/huaweicloud/robottt_results/negative_bank_v3_scale_20261004/status.json`
- 本地分析：
  `.runtime/huaweicloud/robottt_results/negative_bank_v3_scale_20261004/analysis.json`
- 远端：
  `/home/ma-user/work/<USER>/outputs/metattt-npu-negative-v3-scale-full-20261004-v1/status.json`
- 规模子集：
  `robointer_negative_bank_v3/scales/`
- 编排器：
  `tools/run_v3_scale_full_matrix_20261004.py`
