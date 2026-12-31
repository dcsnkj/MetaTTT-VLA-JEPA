# robottt 接触 TTT 选择强度扫描

日期：2026-10-04（Asia/Shanghai）

## 范围

本轮只使用已完成的单卡 `robottt` 链路，在真实 VLA-JEPA-LIBERO
checkpoint、RoboInter contact bank 和 Qwen q/v LoRA 上比较 TTT
选择强度。没有启动全量实验，没有改安全门，也没有运行 LIBERO 或机器人
成功率高。

固定项：

- NPU：`npu:0`，未并行占用其他卡。
- 模型：`/home/ma-user/work/<USER>/models/vla_jepa_libero_20261003`
- 训练/验证数据：`related_train` / `related_heldout`，验证始终使用原始
  `[c-1,c+2)` contact span，共 10 条 held-out 视频。
- 输入窗口：始终为 `[c-4,c+4)` 连续 8 帧，不随目标 mask 改变。
- 安全门：`min_phase_improvement=0`、`max_nonphase_degradation=0.02`、
  `max_action_drift=0.10`、`score_threshold=null`。
- 动作探针：真实双视角视频帧 + 明确标记的零状态，不是遥测，也不是成功率。

本轮的“放宽”只改变：

1. contact 目标邻域：`[c-1,c+2)`、`[c-2,c+3)` 或 `[c-3,c+4)`；
2. 每个 TTT 组的训练视频数：4、8、16 或 24；
3. 每次事务的优化步数：3 或 6；
4. 一个 soft-boundary 中间档。

## 主扫描

完整的第一轮结果位于：

- 远端：`/home/ma-user/work/<USER>/outputs/metattt-npu-selection-sweep-20261004-v1/summary.json`
- 本地：`.runtime/huaweicloud/robottt_results/selection_sweep_20261004/selection_sweep_v1_summary.json`

种子 7 的关键结果：

| 组 | 每视频 token mass | 训练视频 | steps | held-out improvement | action RMS | 结果 |
|---|---:|---:|---:|---:|---:|---|
| `r1-k4-s3` | 1.5 | 4 | 3 | `+2.8610e-5` | `0.004689` | commit |
| `r1-k8-s3` | 1.5 | 8 | 3 | `+6.1989e-6` | `0.001989` | commit |
| `r1-k16-s3` | 1.5 | 16 | 3 | `-2.0266e-6` | `0` | rollback |
| `r1-k24-s3` | 1.5 | 24 | 3 | `-7.7486e-6` | `0` | rollback |
| `r2-k4-s3` | 2.5 | 4 | 3 | `+9.7752e-6` | `0.006785` | commit |
| `r2-k16-s3` | 2.5 | 16 | 3 | `-1.7881e-5` | `0` | rollback |
| `r3-k4-s3` | 3.0 | 4 | 3 | `+1.3351e-5` | `0.008589` | commit |
| `r3-k16-s3` | 3.0 | 16 | 3 | `+2.5034e-6` | `0.007138` | commit |
| `soft1-k16-s3` | 2.0 | 16 | 3 | `+9.7752e-6` | `0.003690` | commit |
| `r2-k16-s6` | 2.5 | 16 | 6 | `+2.9325e-5` | `0.005326` | commit |
| `r3-k16-s6` | 3.0 | 16 | 6 | `+4.6730e-5` | `0.009113` | commit |

结论：单纯增加训练视频数在 3 步时没有稳定收益；目标邻域扩到中等强度并
把优化步数增加到 6 步时，种子 7 上的 held-out 代理 loss 改善和动作变化
最明显。

## 多种子复现

使用相同设置重跑种子 `11`、`13`，每组从同一 checkpoint 和同一 LoRA
基线恢复。结果：

| 组 | 种子 | improvement | nonphase degradation | action drift | 结果 |
|---|---:|---:|---:|---:|---|
| `r1-k4-s3` | 7 | `+2.8610e-5` | `-1.3590e-5` | `0.004689` | commit |
| `r1-k4-s3` | 11 | `-1.8716e-5` | `+2.6226e-6` | `0.007808` | rollback |
| `r1-k4-s3` | 13 | `+1.3590e-5` | `+1.4782e-5` | `0.005120` | commit |
| `r2-k16-s6` | 7 | `+2.9325e-5` | `-5.7220e-6` | `0.005326` | commit |
| `r2-k16-s6` | 11 | `+5.2452e-6` | `-1.5020e-5` | `0.001894` | commit |
| `r2-k16-s6` | 13 | `+1.6212e-5` | `+1.7881e-5` | `0.003004` | commit |
| `r3-k16-s6` | 7 | `+4.6730e-5` | `+3.1471e-5` | `0.009113` | commit |
| `r3-k16-s6` | 11 | `-3.0756e-5` | `+3.3379e-6` | `0.007735` | rollback |
| `r3-k16-s6` | 13 | `+1.2755e-5` | `+3.3736e-5` | `0.002522` | commit |

三次种子汇总：

| 组 | commit | mean improvement | sd | mean action RMS |
|---|---:|---:|---:|---:|
| `r1-k4-s3` | 2/3 | `+7.8281e-6` | `2.4183e-5` | `0.003270` |
| `r2-k16-s6` | 3/3 | `+1.6928e-5` | `1.2056e-5` | `0.003408` |
| `r3-k16-s6` | 2/3 | `+9.5765e-6` | `3.8841e-5` | `0.003878` |

## 判断

1. **TTT 有可测的代理效果，但不是稳健的大幅提升。** 中等档
   `r2-k16-s6` 在三颗种子全部通过原有安全门，平均 held-out 代理 loss
   改善约为 `1.69e-5`。
2. **继续放宽到最宽目标并不更好。** `r3-k16-s6` 的平均值更低、方差
   更大，并且种子 11 回滚。说明“更多目标 token”不是单调收益。
3. **3 步时代，增加训练视频数基本是负收益。** `r1-k16-s3` 和
   `r1-k24-s3` 都按原安全门回滚。
4. **目前不能据此宣称策略效果。** 指标是 held-out video-loss 和零状态
   action probe，不是 LIBERO/机器人成功率；全量实验仍应挂起。

## 证据哈希

- `sweep_robointer_npu.py`：`e79605fb79f7beb3d7293bceb59420950afd7f6c0415bd5e356d4f0e861c1521`
- `selection_sweep_v1_summary.json`：`8da88c330bdd9dd6061e08b1c00896374fef17a2241d1ff9f337b1786395e738`
- `replication_seed11_summary.json`：`67b3e30461e57b3c2196f2c17b9cff221da021d51993e7bbff33dabfbf4b97b9`
- `replication_seed13_summary.json`：`171e7f3889c379d2177b885b3323576b2fddbeb4b742c7569daebbe568e361e4`
