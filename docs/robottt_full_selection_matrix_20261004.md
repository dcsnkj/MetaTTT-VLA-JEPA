# robottt 全量 VLA-JEPA TTT 选择矩阵

日期：2026-10-04（Asia/Shanghai）

## 运行范围

已在 `robottt` 的 8 张 Ascend910B3 上完成 25 个独立任务：

- 5 个条件：`related_k16_r2_s6`、`related_k40_r2_s6`、
  `related_k16_r3_s6`、`harmful_k16_r2_s6`、
  `irrelevant_k16_r2_s6`；
- 5 个种子：7、11、13、17、19；
- 每卡一个 worker，共 8 并发；结果 `completed=25`、`failed=0`；
- 模型和验证集固定：VLA-JEPA-LIBERO checkpoint，10 条
  `related_heldout`，输入窗口 `[c-4,c+4)`；
- 安全门保持不变：phase improvement > 0、nonphase degradation <= 0.02、
  action drift <= 0.10、score threshold 关闭；
- 动作探针仍是真实双视角图像 + 显式零状态，不是机器人遥测或 SR。

## 汇总结果

| 条件 | 提交率 | 平均 phase improvement | 最小 | 最大 | 平均 action RMS |
|---|---:|---:|---:|---:|---:|
| `related_k16_r2_s6` | 4/5 | `+1.0180e-5` | `-1.4305e-6` | `+2.9325e-5` | `0.003184` |
| `related_k40_r2_s6` | 4/5 | `+1.6880e-5` | `-1.1683e-5` | `+4.6015e-5` | `0.003985` |
| `related_k16_r3_s6` | 3/5 | `+6.5804e-6` | `-3.0756e-5` | `+4.6730e-5` | `0.002684` |
| `harmful_k16_r2_s6` | 4/5 | `+1.7500e-5` | `-3.8147e-6` | `+4.1723e-5` | `0.001934` |
| `irrelevant_k16_r2_s6` | 5/5 | `+2.4176e-5` | `+9.5367e-7` | `+4.0054e-5` | `0.003544` |

按同一 seed 配对比较：

| 比较 | 平均差值 |
|---|---:|
| `related_k16_r2_s6 - harmful_k16_r2_s6` | `-7.3195e-6` |
| `related_k16_r2_s6 - irrelevant_k16_r2_s6` | `-1.3995e-5` |

## 判断

TTT 本身确实能改变 held-out 代理 loss 和动作输出，但本轮全量结果没有支持
“正确 related 视频选择优于错误或无关视频”的核心假设：

1. `irrelevant` 的平均 improvement 最高，提交率也最高；
2. `harmful` 的平均 improvement 高于 `related_k16`；
3. 同 seed 配对后，related 相对两个负对照的平均差值都是负的；
4. 最宽的目标窗口 `r3` 没有改善，反而降低了提交率；
5. 把 related train 从 16 增到 40 只把均值抬到 `1.69e-5`，仍不高于
   negative controls。

因此当前代理实验应记录为 **selection-specific NO-GO**。这不等同于
VLA-JEPA 或 TTT 完全无效，而是说在这套 contact bank、零状态 action probe
和当前 masked JEPA loss 下，正确来源选择没有形成可辨识的额外收益。不能
据此进入论文成功率结论，也不应继续扩大同一注册的全量任务。

## 证据

- 远端状态与聚合：
  `/home/ma-user/work/<USER>/outputs/metattt-npu-full-selection-matrix-20261004-v2/status.json`
- 本地镜像：
  `.runtime/huaweicloud/robottt_results/full_selection_matrix_20261004_v2/status.json`
- 配对分析：
  `.runtime/huaweicloud/robottt_results/full_selection_matrix_20261004_v2/paired_analysis.json`
- `status.json` SHA-256：
  `d6aaa12ff6d8b8f791138a650f59c64cafd28d3205a51b2a3349986d6c4d8e6b`

第一次启动因编排器预先创建了 runner 自己的输出目录而全部在加载前失败，
批次 `...-v1` 原样保留为失败审计记录；上述结论只使用修正后的
`...-v2` 批次。
