# robott v3 负例库全量实验

日期：2026-10-04（Asia/Shanghai）

## 范围

v3 noncontact 已按 5 帧目标与 `r2-k16-s6` 对齐，所有条件均为 2.5 token
mass。全量矩阵包含 8 个条件 × 5 seeds，共 40 个独立任务，使用 8 张
Ascend910B3。`completed=40`、`failed=0`。

条件：

- related K=16 / all40；
- harmful wrong-action contact K=16 / all50；
- harmful noncontact K=16 / all50；
- irrelevant noncontact K=16 / all50。

## 结果

| 条件 | 提交率 | 平均 phase improvement | 最小 | 最大 |
|---|---:|---:|---:|---:|
| `related_k16` | 4/5 | `+1.0180e-5` | `-1.4305e-6` | `+2.9325e-5` |
| `related_all40` | 4/5 | `+1.6880e-5` | `-1.1683e-5` | `+4.6015e-5` |
| `harmful_contact_k16` | 4/5 | `+1.7500e-5` | `-3.8147e-6` | `+4.1723e-5` |
| `harmful_contact_all50` | 1/5 | `-1.3614e-5` | `-3.7313e-5` | `+8.5831e-6` |
| `harmful_noncontact_k16` | 2/5 | `-2.6226e-7` | `-8.5831e-6` | `+1.7405e-5` |
| `harmful_noncontact_all50` | 4/5 | `+1.2207e-5` | `-2.9922e-5` | `+5.6267e-5` |
| `irrelevant_noncontact_k16` | 3/5 | `+6.9141e-6` | `-2.9087e-5` | `+4.8757e-5` |
| `irrelevant_noncontact_all50` | 4/5 | `+2.0027e-5` | `-2.7418e-6` | `+3.9697e-5` |

同 seed 配对 `related_all40 - irrelevant_noncontact_all50`：

| seed | 差值 |
|---:|---:|
| 7 | `-2.2531e-5` |
| 11 | `-3.2425e-5` |
| 13 | `-3.1710e-5` |
| 17 | `+2.2173e-5` |
| 19 | `+4.8757e-5` |

平均配对差值为 `-3.1471e-6`，方向不稳定。

## 判定

全量结果仍不支持“related contact 稳定优于确定 negative”：

1. 全量 `irrelevant_noncontact_all50` 的平均 improvement 最高；
2. `harmful_contact_k16` 高于 `related_k16`；
3. related 与 irrelevant 的配对差值跨 seed 符号翻转，平均为负且不稳定；
4. 这说明 held-out contact future-latent loss 不是可靠的来源选择指标；
5. 数据语义已经修正，但不能用当前 loss 做全量 selection 结论。

正式判定：**NO-GO for source selection, with v3 data integrity PASS**。
数据集本身可以继续用于后续 objective 实验；当前 masked future-latent
目标不能作为论文级 selection 指标。

## 证据

- 本地全量状态：
  `.runtime/huaweicloud/robottt_results/negative_bank_v3_full_20261004/status.json`
- 本地配对分析：
  `.runtime/huaweicloud/robottt_results/negative_bank_v3_full_20261004/analysis.json`
- 远端：
  `/home/ma-user/work/<USER>/outputs/metattt-npu-negative-v3-full-20261004-v1/status.json`
- 全量编排器：
  `tools/run_v3_negative_full_matrix_20261004.py`
