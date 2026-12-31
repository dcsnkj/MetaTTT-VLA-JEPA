# robottt 经验库 contact 特异性实验

日期：2026-10-04（Asia/Shanghai）

## 假设

前一轮 related/harmful/irrelevant 选择没有差异，可能是因为：

> 经验库中的条目全部包含 contact；即使任务相关性不同，contact-phase
> TTT 都能获得相似的接触动态监督。

本实验直接比较真实 contact target 与同视频非接触 target：

- `offset=0`：原始 contact 邻域 `[c-2,c+3)`；
- `offset=-16`：目标移到 contact 前 16 帧；
- `offset=-32`：目标移到 contact 前 32 帧。

输入窗口随目标一起移动，验证集始终保持原始 contact `related_heldout`。

## 数据前提

bank 审计确认：

- 150/150 episodes 都有合法 contact frame；
- related-train、harmful、irrelevant 全部包含 contact phase；
- harmful/irrelevant 的差别是任务相关性，不是“没有接触”。

## 结果

每个条件运行 3 个种子，每次 6 步 TTT，同一安全门：

| 来源池 | target | 提交率 | 平均 held-out improvement | 平均 nonphase degradation |
|---|---|---:|---:|---:|
| related | contact | 3/3 | `+1.693e-5` | `-0.95e-6` |
| related | -16 帧 | 2/3 | `+0.302e-5` | `+2.02e-5` |
| related | -32 帧 | 2/3 | `+0.894e-5` | `+1.65e-5` |
| harmful | contact | 2/3 | `+1.291e-5` | `+2.23e-5` |
| harmful | -16 帧 | 2/3 | `+0.409e-5` | `+3.20e-5` |
| harmful | -32 帧 | 2/3 | `-0.668e-5` | `+0.33e-5` |
| irrelevant | contact | 3/3 | `+1.717e-5` | `+4.47e-5` |
| irrelevant | -16 帧 | 1/3 | `-1.204e-5` | `-1.86e-5` |
| irrelevant | -32 帧 | 1/3 | `-0.199e-5` | `+3.81e-5` |

汇总：

| 来源池 | contact minus 两个非接触 offset 平均 |
|---|---:|
| related | `+1.095e-5` |
| harmful | `+1.421e-5` |
| irrelevant | `+2.418e-5` |

## 结论

实验支持“经验库都是有用 contact”的解释：

1. 三个来源池在真实 contact target 下都产生正的平均 held-out 改善；
2. 将目标移出 contact 后，平均改善下降，提交率下降；
3. harmful/irrelevant 并不缺少 contact，因此它们仍能改善 contact
   held-out；之前的来源选择 no-go 与此一致；
4. 当前 masked future-latent loss 对“是否有 contact”敏感，但对
   related/harmful/irrelevant 的任务相关性不敏感。

这不是说经验库无效。相反，bank 对 contact-phase TTT 是有效的；它说明
这份 bank 不能用于验证“任务相关性选择”优势，因为所有条目都提供了同类
contact 动态。

若要继续验证选择价值，必须改成以下之一：

- 引入包含非接触/失败阶段的对照 bank；
- 使用 action-related objective，而不是只优化 contact future-latent loss；
- 构造真正缺少目标 phase 的 hard-negative 条目，而不是只改变任务标签。

## 证据

- 本地：
  `.runtime/huaweicloud/robottt_results/contact_specificity_20261004/`
- 远端：
  `/home/ma-user/work/<USER>/outputs/metattt-npu-contact-specificity-20261004-v1/`
- runner：
  `metattt/scripts/sweep_robointer_npu.py`
