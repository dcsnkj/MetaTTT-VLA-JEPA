# robottt 任务匹配 TTT 探索

日期：2026-10-04（Asia/Shanghai）

## 假设

前一轮 category 选择矩阵 no-go 后，提出了更细的假设：

> 当前 fixed first-K 混合了多个 task/instruction；如果按 held-out 的
> instruction 匹配训练视频，matched 梯度应比 mismatched 更指向该
> held-out，并转化为更好的 TTT 更新。

## 第一层：梯度预筛

对每条 held-out 视频，比较 same-instruction train batch 与相同条数的
cross-instruction control 对 LoRA 梯度的方向。五颗种子结果：

| seed | matched 胜出 | 平均 matched-mismatched alignment |
|---:|---:|---:|
| 7 | 8/10 | `+0.0555` |
| 11 | 9/10 | `+0.0823` |
| 13 | 6/10 | `+0.0485` |
| 17 | 6/10 | `+0.0452` |
| 19 | 9/10 | `+0.0880` |

这说明 instruction 匹配确实给单步梯度方向带来了一点正向信号，虽然
不稳定。

## 第二层：真实 6 步 TTT 小矩阵

对 seed 7 的 10 条 related-heldout 分别运行三组配对：

- `matched`：同 instruction train videos；
- `mismatched`：相同条数的不同 instruction 视频；
- `fixed_prefix`：当前固定前缀选择。

结果：

- matched 只在 **2/10** 条 held-out 上优于 mismatched；
- matched 平均 paired improvement 为 **`-6.7472e-5`**；
- matched commit 率为 `6/10`，mismatched 为 `8/10`；
- fixed-prefix 在多数视频上位于两者之间或更好。

### 典型结果

| held-out | matched improvement | mismatched improvement | 差值 |
|---|---:|---:|---:|
| `rh20t_077007` | `+7.3791e-5` | `+1.0717e-4` | `-3.3379e-5` |
| `rh20t_077261` | `+5.6267e-5` | `+2.0504e-4` | `-1.4877e-4` |
| `rh20t_077390` | `+3.7670e-5` | `+1.0729e-6` | `+3.6597e-5` |
| `rh20t_077774` | `+2.4557e-5` | `-6.6042e-5` | `+9.0599e-5` |
| `rh20t_077775` | `-5.0545e-5` | `+1.2207e-4` | `-1.7262e-4` |

## 判断

instruction matching 的单步梯度优势没有转化为多步 TTT 收益：

1. 梯度余弦的轻微改善被 6 步 LoRA 的优化动态和视频特异性主导；
2. matched 的实际 commit 率还低于 mismatched；
3. fixed-prefix 没有被稳定击败；
4. 任务匹配分支没有形成可复现的 selection advantage。

因此这一步仍为 **NO-GO**。当前 masked future-latent loss 缺少能够把
“正确任务/来源”转化为 held-out 参数更新的约束。下一步不应继续细调
videos 或 instruction matching，而应改变目标函数：

- 引入 action-related consistency 或可验证的动作代理指标；
- 或设计 correct-vs-hard-negative 的显式对比更新，并先做梯度残差预筛；
- 在此之前不重新占用 8 卡跑 selection matrix。

## 证据

- 本地：
  `.runtime/huaweicloud/robottt_results/task_matching_20261004/`
- 远端：
  `/home/ma-user/work/<USER>/outputs/metattt-npu-task-matching-gradient-20261004-seed{7,11,13,17,19}/report.json`
  和
  `/home/ma-user/work/<USER>/outputs/metattt-npu-task-matching-seed7-*/report.json`
- 脚本：
  `metattt/scripts/explore_task_matching_gradients_npu.py`
  和
  `metattt/scripts/run_task_matching_ttt_npu.py`
