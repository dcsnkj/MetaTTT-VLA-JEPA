# robottt TTT 梯度根因诊断

日期：2026-10-04（Asia/Shanghai）

## 目的

全量选择矩阵出现 selection-specific no-go 后，本诊断不更新参数，只比较
RoboInter 不同来源池产生的 Qwen LoRA 梯度方向，区分以下两种可能：

1. 数据选择本身没有产生可区分的梯度；
2. 数据产生了可区分梯度，但当前 held-out/action 指标不敏感。

模型固定为 VLA-JEPA-LIBERO，使用同一 contact 窗口、LoRA 初始化方式和
`related_heldout`。唯一变化是训练来源池或随机种子。

## 总体梯度方向

五个种子下，`related_all40` 与其他来源的梯度余弦：

| 来源 | seed 7 | 11 | 13 | 17 | 19 |
|---|---:|---:|---:|---:|---:|
| related first16 | `0.953` | `0.952` | `0.950` | `0.950` | `0.952` |
| harmful first16 | `0.912` | `0.913` | `0.920` | `0.906` | `0.910` |
| irrelevant first16 | `0.939` | `0.939` | `0.942` | `0.936` | `0.934` |
| related held-out validation | `0.952` | `0.951` | `0.949` | `0.949` | `0.952` |

结论：不同来源池的梯度方向高度共线，且跨种子非常稳定。related 与
irrelevant 的余弦始终在 `0.934–0.942`，说明来源差异只占梯度的一小部分。

## 公共方向投影

把 harmful 和 irrelevant 的梯度方向作为公共方向，投影掉后再比较 related
残差与 held-out 梯度：

| 指标 | seed 7 | 11 | 13 | 17 | 19 |
|---|---:|---:|---:|---:|---:|
| raw related-vs-validation | `0.952` | `0.951` | `0.949` | `0.949` | `0.952` |
| 去除公共方向后的 residual-vs-validation | `0.118` | `0.090` | `0.084` | `0.099` | `0.095` |
| residual norm / raw norm | `0.370` | `0.364` | `0.353` | `0.376` | `0.369` |

结论：当前对 held-out 有帮助的梯度几乎全部是跨来源共享的方向。related 数据
特有的残差分量既不大，也不指向 held-out。仅靠“选对视频”无法让这个 loss
产生选择性收益。

## 逐层检查

在 seed 7 的 112 个 LoRA 张量中：

- `9/112` 个张量的 related-vs-irrelevant 余弦低于 `0.8`；
- `1/112` 个张量低于 `0.5`；
- 最低的是 layer 25 的 `q_proj.lora_up`，余弦 `0.347`，但它与 held-out
  的方向余弦也只有 `0.765`；
- related-vs-irrelevant 较低且同时与 held-out 较一致的还有 layer 6、8、
  10、12、18 的部分 q projection。

这说明层选择可能有很小的探索空间，但目前证据不足以支持直接开始大规模
分层 TTT。任何后续层选择实验都必须只用梯度诊断选择层，不能根据最终
improvement 反选。

## 诊断结论

本轮的 no-go 主要来自目标函数，而不是动作探针或随机波动：

- masked future-latent loss 学到的主要是跨视频共享的接触动态；
- related、harmful、irrelevant 的梯度差异很小，且差异方向不帮助 held-out；
- 因此提高训练视频数、加宽 contact mask、增加步数都只能放大公共方向；
- 继续在同一 loss 和同一 contact bank 上做来源选择实验，预计不会得到
  稳定的选择优势。

## 下一步可探索方向

按优先级：

1. **动作相关目标**：引入真实或代理 action consistency，让梯度能够区分
   “哪些视频会改善动作”，而不是只改善通用 world loss。
2. **来源对比损失**：在固定 phase/token budget 下显式对比 correct 与
   hard-negative contact videos；只有在梯度残差诊断显示方向改善后才运行
   多卡实验。
3. **层选择只作为次级消融**：先用梯度诊断冻结少数候选层，再检查其
   residual alignment；不得用 held-out outcome 选层。
4. **停止当前协议的扩量**：不再重复 related/harmful/irrelevant 的全量
   matrix，除非目标函数或数据契约发生变化。

## 证据

- 本地报告：
  `.runtime/huaweicloud/robottt_results/gradient_diagnostics_20261004/`
- 远端报告：
  `/home/ma-user/work/<USER>/outputs/metattt-npu-gradient-residual-20261004-seed{7,11,13,17,19}/report.json`
  和
  `/home/ma-user/work/<USER>/outputs/metattt-npu-gradient-layer-diagnostic-20261004-v1/report.json`
- 诊断脚本：
  `metattt/scripts/explore_robointer_gradients_npu.py`
