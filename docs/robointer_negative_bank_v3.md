# RoboInter Negative Bank v3

日期：2026-10-04（Asia/Shanghai）

## 目的

v2 的 harmful/irrelevant 数据全部包含 contact target，因此对
contact-phase masked TTT 来说都可能提供有用监督。v3 在不修改 v2 的
前提下，重新构造两个语义明确的负例池：

## 定义

| 池 | 视频来源 | TTT target | 语义 |
|---|---|---|---|
| `related` | 原 related 40/10 | contact `[c-1,c+2)` | 正确任务和接触 |
| `harmful` | 原 harmful 50 | contact `[c-1,c+2)` | 同物体接触，但动作是 touch/push，与稳定抓取目标冲突 |
| `harmful_noncontact` | 同 harmful 50 | noncontact `[c-17,c-14)` | 同物体、同场景，但目标窗口完全不含 contact |
| `irrelevant` | 原 irrelevant 50 | noncontact `[c-17,c-14)` | 不同任务，且目标窗口完全不含 contact |

`noncontact` 输入窗口为 `[c-20,c-12)`，与 contact frame 不重叠。

## 文件

- `robointer_negative_bank_v3/rh20t_negative_phase_manifest_v3.json`
- `robointer_negative_bank_v3/related_train_selections_v3.json`
- `robointer_negative_bank_v3/related_heldout_selections_v3.json`
- `robointer_negative_bank_v3/harmful_selections_v3.json`
- `robointer_negative_bank_v3/harmful_noncontact_selections_v3.json`
- `robointer_negative_bank_v3/irrelevant_selections_v3.json`
- `robointer_negative_bank_v3/negative_bank_v3_audit.json`
- `configs/robointer_negative_v3.yaml`

v2 原始文件未修改；v3 通过以下命令生成：

```bash
python -m metattt.scripts.build_robointer_negative_bank_v3 \
  --source-bank robointer_contact_bank \
  --output-bank robointer_negative_bank_v3
```

`tests/test_robointer_negative_bank_v3.py` 覆盖 phase 选择、noncontact
不包含 contact frame 以及不覆盖 v2 manifest。

## 验证

本地和 robottt 远端均完成真实双视角解码：

| 池 | 数量 | shape | token mass |
|---|---:|---|---:|
| related train | 40 | `[40,2,8,3,256,256]` | `1.5` |
| related heldout | 10 | `[10,2,8,3,256,256]` | `1.5` |
| harmful | 50 | `[50,2,8,3,256,256]` | `1.5` |
| harmful_noncontact | 50 | `[50,2,8,3,256,256]` | `1.5` |
| irrelevant | 50 | `[50,2,8,3,256,256]` | `1.5` |

第一次 4 条件 × 3 seeds 的 TTT smoke 全部完成，说明新 selection/manifest
可以进入真实模型链路。该 smoke 不用于宣称负迁移效果；后续配对实验必须
固定相同更新预算并直接比较 held-out improvement、commit/rollback 率。

## 当前边界

v3 解决的是数据语义问题，不保证 harmful 一定会让 contact loss 变差。
如果后续实验中 harmful 仍然提升 contact held-out，那么应进一步改用
action-related objective 或更强的时间/动作反事实负例，而不能继续只改
视频标签。

## 证据

- 本地报告与脚本：
  `robointer_negative_bank_v3/`
- 远端：
  `/home/ma-user/work/<USER>/code/metattt_robointer_20261003/robointer_negative_bank_v3/`
- 远端 TTT smoke：
  `/home/ma-user/work/<USER>/outputs/metattt-npu-negative-v3-semantics-20261004-v1/`
