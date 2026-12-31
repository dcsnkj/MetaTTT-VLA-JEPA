# RoboInter-RH20T Contact Experience Bank — Local Audit

日期：2026-10-01（Asia/Shanghai）
执行位置：本地 Windows 开发机（`E:\VS Code\embodied AI\MetaTTT`），无 GPU、无 VLA-JEPA 权重
结论边界：本文件只证明**数据、代码契约、窗口/mask 与事务链路的本地可验证部分**。
它**不是**真实 VLA-JEPA 前向 / TTT 效果证据，不能用于任何成功率或 `Delta_select` 主张。

---

## 0. 一句话结论

新建的 150 条 RH20T contact 经验库在本地通过全部硬门（150 episode / 300 路视频真实解码 /
manifest 可字节级重生成 / selection 集合代数 / mask 非空且预算一致），
新加入的 `MultiViewOpenCVFrameDecoder` 与 loader 适配在补了 24 项测试后可用；
本地真实像素 → masked JEPA loss → Qwen-LoRA 等价投影 → held-out 视频验证 → commit/rollback
的事务链路已在替身模型上跑通。
但**本地工作副本此前是不完整的**（缺少 `metattt/adaptation/distributed.py` 等 26 个文件/版本），
且发现并修复了 4 个真实缺陷，其中 1 个会直接影响科学协议（contact 帧未被采样）。

---

## 1. 环境与执行方式

| 项目 | 值 |
|---|---|
| 本地 Python（测试用） | `.runtime/venv-smoke`（由 `anaconda3\envs\hrnet` 派生，torch 2.12.0+cpu、opencv 4.13.0、pytest 9.1.1、accelerate 1.15.0） |
| GPU | 无（`torch.cuda.is_available() == False`） |
| VLA-JEPA / Qwen / V-JEPA2 权重 | 本地不存在（只在 C500 的 `weights/`） |
| 远端访问 | 不可用：`finn_cci_c500` 依赖 `127.0.0.1:7897` SOCKS 代理，该端口未监听，SSH 在 banner exchange 超时 |
| 数据 | `robointer_contact_bank/` 150 episodes × (primary+wrist) MP4，全部可解码 |

复现命令（仓库根目录）：

```powershell
# 1) 银行硬门审计（含 300 路视频真实逐帧解码）
.runtime\venv-smoke\Scripts\python.exe -m metattt.scripts.audit_robointer_contact_bank \
    --decode planned --output .runtime\robointer_audit\bank_audit_final.json

# 2) 全仓测试（缺少上游 starVLA/ 的分布式用例无法在本地收集）
.runtime\venv-smoke\Scripts\python.exe -m pytest -q --ignore=tests/test_adaptation_distributed.py
```

---

## 2. 经验库审计结果（PASS）

审计脚本：`metattt/scripts/audit_robointer_contact_bank.py`（新增，fail-closed，任一违规即退出码 1）。

| 检查 | 结果 |
|---|---|
| episode 唯一性 / 总数 | 150 / 150，`episode_index` 无重复、无跨类别碰撞 |
| `length` / `contact_frame` 代数 | 150/150 合法，`0 ≤ contact_frame < length` |
| `phase_span == [c-1, c+2)` | 150/150 |
| `context_window == [c-4, c+4)` | 150/150（均有对称上下文） |
| primary/wrist MP4 存在且非空 | 300/300 |
| 从 `contact_bank_manifest_v2.json` **字节级重生成** manifest + 5 个 selection 文件 | 全部一致 |
| selection 集合代数 | related_train=40、related_heldout=10、harmful=50、irrelevant=50；train∩heldout=∅；四池并集=全库；`all_150` = 四池按序拼接 |
| 窗口规划（8 帧 / pre=3 / post=2） | 150/150 采样 8 个**连续**原始帧、索引合法、包含带注释的 contact 帧 |
| tubelet(2) + 丢弃首步后的 contact token 质量 | 全部 = `1.5`，**逐视频完全一致**（matched token budget） |
| 真实解码 | 300/300 视图流可解码；文件帧数与 manifest 零不一致；150/150 primary 与 wrist 像素**不相同** |

关键 SHA-256（写入 `.runtime/robointer_audit/bank_audit_final.json`）：

```text
contact_bank_manifest_v2.json          71dd0b4067d242ccb642ddf5885526a80ea9ada502fbe47cbfef1b5bbb8436a3
rh20t_contact_phase_manifest.json      c1e287f13ba5665f3de0f476d32364abbf616d3f4b80ffe24e2e4cbada084ef1
related_train_selections.json          8d8d0817026f44093fd16b4a2417ff3aa59484bbe7e473bc23f9b9ec84998af9
related_heldout_selections.json        0f4da61dc44a04f4fbbaf3d3fd80729cab18f1fe9c14f634e81311453366f0a7
harmful_selections.json                fc12b6fa2fca9810b23600033392f631706ee2000f46738a0963ecb5bbe5e9e7
irrelevant_selections.json             98c30cb94b2b01d0e29848db4d3817d5f4727345d4cabaef189f989b45103179
all_150_contact_selections.json        39702287f056f2f67e61ea8f12fb2eaca939e0db9ce56c8267d168a49b442eac
```

注：`harmful_selections.json` / `irrelevant_selections.json` 也是 builder 的产物，但 `build()` 的
返回值里没有它们；旧版审计只比较返回值，容易漏检。新审计对 scratch 目录内**所有** JSON 做比较。

---

## 3. 科学协议缺陷（已修复）：原配置不采样 contact 帧

`pre_context_frames` / `post_context_frames` 是相对 **phase span**（`[c-1, c+2)`，3 帧）而不是相对
contact 帧计数，`plan_phase_window` 先构造 `[span.start-pre, span.end+post)`，再在其中
**均匀采样 num_frames 个 bin 中心**。因此：

| 配置 | 实际窗口 | 采样索引（c=122） | contact 帧是否被采样 | token mask | 质量 |
|---|---|---|---|---|---|
| 原 `pre=4, post=4` | `[c-5, c+6)` 11 帧 | 117,119,120,121,123,124,125,127 | **否** | `[0.5, 0.5, 0.0]` | 1.0 |
| 现 `pre=3, post=2` | `[c-4, c+4)` 8 帧 | 118..125（连续） | **是** | `[0.5, 1.0, 0.0]` | 1.5 |

原配置与 README/handoff 中“8 帧上下文 `[c-4, c+4)`”的描述不符，且**把 `contact_frame` 本身排除在
输入上下文之外**——对一个自称 contact-token TTT 的方法来说这是实质性缺陷。已把
`configs/robointer_contact_v1.yaml` 改为 `pre=3 / post=2`，实现文档所述的 8 帧连续窗口、
contact 帧被采样、且 150 条视频 token 预算严格一致（1.5）。

> 若研究设计确实想要“更宽上下文下采样”的 4/4 网格，把两行改回即可；但必须在论文与
> 数据卡中写明真实采样网格 `[c-5,c+6)` 非连续 8 点、且不含 contact 帧。

审计脚本现在把“contact 帧必须被采样”作为硬门（`--pre-context-frames/--post-context-frames` 可覆盖，
默认从上述 YAML 读取），因此该缺陷不会静默复发。

---

## 4. 本地工作副本不完整 → 已用 C500 完整仓库补齐（0 缺失）

`git status` 不可用（本地不是 git 仓库），但通过比对用户自己的镜像快照
（`.codex_tmp/camera_v1e`、`.codex_tmp/stage1_guard_fix_f2be0e3`、`tmp/remote_clone` 等）发现：

* `metattt/adaptation/distributed.py` **完全缺失**，而 `metattt/adaptation/__init__.py` 仍
  `from metattt.adaptation.distributed import ...` → 本地 `import metattt.adaptation` 直接失败，
  4 个测试模块无法收集。
* `metattt/adaptation/{engine,optimizer,runtime,state}.py` 停留在 2026-09-04 版本，
  缺 `rebind_vla_jepa_ttt_optimizer` 与 `TTTStepBackend` 等 9/5–9/11 的改动。
* `metattt/backbones/{__init__,vla_jepa}.py`、`configs/metattt_adaptation.example.yaml`、
  9 个 `tests/*.py`、`configs/m5_controlled_contact_shift_reviewed_v1.json`（+attestation）、
  `configs/metattt_{oracle_diagnosis,retrieval}.example.yaml`、`docs/archive/*.pdf` 同样缺失或过期。
* 其中 `stage1_shifts_v1.json` 的 `expected_phase` 仍是 `contact`（正确值 `engage`）、
  `stage1_units_v1.json` 的 `action_stats_key` 仍是 `libero_no_noops`（应为 `franka`）——
  与 handoff 记载的后续修复相反，属**旧版本**。

**2026-10-01 补完**：发现 `E:\VS Code\embodied AI\C500\VLA-JEPA` 是**完整仓库**
（git HEAD `cd5ab95af2fd…`, 2026-09-15 20:48, branch `main`, 远端 `ginwind/VLA-JEPA`），
于是不再依赖快照考古，直接以它为权威源补齐：

* 恢复 overlay 缺失的 7 个文件：`metattt/scripts/{audit_stage1_phase_b_gate,run_stage1_shift_trigger_calibration}.py`、
  `configs/stage1_shifts_v{2,3}.json`、`configs/stage1_units_v3.json`、
  `tests/test_stage1_{phase_b_gate,shift_trigger_calibration}.py`。
* 刷新 8 个 C500 更新的文件：`metattt/evaluation/{libero_policy,m5_conditions,stage1_shifts}.py`、
  `tests/{preflight_stage1_libero_shifts,test_libero_policy,test_m5_conditions,test_stage1_shifts}.py`、
  `docs/m5_real_policy_baseline.md`。
* 备份：`.runtime/robointer_audit/c500_sync_backup_20261001_232826/`（含 `c500_sync_manifest.json`）。
* 更早的两次恢复脚本与备份：`recover_overlay.py` / `overlay_backup_20261001_194418/`、
  `local_backup_20261001_194009/`。

**补齐后的完整性结论**（`compare_c500.py` 可复算）：

```text
only_in_c500  = {}                       # overlay 已包含 C500 仓库的全部文件
only_in_overlay = 7 个 RoboInter 新文件   # 3 metattt + 1 config + 2 tests + 1 doc
different     = 4                        # 均为 RoboInter 改动（data/__init__、phase_bank_decoder、
                                         #   vla_jepa_loader、vla_jepa_phase_video.example.yaml）
```

即 **overlay = C500 @ cd5ab95 + RoboInter 增量，零缺失**。

**C500 仓库自身在本机可运行**：用 `.runtime/venv-smoke` 跑它自己的测试套件 →
`329 passed, 5 failed`，5 个失败与本文件 §6 证明的 Windows 环境产物完全相同。
补齐到 overlay 后全仓为 **347 passed**。

> 更正：本文件早期版本曾写“`tests/preflight_stage1_model_load.py` 的 9/14 版本本地不存在、
> `test_stage1_registration` 本地仍失败”。C500 仓库证明该结论**不成立**：C500 的
> `tests/preflight_stage1_model_load.py`（4999B, 09-11 00:26）与本地恢复版本**逐字节相同**，
> `metattt/evaluation/stage1_registration.py` 也完全相同，且该用例在恢复后即通过
> （`tests/test_stage1_registration.py` 现为 27 passed 组的一部分）。当时失败的唯一原因是
> overlay 里那个**测试文件**还是 9/10 旧版，恢复后已解决。上传前仍建议对齐到 C500 或更新。

---

## 5. 发现并修复的代码缺陷

| # | 文件 | 缺陷 | 影响 | 修复 |
|---|---|---|---|---|
| 1 | `metattt/adaptation/distributed.py` 等 | 文件缺失/过期（见 §4） | 本地 `import metattt.adaptation` 失败，整个 adaptation 层不可用 | 从最新快照恢复 26 个文件 |
| 2 | `metattt/data/multiview_opencv_decoder.py` | `view_names` 安全校验用 `Path(name).name != name`，而 `Path("..").name == ".."` 成立 | `view_names` 可含 `..`，把视图路径解析到共享目录之外（路径穿越） | 新增 `_is_safe_view_name`，显式拒绝 `""/./..` 及含分隔符的名字；新增 4 条回归用例 |
| 3 | `metattt/data/vla_jepa_loader.py` | `_get(video_config, "num_frames", config.framework.vj2_model.num_frames)` 的默认值被 Python **急求值** | 独立配置（如新的 `robointer_contact_v1.yaml`，没有 `framework` 段）即使写了 `num_frames` 也会 `AttributeError` | 改为惰性解析；新增 2 条回归用例（无 framework / 有 framework 无 num_frames） |
| 4 | `configs/robointer_contact_v1.yaml` | 三个路径是 Windows 绝对路径 | 上传到 Linux/C500 后必然路径失效 | 改为仓库根相对路径并注明运行目录 |

第 2、3 项都由新增测试直接暴露，不是静态推测。

---

## 6. 新增测试与结果

| 文件 | 内容 | 结果 |
|---|---|---|
| `tests/test_robointer_contact_bank.py` | 解码器单元测试（视图解析/索引/长度一致性/越界/非法配置/路径穿越）、builder 可重生成、loader 独立配置回归、selection 文件解析、`build_phase_bank_decoder` 选择与混用拒绝、真实 bank 的窗口协议与真实配置直连 dataloader | `22 passed` |
| `tests/test_robointer_contact_bank_ttt.py` | 真实 bank 像素 → `PhaseTokenBatch` → masked JEPA L1 → LoRA 3–5 步 → held-out 视频验证 → commit；以及 action-drift 超限 → rollback 且参数逐位还原 | `2 passed` |
| 全仓 | `pytest -q --ignore=tests/test_adaptation_distributed.py` | **335 passed, 5 failed, 1 skipped** |

本地 5 个失败全部已证明是 Windows 环境产物，与代码无关：

| 失败 | 根因（已实测证明） |
|---|---|
| `test_robocasa_smoke::test_minimal_scene_uses_only_explicit_texture_and_no_objects` | `str(dict)` 会转义反斜杠：`str(texture)` 在 `str(fixture)` 中不匹配，转义后才匹配（Linux 用 `/`，不受影响） |
| `test_phase_review_bundle::test_bundle_hides_source_signals_and_copies_both_views` | `json.dumps` 把 `C:\...` 转义成 `C:\\...`，测试断言未转义字符串 |
| `test_libero_config::test_prepare_libero_config_is_safe_under_concurrency` | 32 线程并发 `os.replace` 覆盖同一文件，Windows 抛 `WinError 5`（POSIX 原子重命名无此问题） |
| `test_m5_launcher::…symlink` / `test_stage1_launcher::…symlink` | `Path.symlink_to` 在 Windows 需要 `SeCreateSymbolicLinkPrivilege`（`WinError 1314`） |

另：`tests/test_adaptation_distributed.py` 本地无法收集，因为它 `import starVLA.training.metattt_deployment`，
而上游 `starVLA/` 不在本地副本中（本地只是 MetaTTT overlay）。上游存在时该用例照常运行。

### 6.1 真实像素事务证据（替身模型，非 VLA-JEPA）

下面是一次代表性运行（LoRA 初始化使用全局 RNG，故 loss 数值逐次略有不同；测试断言的是
**结构性质**——事务提交、梯度非零有限、held-out 损失改善、action 路径确实变化、rollback 后参数逐位还原——
而不是这些具体数字。可复现输出保存在 `.runtime/robointer_audit/ttt_evidence.txt`）：

```text
train videos   : rh20t_077000..077003      held-out: rh20t_077007, rh20t_077008
batch          : [4, 2, 8, 3, 64, 64]      mask: [[0.5, 1.0, 0.0] ×4]
step 1..5 loss : 1.13.. → 0.587（单调下降，5 步全部 grad_norm 非零有限）
validation     : accepted=True, phase_improvement>0, nonphase_degradation<0,
                 action_drift ≈ 1.1
action change  : max |Δaction| ≈ 1.14（证明梯度确实进入 action 路径）
rollback 变体  : max_action_drift=1e-12 → rolled_back=True，全部参数逐位还原，无 pending snapshot
```

这满足 handoff 中“loss 下降但 action 路径没有变化不算完成”的要求——只不过用的是替身模型。

### 6.2 真实 V-JEPA2 编码器前向（真权重，本机 GPU，2026-10-01 补测）

用自己的 `<LOCAL_USER_DIR>\anaconda3\envs\pytorch`（torch 2.11.0+**cu128**, CUDA 可用）
派生出 `.runtime/venv-gpu`（+ transformers 4.57.0 / timm / opencv-headless），
加载 `E:\VS Code\embodied AI\C500\weights\weights\vjepa2-vitl-fpc64-256`
（facebook/vjepa2-vitl-fpc64-256, rev `b3c1679b…`，1 243.5 MB safetensors，SHA-256 与清单一致），
把**真实 RoboInter primary+wrist 解码帧**按上游 `VLA_JEPA.forward` 的路径喂进去：

```text
device                         : NVIDIA GeForce RTX 5060 Laptop GPU (8.15 GB)
batch                          : [2, 2, 8, 3, 256, 256]   mask [[0.5, 1.0, 0.0] ×2]
bridge example video           : [2, 8, 256, 256, 3]      # [V,T,H,W,C] uint8
processor pixel_values_videos  : [1, 8, 3, 256, 256]      # 每 clip
cat 后                         : [4, 8, 3, 256, 256]      # B*V = 4 clip
get_vision_features            : [4, 1024, 1024]          # 4 steps × 256 tokens, dim 1024
tubelet_size / steps           : 2 / 4      tokens_per_step = 256 (16×16 @ patch16, crop 256)
target_temporal_steps          : 3   ==  collator 的 mask 长度 ✅
上游 reshape/permute →        : [2, 1024, 2048]  (input_states [2,768,2048] / gt [2,768,2048])
features finite / std          : True / 2.9550             # 非退化，真权重真激活
forward 2.99 s, 峰值显存 0.759 GB
```

证据文件 `.runtime/robointer_audit/vjepa2_real_forward.json`、脚本 `vjepa2_real_forward.py`。
**这证明“真实图像 → 真实 V-JEPA2 编码器 → 与 mask 完全对齐的目标时间步”这一跳在真权重下成立**，
也是首次用真实权重验证 RoboInter 数据进入模型的形状契约。

### 6.3 两个新发现（需要你决定 / 已在文档记录）

**(a) 全量 VLA-JEPA TTT 本机跑不动（决定性数据）**

权重包内 `weights/runtime/VLA-JEPA-LIBERO/real_smoke.json` 记录了服务器上先前的真实 smoke：

```text
参数总量 2 770 333 319；加载后 CUDA allocated 6.83 GB；
adapt 阶段峰值 8.65 GB；LoRA 候选 56 个、可训练参数 802 816
```

本机显卡只有 **8.15 GB（空闲 7.9 GB）**，且 `config.yaml` 要求
`attn_implementation: flash_attention_2`（Windows 上需另装 flash-attn），
另需解压 6.2 GB 的 `VLA-JEPA-LIBERO.pt` 与 4.25 GB 的 Qwen3-VL-2B。
→ **结论：真跑完整 forward + TTT 必须在 C500 上做；本机只能跑到 6.2 节的编码器级别。**
（可用内存也常年只有 0.6–1.4 GB / 共 15.6 GB，进一步排除了 CPU 回退方案。）

**(b) RoBoInter 原生 180×320 被压成 256×256 后再进 processor，两套预处理差异很大**

V-JEPA2 processor 的实际配置是 `do_resize + size.shortest_edge=292 + do_center_crop 256`，
即“把短边缩到 292 再中心裁 256”。RoBoInter 原生是 **180×320（非正方形）**：

| 输入方式 | 送入网络的像素 |
|---|---|
| 当前 `decode_size=[256,256]`：先非等比压成正方形 → 再放大到 292² → 中心裁 256² | 保留了几乎整幅（被压扁的）画面 |
| `decode_size=null`（原生 180×320）→ processor 缩到 292×519 → 中心裁 256² | 保留中段约 49% 宽度，但保持真实长宽比 |

实测同一段 contact 窗口两种方式的处理后张量：**mean abs diff = 0.7697、max = 4.3573、Pearson r = 0.2706**
（`vjepa2_processing_probe.py` / `vjepa2_processing_probe.json`）。
即两者喂给编码器的画面**显著不同**。V-JEPA2 的预训练预处理是“短边缩放 + 中心裁”，
因此**原生长宽比更贴近该 checkpoint 的分布**；当前正方形压缩是 OOD 形变。
M5/LIBERO 路径用 256 是因为 LIBERO 相机本来就是 256×256 正方形，不存在这个问题。
→ 建议在正式 Stage 1 前决定采用哪种，并写进数据卡；改法只是把该行设为 `decode_size: null`。

---

## 7. 仍未完成的部分（下一步在 C500 做）

1. **真实 VLA-JEPA 完整 forward + Qwen LoRA TTT**。§6.2 已用真权重打通到
   **V-JEPA2 编码器 + mask 对齐**；缺的是 Qwen3-VL-2B、`vj_predictor` 与
   `action_model` 那一段，因为本机 8.15 GB 显存装不下（服务器实测峰值 8.65 GB，§6.3a）。
   最小 smoke：`baseframework.from_pretrained(checkpoint)`（照
   `tests/preflight_stage1_model_load.py` 的严格路径，注意保留 runtime checkpoint 的
   逻辑 symlink 以便读到校正后的 `config.yaml`；该 `config.yaml` 里的
   `framework.qwenvl.base_vlm` / `framework.vj2_model.base_encoder` 是**服务器绝对路径**
   `/mnt/afs/liwenhao/agent/<USER>/…`，换机时必须先改成本地解压目录，且只能改副本）
   → `build_vla_jepa_ttt_runtime(model, configs/metattt_adaptation.example.yaml)`
   → 用 `configs/robointer_contact_v1.yaml` 建 loader（已本地验证）→
   `adapt_vla_jepa_condition_batches(runtime, model, related_train_batch, related_heldout_batch, action_closure=...)`。
   真实前向必须返回 `{"wm_loss": ...}`，`action_closure` 必须基于同一真实观测；
   **不要**用成功标签或 RoboInter action 构造成本梯度。
   另注：`include_patterns` 已由服务器 `real_smoke.json` 证实命中 56 个
   `qwen_vl_interface.model.model.language_model.layers.{0..27}.self_attn.{q,v}_proj`。
2. **FAISS / 嵌入检索**：本地无 FAISS，且 bank 里没有预计算 phase embedding。
3. **论文级 `Delta_select`**：需要多任务/多 seed 的六条件配对，本地无条件运行。

---

## 8. 上传前 checklist

- [x] 150 条数据、manifest、selection 可重生成且互相一致（`audit_robointer_contact_bank` 退出码 0）
- [x] `configs/robointer_contact_v1.yaml` 路径改为相对路径，Linux 可直接用
- [x] 窗口协议与文档一致（`[c-4, c+4)`，contact 帧被采样，token budget 恒为 1.5）
- [x] 新代码有测试：27 项 RoboInter 用例，全仓 **347 passed**（5 个失败已证明为 Windows 环境产物）
- [x] 代码完整性：overlay 已对齐 `E:\VS Code\embodied AI\C500\VLA-JEPA`（`cd5ab95`），
      `only_in_c500` 为空；C500 仓库自身测试在本机 `329 passed`
- [x] 真实权重前向（编码器级）：`vjepa2_real_forward.json`
- [ ] 把 7 个 RoboInter 文件提交/推送到权威 git 远端（本地不是 git 仓库，无法 commit）
- [ ] **决定 §6.3b 的预处理协议**（原生 180×320 vs 当前 256×256 压方）
- [ ] 在 C500 完成 §7.1 的完整 smoke，并在本文件/`handoff.md` 记录

---

## 9. 本次改动文件与摘要

| 文件 | 动作 | SHA-256（前 16 位） |
|---|---|---|
| `metattt/scripts/audit_robointer_contact_bank.py` | 新增 | `3D3E1ACAB16B1C81` |
| `tests/test_robointer_contact_bank.py` | 新增 | `CB7EBFE07EF12E2B` |
| `tests/test_robointer_contact_bank_ttt.py` | 新增（含真权重形状契约） | `A6B1345FBF30911D` |
| `metattt/data/multiview_opencv_decoder.py` | 修改（安全校验） | `8E72A8B85B6168A6` |
| `metattt/data/vla_jepa_loader.py` | 修改（惰性 num_frames） | `6DFBF787B2886DE8` |
| `configs/robointer_contact_v1.yaml` | 修改（窗口 + 相对路径） | `739D8AFDFA8513ED` |
| `robointer_contact_bank/README.md` | 修改（协议与审计说明） | `9FFA699BC0BAC656` |
| `docs/robointer_contact_bank_audit.md` | 新增（本文件） | — |
| 26 + 15 个 overlay 文件 | 从镜像 / C500 仓库恢复补齐（全部有备份与清单） | 见 `.runtime/robointer_audit/{overlay_backup_*,c500_sync_backup_*}/` |
| `.runtime/robointer_audit/{vjepa2_real_forward,vjepa2_processing_probe,compare_c500,sync_from_c500}.py` | 真权重前向、预处理探针、仓库比对与同步脚本 | — |
| `E:\VS Code\embodied AI\C500\weights\weights\vjepa2-vitl-fpc64-256\` | 解压（1.24 GB，仅编码器+processor） | SHA-256 与官方清单一致 |
