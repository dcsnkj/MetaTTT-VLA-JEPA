# MetaTTT × Online TTT 框架设计
## 以 T³VF 为底座的"阶段性选择 TTT"与 proposal 三阶段落地

日期：2026-10-08（Asia/Shanghai）
性质：**框架设计文档**。撰写时未运行任何新实验，未修改 T3VF / MetaTTT / VLA-JEPA 任何代码或结果。
依据：`MetaTTT_Research_Proposal.pdf`（2026-09）、T³VF 论文（arXiv:2605.08215）+ 其 `paper_protocol.py` / `paper_policy.py`、
`MetaTTT/docs/framework_design.md`、`VLA-JEPA/docs/contact4s_full_eval_20261005/PROTOCOL.json`、
`VLA-JEPA/experiments/stage1_next_20261007_01a11450/results/original_paired_04_final.json`（23,680 回合最终结果）。

---

## 0. 一句话设计

> **T³VF 已经解决了"在线怎么写"（预测-实现配对 + 自适应门控），但它把"写什么、何时写"交给了一个纯统计量。
> MetaTTT 的接入点就是把那个统计门升级成语义门：(D_t, M_t, L_t, B_t) 中的 D_t 与"何时"维度，落在阶段语义上。**

T³VF 的 `σ²_t ≤ Quantile_ρ(V_t)` 是**步骤级、无语义、单标量**的门；MetaTTT 要做的是**阶段级、有语义、多维度**的门。

---

## 1. T³VF 机制精读（设计必须贴合这些真实接口）

| 项 | 实测/代码值 | 出处 |
|---|---|---|
| 监督信号 | 预测-实现配对 `(ô_{t+n}, o_{t+n})`，`L_TTT = (1/B)Σ L_img` | 论文式 (4) |
| 更新目标参数 | **仅 learnable query tokens `q`**，其余全冻结 | 论文 §3.2 脚注 3 |
| 触发方式 | 累积进 buffer `B`，`|B|` 满 B 就**一步**更新，与执行并行 | 论文 §3.2 |
| 门控代理量 | K 次动作采样的方差 `σ²_t`（式 5） | 论文 §3.3 |
| 门控规则 | `σ²_t ≤ Quantile_ρ(V_t)`；**无论是否更新，σ²_t 都进 buffer** | 论文 Fig.2 |
| 论文运行配置 | `B=4`、`ρ=0.3`、recent-10 方差窗口、**warmup 期不更新** | `T3VF/README.md` |
| 消融配置 | `lr=1e-4`、`gap=4`、`batch_size=2` | `OOD_FIX.md` |
| 实现锚点 | `PaperTTTBuffer.register_prediction(step, variance, payload)`；`warming = len(window) < window_size` | `T3VF/paper_protocol.py` |

**三个可以直接利用的性质**

1. **它已经是 online TTT**：episode 内更新、无需外部经验库、无需额外模块。proposal 里的"D_t / B_t"天然存在，只是被写死成了"当前 episode 的全部合格对"。
2. **它的门控是纯统计的**：只管"这一步的误差能不能归因到视觉通路"，**完全不问这一步处在任务的哪个阶段**。
3. **它的更新是全局累积的**：buffer 跨阶段混合，一个 batch 里可能同时装进 `approach` 和 `manipulate` 的 pair。

**三个必须承认的局限**（也是 MetaTTT 的机会）

- 门控不区分语义：接触阶段与接近阶段的预测误差性质完全不同，但用同一个分位数阈值的相对排序处理。
- 无跨 episode 经验：`V_t` 在 episode 内重置，不积累"哪类经验真的有用"。
- 无失败诊断：门是**逐步骤的即时判决**，没有"本 episode 在哪个阶段反复失败"这一层。

---

## 2. 设计 A：MetaTTT-on-T³VF —— 阶段性选择 TTT

### 2.1 核心公式

把 T³VF 的门控标量决策

```
g_t = 1[ t ≥ warmup ] · 1[ σ²_t ≤ Quantile_ρ(V_t) ]        （现状）
```

升级为**联合门**：

```
g_t = 1[ σ²_t ≤ Quantile_ρ(V_t) ]          统计门（保留，作为必要条件）
    · 1[ phase_t ∈ P_write ]               阶段门（新增，MetaTTT 主贡献）
    · m_t                                  价值权重（∈[0,1]，软门；硬门时取 {0,1}）
```

然后 batch 内的损失从等权变成加权：

```
L_TTT = ( Σ_{(t) ∈ B} g_t · L_img(ô_{t+n}, o_{t+n}) ) / ( Σ g_t )
```

**关键约束：`phase_t` 必须是因果在线估计的。** 现有的 `robointer_contact_phase_bank_v6` 与
`LIBERO_PHASE_ANNOTATION_PROTOCOL.md` 的阶段标签用了 `v_obj`（物体速度）、几何最近邻等**含未来信息**的量，
只能当 **oracle 上界**，不能进部署路径。这条边界必须在代码里物理隔离（两个函数、两个文件，oracle 估计器不允许被部署入口 import）。

### 2.2 在线阶段估计器（两级，必须分开登记）

**L0（可部署，仅用策略自身可得观测量）**

| 观测量 | 可得性 | 阶段判别用途 |
|---|---|---|
| 动作幅值 `‖a_t‖` | 直接 | 大位移 → `approach` / `manipulate` |
| 动作方差 `σ²_t` | T³VF 已算 | 骤降 → 接触建立；持续高 → 精细操作 |
| 夹爪两位 `g`、`Δg` | 状态向量 `[1,1,8]` 含两个夹爪位 | 闭合事件 → `engage`；张开事件 → `release` |
| 图像残差 `‖ô_{t+n} − o_{t+n}‖` | T³VF 更新前即可得 | 大残差 → 分布漂移或阶段切换 |
| 视觉变化率（V-JEPA2 相邻帧 latent 距离） | 低开销 | 变化率骤降 → `post_condition` |

L0 状态机（滞回 + 最少持续窗口，与现有协议保持一致风格）：

```
approach      : ‖a‖ 高, σ² 中等, Δg≈0
pre_contact   : ‖a‖ 下降, σ² 下降
contact/engage: 检测到闭合事件 Δg<0 或在 σ² 局部极小后出现
manipulate    : 闭合保持 + ‖a‖ 回升且 σ² 高
release       : Δg>0
post_condition: 闭合保持 + 视觉变化率持续低
unknown       : 以上均不满足（默认保守）
```

**L1（oracle，仅诊断用途）**：离线标注的 `pre_contact / contact / engage / manipulate / release / post_condition`，
以及可选的特权物体位姿 `d_eef`、`v_obj`。**只用于计算 stage-gate 的上界，绝不进入 rollout 路径。**

### 2.3 写入阶段集合 `P_write` 的三档（预登记，不事后挑）

| 档位 | `P_write` | 假设 |
|---|---|---|
| `S-contact` | `{contact, engage}` | 只有建立约束的瞬间值得写 |
| `S-manip` | `{pre_contact, contact, engage, manipulate}` | 接触相关阶段整体值得写（**主候选**） |
| `S-all` | 全部阶段 | 退化为 T³VF 现状（对照基线） |
| `S-anti` | `{approach, post_condition}` | **预注册反向对照**，用于检测"阶段门只是改变了更新频率" |

`S-anti` 是关键：如果它和 `S-manip` 打平，说明阶段门的收益只是"少更新"，不是"在正确的阶段更新"。

---

## 3. 设计 B：Online TTT 下按 proposal 的完整框架

### 3.1 决策时机的选择

proposal 的闭环 `Rollout → Diagnosis → Adaptation Decision → Fast-Weight Update → New Rollout` 在 online 设定下有两种落法：

| 方案 | 触发点 | 延迟 | 适合 |
|---|---|---|---|
| **P-step（在线）** | 每个 policy step 都评估 `g_t` | 零（与执行并行，T³VF 现有形态） | D_t / L_t / B_t 的**细粒度**决策 |
| **P-episode-boundary（离线诊断）** | 每个 episode 结束 | 一个 episode | M_t 的**粗粒度**切换（换模块、换目标） |

**推荐组合**：`D_t, B_t` 走 P-step（复用 T³VF 的 buffer 机制），`M_t, L_t` 走 P-episode-boundary（下一 episode 生效）。
理由：M/L 的切换会改变优化器与梯度路径，若在 episode 中途切换，会污染当前 episode 的动作流，且难以做配对归因。

### 3.2 动作空间具体化（对齐 T³VF 的可改接口）

| proposal 维度 | T³VF 现状 | MetaTTT 扩展后的取值 |
|---|---|---|
| `D_t` 学什么 | 当前 episode 全部合格 pair | ① 当前 episode 的阶段过滤 pair；② 当前 episode 的最近-k pair；③ 从 episode 级经验栈检索的外部 pair（跨 episode） |
| `M_t` 改哪里 | 仅 `q` | ① `q`；② `q` + action-head 侧新增 LoRA；③ **none（拒绝更新）** |
| `L_t` 用什么目标 | 仅 `L_img` | ① `L_img`；② `L_img + λ·L_act`（chunk 一致性）；③ `L_img` + 阶段一致性对比项 |
| `B_t` 学多少 | 满 B 一步，固定 lr | ① 批大小 {2,4,8}；② 步数 {0,1,2,4}；③ lr {0, 1e-5, 1e-4} |

**必须锁死的量**：`gap n=4`、`K`（方差采样数）、`Quantile_ρ` 的 ρ。它们定义"统计门"本身，
一旦随 MetaTTT 一起变，就无法区分"语义选择有效"与"只是把门调松了"。

### 3.3 三阶段落地（严格对齐 proposal 的 go/no-go）

**Stage I — Selective / Phase-stage TTT（1 周，最高优先）**

不训任何 controller，只替换"选择规则"：

| 条件 | 选择规则 |
|---|---|
| No-TTT | `ttt_enabled=False` |
| All-TTT | T³VF 原始（`S-all`，阶段门全开） |
| Random-k | 在合格对里随机取 k 个更新 |
| **Stage-oracle-k** | 用 L1 oracle 阶段过滤（**上界**） |
| **Stage-L0-k（本方案的 D_t）** | L0 在线阶段估计 |
| Anti-stage-k | `S-anti` 反向阶段 |
| Wrong-stage-k | 预注册的错误阶段（对齐 M5 条件设计） |
| Same-count-random | **精确匹配更新次数**的随机抽样 |

**判据（预登记）**
- 主指标：`Δselect = SR_{stage-L0} − SR_{all}`，episode 级配对差 + 保守配对区间 + 精确 McNemar。
- **必须报 matched-update 对照**：`Stage-L0` vs `Same-count-random`。若只有前者赢，才叫"选择对了"；若两者打平，只能说"少更新"。
- 效率指标（proposal 式 11/12）：`E_frame = ΔSR / #adaptation frames`、`E_update = ΔSR / #gradient updates`、`E_compute`。
- 负迁移：在 LIBERO（ID）上的成功率不得下降超过预登记阈值。

**Stage II — Failure-aware selection（1–2 周，Stage I 达标后）**

- 诊断输出 `z_t ∈ {appearance, viewpoint, background, dynamics, skill, task, noise/other}`（proposal 式 8），
  与 LIBERO-Plus 的 7 个扰动类别对齐，但不直接等价（要用混淆矩阵报告）。
- 输入：instruction + 失败 rollout 视频 + WAM/VF 预测的未来 + 实际未来 + 候选经验的缩略图/元数据。
- 输出：`P_write` 的阶段集合 + Top-k 经验排序（跨 episode 经验栈）。
- **诊断成本必须报告端到端**（proposal Risk 3）：调用次数、token 成本、相对 TTT 节省的 FLOPs。
- 对照：random / 图像嵌入相似度 / 指令相似度 / 直接 VLM 打分（无诊断）/ oracle。

**Stage III — General self-modification（条件性）**

只在 Stage I/II 有明确 oracle headroom 时才展开。**按维度逐个加，不许一次性放 `(D,M,L,B)` 四轴**：
`D only` → `+ 更新/不更新决策` → `+ M` → `+ L` → `+ B`。每加一轴都要有独立的 oracle 上界估计。

### 3.4 预登记的停止线（写死，不许事后改）

1. **Stage I 主判据不达标** → 若 `Δselect` 的保守配对区间在 4,920 回合规模上仍跨 0，按 proposal Risk 1 转 `M/L` 维度，不硬讲 agentic 故事。
2. **`stage-L0` 与 `same-count-random` 打平** → 结论降级为"高效选择性 TTT"，不是"阶段语义选择有效"。
3. **`S-anti` 与 `S-manip` 打平** → 阶段门的语义假设被否。
4. **LIBERO（ID）负迁移超阈值** → 立即停，报告负迁移，不做参数搜索救结果。
5. **诊断成本 > 节省的适配成本** → 按 Risk 3 降级为零样本/稀疏调用，或放弃 meta-agent。

---

## 4. 相对现有 Stage-1 结果，本设计必须修掉的三件事

| 现有问题 | 证据 | 本设计怎么修 |
|---|---|---|
| **H1 目标里没有"接触"** | `cumulative_context.py`：`if set(result) != {'wm_loss'}: raise`；`action_supervision_used=False`；19 个 phase token 掩码全 1 | `L_t` 轴上引入阶段加权 / 动作一致性；T³VF 的 `L_img` 本身就在**视觉通路上**，比 WM-latent 更接近接触语义 |
| **H2 干预强度 ≈ 0** | ΔL 0.026%；drift 正则 4.17e-11 vs loss 1.90；总梯度范数 0.00604 | online 更新是**每 episode 多步**且作用在 `q` 上；必须报告 `‖Δq‖`、每 episode 更新次数、动作漂移的**分布**而非均值 |
| **对照组污染** | irrelated1 `[0,40)` 19/100 含接触帧；irrelated2 `[N-40,N)` 79/100 含接触帧且 5 条与 related 重叠 | online 设定下 `D_t` 由阶段门定义，天然可控；仍须报告**每个被写入 pair 的阶段分布**，作为可核验的污染检查 |

**这一条最重要**：现在的 23,680 回合实验结果**不能**用来支持"经验选择无效"的结论，只能说明
"在 WM-latent 单目标 + 三个污染/强度不足的条件下没测到"。online 版本是第一次把这些约束拆开的机会。

---

## 5. 代码落点（具体到文件）

**T³VF 侧改动（最小侵入）**

```
T3VF/paper_protocol.py
  PaperTTTSpec        += phase_write_set, phase_weight_mode, matched_update_count
  PaperTTTBuffer.register_prediction(step, variance, payload)
                      += phase_estimate, phase_confidence
                      → 返回体增加 {'phase':..., 'phase_eligible':...}
  # 注意：统计门（quantile/warmup/window）保持逐位不变，便于 old-vs-new 对照

T3VF/paper_policy.py
  _sample_actions_with_variance(...) 之后插入 phase_estimator.update(...)
  新增 g_t 合成与 weighted batch 组装
  新增 ledger 写入（每步一条）
```

**新增 MetaTTT 侧（独立目录，不改 T³VF 主体）**

```
metattt_online/
  gate.py          联合门 g_t = statistical × phase × value
  phase_l0.py      L0 因果在线阶段估计器（部署路径）
  phase_l1.py      L1 oracle 阶段（仅诊断，禁止被部署入口 import）
  meta_policy.py   u_t = (D_t, M_t, L_t, B_t) 的决策与冻结规则
  diagnosis.py     Stage II 的 VLM 诊断接口（结构化输出）
  ledger.py        可复现账本：每步决策全字段落盘
  conditions.py    M5 式条件锁（matched update count / matched token mass）
```

复用 MetaTTT 已有事务语义：`metattt/adaptation/engine.py`（`AdaptationOutcome` 的 commit/rollback）、
`metattt/adaptation/state.py`（`snapshot/commit/rollback/reset_episode`）。

**账本字段（缺一不可，否则不可复现）**

```
episode_id, suite, task, init_state_index, action_seed, policy_step,
phase_estimate, phase_confidence, phase_source(L0/L1),
sigma2_t, quantile_threshold, window_size, statistical_eligible,
phase_eligible, g_t, wrote_pair(是/否),
batch_size_at_flush, update_steps, lr, ||Δq||, update_count_in_episode,
pred_residual, action_norm, action_variance, gripper_state,
success, episode_length
```

---

## 6. 实验矩阵（建议的最小可交付）

| 格子 | 条件 | 目的 |
|---|---|---|
| 1 | No-TTT | 下界 |
| 2 | All-TTT（T³VF 原版，逐位复现） | **必须逐位复现**，否则后续差异不可归因 |
| 3 | Stage-oracle | 上界 |
| 4 | Stage-L0（`S-manip`） | 本方案 |
| 5 | Stage-L0（`S-contact`） | 阶段集合敏感性 |
| 6 | Same-count-random | **matched-update 对照** |
| 7 | Anti-stage（`S-anti`） | 语义假设反证 |
| 8 | Wrong-stage（预注册错误阶段） | 对齐 M5 |

规模：LIBERO-Plus Object+Spatial 4,920 回合/条件 × 8 = 39,360；
若先做 pilot，取每个 suite 的前 275 = 550 回合/条件 × 8 = 4,400。
评测口径沿用现有冻结矩阵与 `paired_initial_states_and_action_seeds`，这样新旧结果可直接合并分析。

---

## 7. 风险登记（对齐 proposal §6）

| 风险 | 触发信号 | 预案 |
|---|---|---|
| R1：T³VF 对不相关 pair 不敏感，阶段门无收益 | `Δselect` 区间跨 0 | 转 `M/L` 维度；不强行 agentic 叙事 |
| R2：收益只是"少更新" | `same-count-random` 打平 | 降级为"高效选择性 TTT"，报效率指标 |
| R3：L0 阶段估计不准 | L0 与 L1 的混淆矩阵太差 | 先只做 `S-contact`（闭合事件可靠）；或退化为软权重 |
| R4：诊断成本吃掉收益 | 端到端成本 > 节省 | 稀疏调用 + 缓存经验描述子 |
| R5：与 RTTP 重叠 | 审稿质疑 | 主张落在"学习决策本身"（D/M/L/B），不是生成 critique |
| R6：episode 中途切 M/L 污染动作流 | 配对归因失败 | M/L 只在 episode 边界生效（见 §3.1） |
| R7：阶段门引入隐式未来信息 | 复现不出 / 真机掉点 | L0 估计器物理隔离，禁止 import L1；真机前用仅机器人状态的 L0 复测 |

---

## 8. 与现有资产的衔接关系

- `robointer_contact_phase_bank_v6`：不直接用于 online 写入（含未来信息），**降级为 Stage-oracle 上界与阶段判别器的离线校准集**。
- `docs/framework_design.md` §5 的阶段集合（`approach / pre_contact / contact / engage / manipulate / release / post_condition`）与本设计完全对齐，可直接复用。
- `docs/framework_design.md` §12 的事务语义（snapshot/commit/rollback、cooldown、episode 边界 reset）**必须保留**：
  online TTT 若在 episode 中途 commit，更新前已生成的 action chunk 必须立刻丢弃。
- M5 条件锁（checkpoint / seed / 触发步 / 排序后的检索集 / token 预算）是现成的预登记模板，**直接搬到 T3VF 的 gate 消融上**。
- VLA-JEPA Stage-1 的 23,680 回合结果作为**离线对照的历史证据**保留，不删除、不重跑、不与 online 结果混算。

---

## 9. 一页总结

```
T³VF 给的：  在线怎么写（预测-实现配对 + 方差自适应门）
              缺：写哪一段、什么时候写、写多少、用哪个目标

MetaTTT 补的：g_t = 统计门 × 阶段门 × 价值权重
              即 D_t（阶段过滤/检索）、B_t（批/步/lr）走 P-step
                 M_t、L_t 走 episode 边界

第一刀：      用 L0 因果阶段估计替换"均匀累积"，做 matched-update 对照
第一判据：    Δselect = SR_stage-L0 − SR_all，episode 级配对，跨 0 就停

必须同时修的：H1 目标里没有接触 / H2 干预强度≈0 / 对照组污染
不修的后果：  在 online 底座上重演一次同样的空结果
```
