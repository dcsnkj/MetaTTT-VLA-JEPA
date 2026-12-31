# MetaTTT Framework Design

> Failure-Conditioned Phase-Token Test-Time Training from Cross-Embodiment Video Memory

- 文档状态：研究与实现设计稿
- 最后更新：2026-09-06
- 推荐主干：[VLA-JEPA](https://github.com/ginwind/VLA-JEPA)
- 推荐 TTT 控制实现参考：[WorldAgen](https://github.com/mll-lab-nu/WorldAgen)

## 1. 设计摘要

MetaTTT 是一个面向机器人操作失败恢复的测试时训练框架。系统在检测到机器人某一操作阶段表现较差后，不使用整个视频资料库、完整检索视频或所有历史轨迹进行训练，而是执行两级经验选择：

1. 从跨具身视频资料库中检索与当前任务、物体、动作和失败状态相关的视频。
2. 在每个检索视频内部，仅选择与失败阶段相匹配的时空 token 参与测试时训练。

例如，当机器人抓取杯子时被判断为 `contact` 阶段表现较差，MetaTTT 将检索“手接触杯子、建立稳定抓取”等相关人类视频，但只使用每个视频中 `contact` 阶段对应的 latent tokens 构造自监督世界预测损失。`approach`、`transport`、`release` 等不相关阶段不产生梯度。

框架的核心不是一般的视频检索，也不是一般的阶段均衡采样，而是以下机制的组合：

> 失败条件化的视频检索 + 视频内部阶段 token 选择 + 跨具身视频自监督损失 + 对共享策略表征的安全测试时参数写入。

## 2. 研究问题

MetaTTT 研究以下问题：

> 当 VLA 策略在部署中暴露出局部阶段缺陷时，能否从人类视频资料库中提取与该失败阶段对应的视觉动态知识，并通过少量、自监督、可回滚的参数更新提高策略表现？

需要验证的核心假设包括：

- 局部失败通常只与操作过程中的少数关键阶段相关。
- 使用完整视频进行 TTT 会引入与当前失败无关的梯度，并稀释关键阶段信号。
- 与机器人失败阶段匹配的人类视频 token 能提供有用的跨具身状态转移先验。
- 阶段匹配比单纯的视频语义相似度更重要。
- 更新共享策略表征的少量 LoRA 参数，比更新全模型或只更新 world predictor 更稳定。

## 3. 范围与非目标

### 3.1 当前范围

- 操作任务：抓取、放置、开关、推动、插入等桌面和厨房操作。
- 经验来源：人类第一视角视频、第三视角演示视频、机器人历史视频。
- 核心阶段：`approach`、`pre-contact`、`contact`、`grasp/engage`、`manipulate/transport`、`release`、`post-condition`。
- 适应方式：短时、局部、参数高效、带回滚的测试时训练。
- 第一版主模型：VLA-JEPA。
- 第一版基准：LIBERO；主要 contact 基准：RoboCasa。

### 3.2 当前非目标

- 不从零训练大型 VLA 或视频生成模型。
- 不在测试时更新全部模型参数。
- 不把视频生成质量作为主要研究目标。
- 不依赖人类视频中的机器人 action 标注。
- 不将检索到的视频直接拼接为一个连续视频。
- 不宣称“阶段感知采样”本身是创新。

## 4. 总体架构

```mermaid
flowchart LR
    A[机器人在线执行] --> B[状态与失败监测]
    B --> C{是否需要适应}
    C -- 否 --> A
    C -- 是 --> D[失败阶段诊断]
    D --> E[构造检索查询]
    E --> F[视频级 Top-K 检索]
    F --> G[视频内阶段定位]
    G --> H[阶段片段解码]
    H --> I[V-JEPA2 token 化]
    I --> J[阶段 token mask]
    J --> K[自监督 masked world loss]
    K --> L[更新共享 LoRA]
    L --> M[安全验证]
    M --> N{接受更新}
    N -- 是 --> A
    N -- 否 --> O[参数回滚]
    O --> A

    P[(跨具身视频资料库)] --> F
    Q[(阶段元数据与 FAISS 索引)] --> F
```

系统由七个主要模块构成：

1. 在线状态与失败监测器。
2. 失败阶段诊断器。
3. 分层经验检索器。
4. 视频阶段定位与 token 选择器。
5. 视频自监督 world-model loss。
6. 参数高效测试时训练器。
7. 更新验证与回滚控制器。

## 5. 操作阶段定义

第一版采用统一但可扩展的阶段集合：

| 阶段 | 语义 | 可观测线索 |
|---|---|---|
| `approach` | 末端执行器向目标靠近 | 手/夹爪与物体距离下降 |
| `pre_contact` | 即将接触、姿态对准 | 距离很小但尚未稳定接触 |
| `contact` | 首次接触及接触建立 | 接触事件、遮挡、物体微动 |
| `engage` | 闭合夹爪或建立稳定约束 | 手指/夹爪闭合、接触持续 |
| `manipulate` | 提起、推、旋转、插入或运输 | 物体随执行器产生目标运动 |
| `release` | 解除约束、放开物体 | 夹爪打开、手物分离 |
| `post_condition` | 验证最终状态 | 物体位姿或任务状态满足条件 |

不同任务可以使用阶段子集。例如开抽屉可使用 `approach → contact → engage → manipulate → release`；按钮按压可以省略独立的 `engage` 阶段。

### 5.1 contact 的定义

`contact` 不应只表示单个首次碰撞时刻，而应表示一个短区间：

```text
contact_start = 首次有效手/夹爪—目标物接触
contact_end   = 稳定抓取建立，或执行器开始带动物体运动
```

边界状态机必须让“首次有效目标接触”优先于同一 physics step 内的物体
运动或稳定抓取判断：新接触出现的当步至少标记为一个 `contact` step，随后才允许
转入 `engage` 或 `manipulate`。contact event 仍可因当步物体运动而关闭为半开区间
`[t,t+1)`。这条优先级防止 LIBERO 中首次接触与物体运动同时出现时跳过所有
contact token。

对于边界模糊的视频，使用阶段置信度和 soft mask，而不是强制将每一帧硬分类。

## 6. 失败检测与阶段诊断

### 6.1 阶段风险分数

对每个阶段 (p) 维护风险分数：

\[
R_p =
\alpha E_p^{world}
+ \beta U_p^{action}
+ \gamma V_p^{state}
+ \delta F_p^{semantic}
\]

其中：

- (E_p^{world})：世界预测误差或 observation consistency error。
- (U_p^{action})：action entropy、候选动作方差或 flow uncertainty。
- (V_p^{state})：物体/接触状态约束违反程度。
- (F_p^{semantic})：VLM 或任务检查器给出的语义失败概率。

失败阶段为：

\[
p_t^* = \arg\max_p R_p
\]

只有当最高风险超过阈值且检测置信度足够时才触发 TTT：

\[
\max_p R_p > \tau_{risk},
\qquad
C(p_t^*) > \tau_{phase}
\]

### 6.2 第一版实现

- LIBERO/RoboCasa：优先使用模拟器状态、contact event 和任务谓词构造 oracle 诊断。
- 真实视频：使用 EgoLoc 输出 contact/separation 时间，再结合手物检测和 VLM 验证。
- 在线触发器：借鉴 DreamAvoid 的短历史窗口 trigger，但输出“各阶段失败概率”，而不只是二分类 critical/non-critical。

截至 2026-09-05，第一版七阶段 simulator oracle、置信度/no-op 门控和
diagnosis-to-retrieval bridge 已实现。bridge 只接受获准诊断，并强制
`retrieval_phases == (phase_name,)`；低置信度诊断不会退化为 full-video 或
all-bank 更新。真实 LIBERO task 0/init state 0 已验证
`approach -> pre_contact -> contact`，详细证据见
`docs/m4_real_libero_validation.md`。

LIBERO 目标解析从 BDDL `goal_state` 读取当前谓词的被操作主体，而不是依赖
指令字符串或对象注册顺序。`on/in` 等关系谓词选择第一个参数；`open/close/turnon`
等一元谓词若指向 region，则映射回 region 所属 fixture。多目标任务若未给出
`active_goal_index` 必须拒绝执行，禁止静默选择第一个子目标；显式
`target_override` 只作为经过验证的逃生口。

对于 `open/close/turnon/turnoff`，目标实体还不够：必须把 goal region 或唯一
fixture joint 映射到 MuJoCo joint body，并且 contact/grasp 只检查该动态 body 的
collision geoms。普通铰链或按钮可固定使用初始化时离夹爪最近的目标 joint geom；
对开抽屉的 slide joint，最近几何可能只是把手安装柱，因此应先沿可用关节行程推导
打开方向，再在最前方 2.5 cm 带内选择“横向细长、沿拉动方向较薄”的碰撞盒作为
把手。位置目标一旦选定便固定，避免在线最近点在多个几何之间跳变。这样“开中层
抽屉”不会因碰到柜体底座、顶层或其他抽屉而误报 contact，也不会错误瞄准安装柱。

### 6.3 不确定诊断

若阶段分布为 (P(p\mid h_t))，而不是单一阶段，可采用：

- 高置信度：仅选最高概率阶段。
- 中等置信度：选择相邻两个阶段，并按概率加权 loss。
- 低置信度：不更新参数，继续收集观测或执行安全恢复动作。

## 7. 两级经验选择

### 7.1 视频级选择

给定当前失败上下文查询：

\[
q_t = (o_{t-k:t}, l, object, action, p_t^*, failure\_type)
\]

从资料库 \(\mathcal M\) 中检索 Top-K 视频：

\[
\mathcal V_t =
\operatorname{TopK}_{v\in\mathcal M}
S(q_t,v)
\]

综合相似度定义为：

\[
S(q_t,v)=
\lambda_v S_{visual}
+\lambda_s S_{semantic}
+\lambda_o S_{object}
+\lambda_a S_{action}
+\lambda_p S_{phase}
-\lambda_d P_{domain}
\]

推荐实现：

- `S_visual`：V-JEPA2 clip embedding cosine similarity。
- `S_semantic`：EgoVLPv2/LaViLa 的视频—文本相似度。
- `S_object`：杯子、把手、抽屉等目标匹配。
- `S_action`：抓、按、推、旋转等动作/affordance 匹配。
- `S_phase`：候选视频是否具有可靠的目标阶段。
- `P_domain`：严重视角、场景或运动模式不匹配惩罚。

### 7.2 视频内 token 选择

每个检索视频 (v) 都有阶段区间：

\[
B_v^{p} = [s_v^p,e_v^p]
\]

失败阶段 token 集合为：

\[
\mathcal T_t=
\{z_{v,\tau,j}\mid
v\in\mathcal V_t,
\tau\in B_v^{p_t^*}\}
\]

其中：

- \(\tau\) 是 temporal tubelet index。
- \(j\) 是 spatial token index。
- 非目标阶段 token 可以作为上下文输入，但不进入 loss。

### 7.3 为什么不直接使用完整视频

完整视频会带来三个问题：

1. 目标阶段通常只占视频很小一部分，梯度会被其他阶段稀释。
2. `approach` 或 `transport` 的视觉动态可能与 `contact` 的局部修正方向冲突。
3. 不同视频长度不同，全视频平均会让长视频拥有更大隐式权重。

### 7.4 为什么仍要保留上下文

只裁剪 contact 的孤立帧会失去因果上下文。推荐使用：

```text
[pre-contact context] [contact target] [short post-contact validation]
        input only       input + loss           optional
```

例如原视频 contact 位于第 40–55 帧，可读取第 32–60 帧，但只让第 40–55 帧对应的目标 token 产生梯度。

## 8. 视频资料库与索引

### 8.1 资料库记录格式

每个阶段片段至少保存：

```yaml
video_id: string
video_path: string
source: ego4d | epic | egoexo4d | robot_history | custom
viewpoint: ego | third_person | wrist
instruction: string
object_labels: [cup]
action_labels: [reach, contact, grasp]
phase_name: contact
phase_start_frame: 40
phase_end_frame: 55
phase_confidence: 0.91
fps: 30
visual_embedding_id: string
semantic_embedding_id: string
quality_score: 0.87
license_tag: string
```

### 8.2 索引粒度

同时维护两种索引：

- 视频级索引：用于粗检索和多样性控制。
- 阶段片段级索引：用于精确检索 contact、release 等局部状态变化。

检索流程应先选视频，再在每个视频内选择阶段，保持方法定义中的两级结构。工程上可以使用阶段片段索引加速，但仍需保留 `video_id` 和视频级去重约束。

### 8.3 多样性约束

Top-K 不应全部来自同一视频、同一场景或同一主体。可使用 MMR 或分组采样控制：

- 每个原始视频最多一个阶段片段。
- 保留不同杯型、抓取方向和视角。
- 排除低清晰度、严重遮挡和边界置信度低的视频。

当前真实数据链路 smoke 已直接读取三条 LIBERO 编号 PNG capture，以 8 帧上下文
窗口和人工审阅 phase mask 编码 10 个 V-JEPA2 ViT-L 阶段向量：`approach=3`、
`pre_contact=3`、`contact=3`、`engage=1`，维度 1024。spatial contact 查询排除
自身视频后，返回 goal/object 两个不同视频且都只选择 `contact` span；goal 窗口
只标记 32-34 帧并产生 future tubelet mask `[0,0.5,1]`，object 窗口只标记第
46 帧并产生 `[0,0.5,0]`，其余帧只作为上下文。完整复现和
限制见 `docs/m3_real_phase_bank_validation.md`。该小库的 self-query/同阶段覆盖率
只证明真实编码、缓存、索引和 mask 数据流，不证明语义检索泛化或策略收益。

## 9. 阶段定位

### 9.1 仿真阶段边界

在 LIBERO/RoboCasa 中利用：

- gripper—object contact pair。
- 夹爪开合状态。
- 物体速度和位姿变化。
- 任务成功谓词。

这些信号可生成高质量 oracle 阶段标签，用于首先验证“阶段 token 是否有效”。

真实 LIBERO API 已确认可以提供末端/目标距离、目标物速度、目标接触、夹爪状态、
稳定抓取和任务成功谓词。当前实测首次接触为 step 37，contact event 为
`[37,38)`/`object_motion`。这只证明 simulator/API/边界数据流可运行，不等价于
learned-policy success，也不能替代 correct/full/wrong-phase 的 matched-token
实验。

跨任务验证进一步覆盖 `libero_spatial`、`libero_object` 和 `libero_goal`：
目标分别从真实 BDDL 自动解析为 `akita_black_bowl_1`、`alphabet_soup_1` 和
`akita_black_bowl_1`，首次 contact 分别发生在 step 37、46 和 32。对真实
LIBERO 注册表/BDDL 的静态审计覆盖 130 个 task registration；111 个单目标任务
直接解析，19 个多目标任务被正确门控为需要 active subgoal，零解析错误。
fixture joint/body/contact-geometry 映射已在真实环境覆盖中层柜抽屉、炉灶按钮和
微波炉门：分别解析到 1 个 joint、对应动态 body 和 9/18/4 个 collision geoms，
并可解析目标位置、部件速度、接触、grasp 与任务谓词。普通物体路径回归仍通过。
几何探针进一步确认最近的 `g30` 是安装柱、横向细长的 `g29` 才是可夹持把手；
通用 resolver 已在真实 shape/joint 数组可用时选择 `g29`。带
`settle -> pregrasp -> align -> advance -> close -> pull` 和有界重抓的独立状态机在真实
`libero_goal/0` 中让两侧手指接触 `g29`，oracle 经过
`contact -> engage -> manipulate -> post_condition`，一次重抓后在 step 163 建立
两侧 finger-pad stable grasp，并把 slide qpos 从 `0` 拉到 `-0.14298 m`；step 216
真实 task predicate/reward/done 为 `true/1/true`。这是完整的 simulator task
trajectory，但控制器使用 privileged geometry/contact/qpos，仍不能写成 learned-policy
success 或 MetaTTT 收益。

三条轨迹的转移邻域现有一份初步人工视觉审阅集。评测必须逐 episode 调用阶段
指标，不能把 episode 拼接后制造不存在的跨 episode 边界。在 25 个审阅帧、边界
容差 1 step 下，oracle 的 frame accuracy 为 `0.88`、macro IoU 为 `0.8304`、
macro F1 为 `0.8961`、transition-aware boundary F1 为 `0.9231`。其中
`libero_object/0` 的视觉 `approach -> pre_contact` 边界约在 step 43，而距离阈值
oracle 在 step 34 就进入 `pre_contact`；该差异被保留，说明后续需要校准
pre-contact 距离/几何判据。

这份标注只用于工程审计。标注者在审阅前知道 oracle trace，且尚未由独立人工
复核，因此不能写成 blinded 或 independent human ground truth，也不能据此声称
自动定位达到论文要求。tracked fixture、capture 哈希与运行方式见
`tests/fixtures/m4_libero_manual_boundary_audit_v1.json` 和
`docs/m4_real_libero_validation.md`。

### 9.2 人类视频阶段边界

推荐流水线：

1. EgoLoc 提取 hand-object contact 和 separation timestamp。
2. 手/物体检测器提供空间关联。
3. VLM 验证接触的目标物和任务语义。
4. 通过短时平滑去除单帧误检。
5. 输出阶段区间及置信度。

### 9.3 帧 mask 到 tubelet mask

V-JEPA2 会进行视频采样、缩放和 tubelet tokenization。必须记录原始帧到模型输入帧的映射：

```text
original frame
    -> decoded clip-relative frame
    -> processor-sampled frame
    -> temporal tubelet
```

对于边界 tubelet，建议使用重叠比例作为权重：

\[
m_\tau =
\frac{|Tubelet_\tau \cap B_v^{p^*}|}
{|Tubelet_\tau|}
\]

## 10. 模型设计

### 10.1 推荐主干

VLA-JEPA 的主要组件为：

- Qwen-VL：处理机器人观测、语言和 action token 表征。
- V-JEPA2 encoder：生成视频 target latent，保持冻结。
- VJ predictor：根据上下文和 action-related tokens 预测未来 latent。
- action expert/head：输出机器人 action。

人类视频 batch 不需要真实机器人 action，因此适合作为跨具身自监督经验。

### 10.2 梯度路径

正式 TTT 的梯度路径应为：

```text
masked world loss
    -> fixed/slow world predictor
    -> action-related hidden tokens
    -> shared Qwen/VLA LoRA
    -> affects subsequent action prediction
```

必须避免下面的无效配置：

```text
masked world loss -> only update VJ predictor
```

如果只更新辅助 predictor，而机器人 action 路径不读取 predictor 的输出，策略本身不会得到有效改变。因此：

- `predictor-only` 只作为消融或负面对照。
- 正式方法至少更新共享 token 生成路径中的 LoRA/adapters。

### 10.3 推荐冻结策略

| 模块 | 离线训练 | 测试时训练 |
|---|---:|---:|
| V-JEPA2 target encoder | 冻结 | 冻结 |
| VJ predictor | 训练 | 冻结或极低学习率 |
| Qwen/VLA backbone | LoRA/部分训练 | 仅共享层 LoRA |
| action expert/head | 训练 | 冻结 |
| phase detector | 单独训练 | 冻结 |
| retrieval encoder | 冻结 | 冻结 |

测试时让 predictor 使用较高学习率可能使其单独吸收 loss，削弱对策略表征的修正。因此默认冻结 predictor，后续再将“低学习率联合更新”作为消融。

## 11. 自监督目标

### 11.1 阶段 masked future-latent loss

设预测和 target latent 已恢复为：

```text
[B, T_target, N_spatial, D]
```

主损失为：

\[
\mathcal L_{phase}=
\frac{1}{B}
\sum_v
\frac{
\sum_{\tau,j}m_{v,\tau}
\|\hat z_{v,\tau,j}-sg(z_{v,\tau,j})\|_1
}{
N_{spatial}D\sum_\tau m_{v,\tau}+\epsilon
}
\]

先对每个视频单独归一化，再进行 batch 平均，避免较长 contact 片段主导更新。

### 11.2 检索权重

可以按检索质量和阶段置信度加权：

\[
w_v =
\operatorname{softmax}
\left(
S(q_t,v)/T_r
\right)
\cdot C_v^{phase}
\]

最终：

\[
\mathcal L_{retrieved}=
\sum_{v\in\mathcal V_t}w_v\mathcal L_{phase}^{(v)}
\]

第一版建议先使用均匀权重，以免检索分数标定问题影响核心实验。

### 11.3 参数漂移约束

加入 LoRA 参数正则：

\[
\mathcal L_{drift}=
\|\phi-\phi_0\|_2^2
\]

总目标为：

\[
\mathcal L_{TTT}=
\mathcal L_{retrieved}
+\lambda_{drift}\mathcal L_{drift}
+\lambda_{cons}\mathcal L_{action-consistency}
\]

其中 action consistency 用于防止适应后动作分布相对基础策略发生过大偏移。

## 12. 测试时训练流程

### 12.1 单次适应算法

```text
输入：当前策略 θ、LoRA 参数 φ、失败上下文 h_t、视频资料库 M

1. 诊断失败阶段 p*
2. 若风险或阶段置信度不足，退出，不更新
3. 构造包含任务、物体、动作、失败阶段的查询 q_t
4. 从 M 检索 K 个视频 V_t
5. 对每个视频读取 p* 阶段区间及上下文窗口
6. 编码视频并生成 phase token mask
7. 保存 φ 的参数快照 φ_0
8. 在检索 batch 上执行 1–5 个 masked-loss 更新步骤
9. 在 held-out phase tokens 和策略安全指标上验证
10. 若验证通过，提交 φ；否则恢复 φ_0
11. 使用适应后的策略继续执行
```

### 12.2 更新粒度

默认设置：

- 每次触发只执行 1–5 个 optimizer steps。
- 小学习率更新共享 LoRA。
- 每个失败事件使用独立的 adapter state。
- episode 结束时默认恢复基础参数；持续适应作为单独实验。
- 同一个 episode 内重复触发时设置 cooldown，避免高频漂移。

### 12.3 参数状态管理

参考 `lerobot-pi0-ttt` 的 trajectory-safe state 管理：

- `snapshot()`：保存当前 adapter 参数和 optimizer state。
- `commit()`：接受本次适应。
- `rollback()`：恢复更新前状态。
- `reset_episode()`：在新 episode 清空短期适应。
- `detach_state()`：截断跨窗口计算图。

不同 episode、不同机器人和不同并行环境不得共享未显式提交的 fast state。

### 12.4 M5 条件锁与继续 rollout 规则

M5 配对实验不能让不同条件各自重新检索。第一次获准诊断后，必须把下列字段冻结为
一个可哈希的 experiment lock：checkpoint、suite/task/init state、action seed、策略步
预算、action chunk 长度、触发步、诊断阶段、排序后的检索视频、train/held-out 视频
划分、错误阶段、窗口/tubelet 参数、更新步数、学习率和随机 token seed。五个条件只
允许改变 token 规则：

| 条件 | 视频与验证集 | 更新 token 预算 |
|---|---|---|
| No-TTT | 不构造训练 batch | 无更新 |
| correct-phase | lock 中的 train 视频；held-out 视频验证 | 正确阶段为参考预算 |
| full-video | 与 correct-phase 相同 train 视频 | 固定视频、全部 future token；明确报告为非 matched-token |
| wrong-phase | 相同 train 视频中的预注册错误阶段 | 每个视频分别裁剪到正确阶段 token mass |
| same-count-random | 相同正确阶段上下文窗口 | 每个视频分别随机抽取并精确匹配 token mass |

held-out 验证必须来自与训练集合不相交的视频，并始终使用正确阶段 token；这样
full-video 条件也不会在训练与验证阶段复用同一视频。实时检索 query 使用最近 8 帧
机器人视觉历史经冻结 V-JEPA2 编码，M4 诊断阶段既在索引检索时硬过滤，也在 batch
mask 时再次检查。

若事务验证通过并 commit，更新前已生成的 action chunk 必须立刻丢弃，下一策略步
重新调用策略；否则所谓“更新后 rollout”仍可能继续执行旧参数产生的动作。若
rollback，则模型与 optimizer 精确恢复，未提交状态不能跨 episode 泄漏。

## 13. 安全验证与回滚

### 13.1 接受条件

适应结果同时满足以下条件才提交：

- held-out contact token loss 下降。
- 非目标阶段 held-out loss 没有显著恶化。
- action KL divergence 或 action L2 drift 未超过阈值。
- 预测动作没有违反工作空间、速度、碰撞和夹爪约束。
- 梯度和参数范数有限，未出现 NaN/Inf。

可定义接受分数：

\[
A =
\Delta L_{phase}
-\eta_1\max(0,\Delta L_{nonphase})
-\eta_2 D_{action}
-\eta_3 P_{safety}
\]

当 (A>\tau_A) 时提交，否则回滚。

### 13.2 防止验证泄漏

- 训练和验证 token 必须来自同一检索集合的不同时间子区间，或不同视频。
- 不允许直接使用随后要评测的任务成功标签执行梯度更新。
- simulator oracle 阶段仅用于边界生成，不应用作测试时 action 监督。

## 14. 数据流与接口

### 14.1 FailureContext

```python
FailureContext = {
    "episode_id": str,
    "instruction": str,
    "recent_observations": Tensor,
    "recent_actions": Tensor | None,
    "object_labels": list[str],
    "action_semantics": list[str],
    "phase_distribution": Tensor,
    "failure_type": str,
    "risk_score": float,
}
```

### 14.2 RetrievedPhaseExperience

```python
RetrievedPhaseExperience = {
    "video_id": str,
    "frames": Tensor,
    "phase_frame_mask": Tensor,
    "phase_name": str,
    "phase_confidence": float,
    "retrieval_score": float,
    "instruction": str,
    "metadata": dict,
}
```

### 14.3 PhaseTokenBatch

```python
PhaseTokenBatch = {
    "video": Tensor,              # [B, V, T, C, H, W]
    "phase_token_mask": Tensor,   # [B, T_target]
    "retrieval_weight": Tensor,   # [B]
    "lang": list[str],
    "video_id": list[str],
}
```

## 15. VLA-JEPA 修改点

### 15.1 `starVLA/dataloader/video_datasets.py`

当前行为：在完整视频中随机选取连续帧。

需要修改：

- 新增阶段 manifest 读取。
- 用 `phase_start_frame` 和 `phase_end_frame` 替换随机起点。
- 解码目标阶段前后的上下文窗口。
- 返回 `phase_frame_mask`、`phase_confidence` 和检索分数。
- 明确记录视频 processor 的帧采样映射。

建议新增：

```text
PhaseVideoDataset
RetrievedPhaseBatchSampler
phase_collate_fn
```

### 15.2 `starVLA/model/framework/VLA_JEPA.py`

当前行为：未来 latent prediction 使用所有时间和空间 token 的平均 L1 loss。

需要修改：

- 将 flatten token 恢复为 `[B, T, N_spatial, D]`。
- 接收 `phase_token_mask`。
- 实现 per-video normalized masked L1。
- 输出 `phase_wm_loss`、`full_wm_loss` 和每阶段统计。
- 确保无 action 的人类视频 batch 仍能走 video-only forward。

### 15.3 `starVLA/training/train_jevla_cotrain.py`

当前行为：机器人 batch 和 video-only batch 已分别执行 optimizer step。

需要修改：

- 抽取 `adapt_on_phase_tokens()`。
- 测试时使用独立 optimizer，仅包含允许更新的 LoRA 参数。
- 增加快照、梯度裁剪、步数限制、验证和回滚。
- 将 TTT 与原始离线 cotrain scheduler 分离。

### 15.4 WorldAgen 可移植部分

从 `test_time_training/ttt.py` 和 `test_time_training/lora.py` 借鉴：

- LoRA 参数注入与收集。
- 独立 TTT optimizer。
- 小批量测试时训练循环。
- 梯度裁剪和状态恢复。

不直接复用其数据采样逻辑，因为 WorldAgen 的测试时数据依赖机器人 action/state，而 MetaTTT 需要支持无 action 的人类视频。

## 16. 建议的代码目录

```text
metattt/
├── configs/
│   ├── metattt_libero.yaml
│   └── metattt_robocasa.yaml
├── diagnostics/
│   ├── failure_monitor.py
│   ├── phase_classifier.py
│   └── trigger.py
├── memory/
│   ├── schema.py
│   ├── phase_manifest.py
│   ├── index_builder.py
│   └── retriever.py
├── localization/
│   ├── oracle_phase.py
│   ├── egoloc_adapter.py
│   └── frame_to_token_mask.py
├── data/
│   ├── phase_video_dataset.py
│   ├── batch_sampler.py
│   └── collator.py
├── losses/
│   ├── masked_jepa_loss.py
│   ├── drift_regularization.py
│   └── action_consistency.py
├── adaptation/
│   ├── adapter_manager.py
│   ├── ttt_optimizer.py
│   ├── validator.py
│   └── rollback.py
├── evaluation/
│   ├── phase_metrics.py
│   ├── retrieval_metrics.py
│   └── policy_metrics.py
└── scripts/
    ├── build_phase_index.py
    ├── run_offline_ablation.py
    └── eval_metattt.py
```

## 17. 配置建议

```yaml
metattt:
  enabled: true
  trigger:
    risk_threshold: 0.65
    phase_confidence_threshold: 0.70
    cooldown_steps: 20

  retrieval:
    top_k: 8
    max_per_source_video: 1
    visual_encoder: vjepa2
    semantic_encoder: egovlpv2
    use_mmr: true

  phase_window:
    pre_context_frames: 8
    post_context_frames: 4
    use_soft_mask: true

  adaptation:
    trainable: shared_qwen_lora
    freeze_target_encoder: true
    freeze_action_head: true
    freeze_predictor: true
    learning_rate: 1.0e-5
    max_steps: 3
    max_grad_norm: 1.0
    drift_weight: 1.0e-3

  validation:
    require_phase_loss_improvement: true
    max_nonphase_degradation: 0.02
    max_action_drift: 0.10
    rollback_on_failure: true
    reset_at_episode_end: true
```

这些数值是安全的初始搜索点，不是最终超参数。

## 18. 离线训练策略

在测试时使用阶段 masked loss 前，模型必须离线学习“世界预测误差能够塑造共享策略表征”。推荐三阶段训练：

### 阶段 A：基础 VLA-JEPA cotrain

- 机器人数据训练 action loss。
- 通用视频数据训练完整 future-latent loss。
- 建立可用的 action 与 world prediction 共享表征。

### 阶段 B：阶段感知元训练

- 随机采样某个阶段作为 pseudo-failure phase。
- 只对该阶段 token 执行 inner update。
- 在 held-out robot action 或后续状态预测上计算 outer objective。
- 学习适合少步测试时更新的 LoRA 初始化。

### 阶段 C：失败条件化训练

- 人工注入接触偏差、抓取角度偏差或 action noise。
- 根据真实失败阶段检索相应视频片段。
- 优化更新后策略对该阶段的恢复能力。

第一版可以只完成阶段 A 和简化的阶段 B，再逐步加入严格的 meta-learning outer loop。

## 19. 实验设计

### 19.1 基准顺序

1. LIBERO：验证代码路径和基础成功率。
2. RoboCasa：利用 contact oracle 进行主要阶段实验。
3. 自动阶段定位：使用 EgoLoc 替换 oracle。
4. 真实机器人：验证跨具身视频经验是否能改善实际 contact failure。

### 19.2 核心基线

- Base VLA：无检索、无 TTT。
- Full-video TTT：检索正确视频但使用完整视频。
- Random-video TTT。
- Retrieval-only conditioning：检索但不更新参数。
- WorldAgen-style online TTT：使用机器人在线轨迹。
- TTT-VLA-style latent prompt adaptation。
- PHASER-style phase-balanced replay。
- DreamAvoid-style critical-phase planning，不更新策略参数。

### 19.3 必需消融

| 实验 | 目的 |
|---|---|
| 正确视频 + 完整视频 | 检验全视频梯度稀释 |
| 正确视频 + 正确阶段 | MetaTTT 主方法 |
| 正确视频 + 错误阶段 | 检验阶段匹配必要性 |
| 随机视频 + 正确阶段标签 | 分离视频语义与阶段作用 |
| 相同数量的随机 token | 排除仅因 token 变少带来的效果 |
| Oracle phase vs EgoLoc phase | 衡量自动定位误差 |
| Hard mask vs soft mask | 验证边界不确定性处理 |
| Predictor-only | 证明只更新辅助头不足 |
| Shared-adapter-only | 推荐正式设置 |
| Action-head update | 检验灾难性动作漂移 |
| Full-model update | 稳定性和成本对照 |
| 无回滚 vs 回滚 | 验证安全控制价值 |
| 单视频 vs 多视频 Top-K | 衡量经验多样性 |

### 19.4 指标

策略指标：

- Overall success rate。
- Phase-conditioned success rate。
- Contact establishment success。
- Grasp stability 和 object drop rate。
- 失败后的 retry/recovery success。

适应指标：

- 触发次数和误触发率。
- 每次适应耗时、显存和 optimizer steps。
- Commit/rollback 比例。
- 参数漂移范数。
- 适应后非目标任务性能下降。

检索与定位指标：

- Video Recall@K。
- Correct-phase Recall@K。
- 阶段 boundary IoU/F1。
- 检索视频和失败片段的 object/action/phase 一致率。

### 19.5 论文级统计资格与 study 汇总

单份五条件 report set 通过 `audit_m5_paired_reports` 只证明工程可比性，不代表
样本可以进入论文成功率表。`metattt/evaluation/m5_study.py` 在 report audit 之上
增加 study 级硬门，任何一条违规都会让整项 study `passed=false` 并抑制聚合统计：

- 每个 unit 必须是 outcome-blind 预登记样本：`paper_statistics_eligible=true`、
  `selection_provenance=preregistered_outcome_blind`、`post_selected=false`、
  `controlled_probe=false`，且带 `registration_id` 与冻结 registration SHA-256。
- phase bank 必须已经独立标注，manifest 必须绑定 phase-bank manifest SHA-256
  与 reviewer annotation attestation SHA-256。
- 每个 report 的 suite/task/init/action seed 和 project revision 必须与 manifest 一致。
- study 至少 10 个合格 unit、覆盖至少 2 个不同任务和 2 个不同 action seed。
  这是聚合代码允许运行的最低门槛，不等于功效充分，论文仍需说明功效依据。
- random-token 对照如果与 correct-phase mask 完全重合，或 report 未通过
  paired audit，则整项 study 被拒绝；后验 probe 与受控 engineering pair 不得进入
  paper 统计。

汇总输出包含每条件 SR 与 95% Wilson 置信区间、correct 相对 No-TTT/full-video/
wrong-phase/random 的 paired SR 差、rescue 与 negative transfer 计数、
policy-step 差异、commit/rollback 率、phase improvement、action drift、
adaptation token mass、gradient steps、推理与适应耗时。命令行入口是
`metattt.scripts.summarize_m5_study`，它按 manifest 相对路径读取五份 report，
拒绝覆盖已有输出，并在 `passed=false` 时退出码为 1。现有 v1/v2 工程 pair 的
配置均显式标记 `paper_statistics_eligible=false`，只可用来复现拒绝路径。

## 20. 关键相关工作与差异

### PHASER

PHASER 已提出 phase-centric experience replay，并解决 contact 等短阶段的 phase starvation。MetaTTT 不应将“阶段感知采样”作为独立创新，而应强调：

- PHASER 使用机器人轨迹进行持续监督 replay。
- MetaTTT 从失败上下文出发检索跨具身人类视频。
- MetaTTT 在视频内部选择阶段 token。
- MetaTTT 使用无 action 的自监督世界预测信号执行测试时参数写入。

### WorldAgen

WorldAgen 已实现 world-model loss 驱动的测试时 LoRA 更新，但使用当前环境中采集的机器人 state-action transition。MetaTTT 的区别是外部人类视频记忆、失败阶段检索和 token-level masking。

### TTT-VLA

TTT-VLA 在测试时利用交互数据和 proxy task 优化 latent prompt。MetaTTT 需要证明：阶段选择的跨具身经验比未检索的当前交互数据更有效，且共享 LoRA 更新能带来可控的局部策略改变。

### RA-VLA

RA-VLA 使用行为对齐检索和 in-context execution，属于 training-free adaptation。MetaTTT 的差异在于检索结果不直接作为示范 prompt，而是作为自监督参数更新数据。

### DreamAvoid

DreamAvoid 在关键阶段触发 world-model dreaming 并挑选候选 action。MetaTTT 更新策略参数，而非只在候选 action 中规划。其 trigger 和 value-based safety logic 可以作为工程参考。

### Retrieve-then-Steer

Retrieve-then-Steer 从在线成功记忆中检索 action chunk，并将 prior 注入生成式 action sampler，不更新模型。MetaTTT 的经验是视频 latent tokens，且适应发生在共享参数空间。

## 21. 仓库选择

### 首选组合

- 主模型：VLA-JEPA。
- TTT 控制器：WorldAgen。
- 阶段定位：RoboCasa oracle → EgoLoc。
- 检索：V-JEPA2 + FAISS，EgoVLPv2/LaViLa 作为语义补充。
- fast-state 安全实现：lerobot-pi0-ttt。

### 备选主干

- LaWAM：适合更紧凑的 latent world action model，但需要新增无 action 视频路径。
- StarVLA stable：适合长期工程维护，但需要移植 VLA-JEPA 的视频 world loss。
- VLANeXt：future-feature prediction 强，但模型重且许可证限制非商业用途。

### 不建议作为第一版主干

- LingBot-VA：基于大型视频生成模型，训练与部署成本高。
- WorldScape Policy：事件记忆值得参考，但整体模型和 checkpoint 过重。
- VITRA：适合人类视频处理和预训练，不是无 action future-token TTT。
- τ₀-VLA：测试时规划搜索，不是测试时参数训练。

## 22. 许可证注意事项

| 仓库 | 许可证/状态 | 建议 |
|---|---|---|
| WorldAgen | Apache-2.0 | 可作为实现参考 |
| StarVLA | MIT | 可修改与再分发 |
| OpenVLA-OFT | MIT | 可用于政策基线 |
| VITRA | MIT | 可借鉴数据处理 |
| EgoLoc | MIT | 可接入阶段定位 |
| DreamAvoid | MIT | 可借鉴 trigger |
| RoboCasa | MIT | 可用于 benchmark |
| lerobot-pi0-ttt | Apache-2.0 | 可借鉴 TTT state 管理 |
| LingBot-VA | Apache-2.0 | 许可友好但计算昂贵 |
| VLANeXt | S-Lab License 1.0 | 仅非商业使用 |
| LDA-1B | CC BY-NC 4.0 | 仅非商业使用 |
| VLA-JEPA | README 声称 Apache-2.0，但根目录缺少 LICENSE | 发布衍生代码前联系作者确认 |
| LaWAM/LiLa-WAM/WorldScape Policy | 未发现明确根目录许可证 | 不默认拥有再分发权 |

数据集、模型权重和源代码可能使用不同许可证，应分别检查。

## 23. 分阶段开发计划

### 23.0 当前实现状态（2026-09-10）

| 模块 | 状态 | 已有证据 | 仍缺内容 |
|---|---|---|---|
| M0 仓库/环境审计 | `DONE` | 主干、权重、C500 与 LIBERO 运行边界已记录 | 专用环境仍未创建 |
| M1 阶段数据与 masked loss | `DONE` | 数据链路、非目标零梯度、真实上游接入通过 | 进入真实 phase bank 后需复验统计分布 |
| M2 LoRA TTT 与回滚 | `DONE` | 真实权重单 C500 梯度和 action-output 路径通过；两卡 DeepSpeed fail-closed 预检已实现 | 真实 ZeRO-2 被当前 MetaX 工具链缺少 `nvcc` 阻塞 |
| M3 阶段索引与检索 | `IN PROGRESS` | exact index、过滤、去重、V-JEPA2 adapter、可选 FAISS 接口；首个独立盲审 10-video/60-entry 双视角真实 bank 已在 C500 编码并通过 cache/index 审计 | held-out relevance judgment、v2/v3 独立标签、FAISS 对照和检索泛化评测 |
| M4 失败诊断与定位 | `IN PROGRESS` | simulator oracle、strict bridge、phase metrics、BDDL/fixture 解析、真实轨迹；v1 的 10 条 learned-policy 轨迹已完成独立盲审；RoboCasa contact-only smoke 已通过 | v2/v3 独立审阅、RoboCasa 官方资产与 task-success benchmark、自动定位 |
| M5 端到端论文实验 | `IN PROGRESS` | No-TTT、五条件 runner、真实 contact-triggered 工程链路、study 资格门；M5 已可按 manifest 元数据读取新双视角独立 bank | outcome-blind 多任务多 seed study manifest 与真实论文级统计 |

当前完整单元/合成集成测试基线为 `288 passed`。真实 VLA-JEPA-LIBERO
No-TTT policy 已在 `libero_spatial` task 0/init 0 成功一次；condition-locked runner
又在 init 1/2 成功完成两个 episode。init 1 的唯一获准诊断为 `manipulate`，因预注册
`expected_phase=contact` 被正确拒绝；init 2 没有诊断候选，因此两次都没有执行 TTT。
这些结果证明 action rollout 和“不越过阶段门控”的闭环可运行。随后在 task 4/init 0
的自然 `pre_contact` 失败上完成五条件同锁配对：correct/full/wrong 验证失败后回滚，
same-count-random 通过并提交，旧 chunk 作废且下一步重新推理。自动审计确认五份报告
的 lock、检索、触发、更新前动作、视频 split 与 token budget 一致。该样本是触发后
选择的工程证据，且所有条件都成功，不构成成功率或 MetaTTT 收益。随后在提交
`c5e1a5f` 中先固定 10 个未运行的 task/init/seed，再全部执行；10 个 episode 均成功，
没有 accepted `contact` failure，`pre_contact`/`manipulate` 候选均被严格拒绝。这 10 条
learned-policy 轨迹的 v1 盲审现已由独立审阅者完成。10 episodes、1048 frames、60 个连续
阶段区间和 2096 张双视角图片通过 provenance、bundle、manifest 与逐图哈希硬门，随后导入
不可覆盖的 `encoded=false` 候选 manifest。真实 C500 用冻结 V-JEPA2 编码得到 60 个 1024 维
entry，approach/pre_contact/contact/engage/manipulate/release 各 10 条；60/60 batch 的
agentview 与 wrist 像素均不同，cache round-trip 与 exact index 通过。旧 3-video bank 未覆盖。
M5 runner 现按 manifest metadata 选择多视角 decoder，同时保持旧 bank 兼容。self-query 与
leave-one-video-out 数值仍只作 cache/phase coverage 审计，不是 held-out relevance 或策略收益。
随后 batch v2 在相同 10 个任务的未运行 init-state 1 上预登记并执行；10/10 成功、
0/10 accepted contact trigger，14 个 pre_contact、3 个 manipulate、2 个 engage 候选均被
拒绝。其 1040 帧/2080 图也已形成独立的空白盲审包并通过逐图哈希审计，仍未人工标注。
第三批在运行前冻结 6 个未见过的 `libero_goal` 单物体精确放置单元；5/6 task success，
一个 wine-bottle 放置在 250 步未成功。158 个候选仅含 approach/pre_contact/manipulate/release，
0 个 contact trigger，全部按 contact-only gate 拒绝，未运行 retrieval/TTT。其 773 帧/1546 图
已形成第三个 oracle 隔离盲审包，逐图哈希零 mismatch、空模板被 validator 拒绝。三批搜索
合计 26 个单元、25 个 task success，但该比例不具论文成功率统计资格。
核心论文命题仍必须由真实 contact 触发后的 matched-condition 成功率、
置信区间、负迁移和效率对照验证。运行契约与证据见
`docs/m5_real_policy_baseline.md`。
论文统计的代码入口现已就绪：`metattt.evaluation.m5_study.evaluate_m5_study` 会先
拒绝后验、受控、退化 random 或资格不足的样本，再按预登记 manifest 输出每条件
SR/CI、paired SR 差、rescue/negative transfer、policy-step、commit/rollback 与成本
汇总；独立标注 phase bank 前置条件现由 reviewed v1 满足，但仍必须配合 outcome-blind
预登记单元。现有 v1/v2 工程 pair 仍属后验机制证据，不得进入论文统计。

M4 的 RoboCasa 路径现已在项目所有者目录内的隔离环境中用 robosuite
`1.5.2` 和真实 `PandaOmron` 创建环境。由于官方 downloader 的七个 Box
链接均返回 HTTP 404，object/texture 资产仍缺失，完整 benchmark 预检保持
`ready=false`。为独立验证运行时与 oracle API，最小 primitive drawer smoke
在 step 46 产生真实 MuJoCo handle contact，并同步进入 oracle `contact`；环境
正常关闭。抽屉没有打开且 task success 为 false，因此该结果只证明 contact-only
真实运行链路，不是官方 RoboCasa benchmark 或任务成功证据。

M2 的真实两卡部署现有独立 fail-closed 预检。当前主机已确认
PyTorch `2.8.0+metax3.3.0.2`、Accelerate `1.5.2`、DeepSpeed `0.16.9` 和两张
C500 均可见，但 `CUDA_HOME=/opt/maca-3.8.0/tools/cu-bridge` 下只有 `cucc`，
没有该 DeepSpeed 版本导入时硬调用的 `bin/nvcc`。因此 launcher 没有产生 worker
或 GPU 占用，不能作为真实 ZeRO-2 结果；后续必须使用管理员支持的 MetaX
DeepSpeed/编译工具链。项目内未验证的命令名 wrapper 不属于正式修复或实验依据。

### 23.1 Stage 1 A：源视频选择验证

Stage 1 A 与 M5 的 correct/full/wrong/same-count-random-token 阶段消融严格分离。
它固定视频内阶段 token，只改变经验源视频集合，比较 No-TTT、All-data、Random-k、
Oracle-k、Irrelevant-k、Mixed。正式统计以
`Delta_select = SR_oracle-k - SR_all-data` 为核心；每个预登记 shift 必须严格为正，
否则 go/no-go 为 no-go。不完整六元组、后验换 seed、退化的 Random-k 或未通过独立
relevance 盲审的池都不得进入论文统计。

当前工程已具备：9 个双视角逐帧时间反转的 anti-causal misleading 候选；
`dynamics-contact-open-hold-v1` 与 `camera-wrist-blackout-v1` 两个真实 shift；
18 个 opaque candidates × 2 shifts 的 public/private 隔离 relevance 审阅包；
两 shift 各 10 个 outcome-blind 单元的 120-job 六条件模板；内容寻址的 pool/plan/unit/
shift/registration 冻结；以及连接真实 VLA-JEPA/LIBERO runner 的多 GPU launcher。
时间反转只定义候选生成 provenance，不能替代独立的 relevant/irrelevant/misleading
判断。

正式 registration 还有三个硬前置：独立 reviewer 完整填写 public 模板并通过
validator；导入后的 pool audit 为 `paper_ready=true`；在最终干净 execution revision
上真实加载 runtime checkpoint、动作统计和 LoRA adaptation runtime。model-load report
与真实 LIBERO shift-injection report 都会被 registration 哈希绑定。launcher 必须保留
runtime checkpoint 的逻辑 symlink 路径，因为其父目录的修正版 `config.yaml` 才指向
项目内 Qwen/V-JEPA2；提前 `resolve()` 会回到含旧绝对路径的 released config，并在
离线模式失败。当前尚未产生 Stage 1 rollout outcome 或 `Delta_select`。

### Milestone 1：最小可验证原型

- 跑通 VLA-JEPA video-only `wm_loss`。
- 增加人工 contact frame mask。
- 实现正确阶段、错误阶段和完整视频三组实验。
- 仅更新共享 LoRA。
- 完成参数快照和回滚。

成功条件：正确阶段更新稳定优于完整视频和错误阶段更新。

### Milestone 2：自动检索与 oracle phase

- 建立 V-JEPA2 + FAISS 阶段索引。
- 在 RoboCasa 中自动生成 contact oracle 标签。
- 从失败上下文构建检索 query。
- 实现多视频 per-clip normalized loss。

成功条件：自动检索的正确阶段经验能够改善 contact-conditioned success rate。

### Milestone 3：自动阶段定位

- 集成 EgoLoc。
- 增加 VLM 语义验证和 soft boundary mask。
- 对比 oracle phase 与自动 phase。

成功条件：自动阶段版本保留 oracle 版本的大部分提升。

### Milestone 4：严格 MetaTTT

- 增加 inner/outer-loop 阶段感知元训练。
- 学习适合少步适应的 LoRA 初始化和学习率。
- 验证跨任务、跨物体和跨具身泛化。

## 24. 主要风险与缓解措施

| 风险 | 后果 | 缓解措施 |
|---|---|---|
| 人类与机器人外观差异 | 检索相似但动态不可迁移 | object/action/phase 多因素检索；域多样性训练 |
| 阶段边界误差 | 错误 token 产生梯度 | soft mask；置信度阈值；oracle 对照 |
| predictor 吸收全部更新 | world loss 下降但策略不变 | 冻结 predictor，更新共享 LoRA |
| action 分布漂移 | 非目标任务性能下降 | action consistency、步数限制、回滚 |
| 检索视频不可靠 | 负迁移 | held-out 验证、MMR、质量过滤 |
| 高频触发 | 延迟高且参数震荡 | cooldown、风险阈值、episode reset |
| 创新性被已有工作覆盖 | 审稿定位不清 | 强调四项组合贡献并完整设置相关基线 |
| VLA-JEPA 许可证不明确 | 代码发布风险 | 联系作者；将 MetaTTT 模块与上游代码解耦 |

## 25. 开放问题

后续实验需要回答：

1. 应更新共享 Qwen 哪些层的 LoRA，才能最大化策略改变并最小化遗忘？
2. world predictor 应完全冻结，还是使用比 LoRA 小 10–100 倍的学习率？
3. 人类视频 contact token 是否真正编码了可迁移的接触动态，而不只是视觉共现？
4. 检索 query 应更多依赖失败片段视觉特征，还是 object/action 文本语义？
5. 只用 contact target token，还是同时加入少量 `pre_contact → contact` 边界转移 token？
6. 测试时更新应在每个 episode 后清除，还是形成经过验证的长期技能记忆？
7. 如何避免同一类视频重复更新造成过拟合？
8. 是否需要按机器人 embodiment 学习独立 adapter bank？

## 26. 最终设计原则

MetaTTT 的实现应始终遵循以下原则：

1. 先诊断失败阶段，再检索经验。
2. 先选视频，再选视频内部的阶段 token。
3. 上下文可以输入，但只有目标阶段产生训练梯度。
4. 每个视频分别计算并归一化 loss。
5. 自监督 target encoder 保持冻结。
6. 正式 TTT 更新共享策略 LoRA，而不是只更新辅助 predictor。
7. 每次更新都必须可以验证、提交或回滚。
8. 首先证明正确阶段优于完整视频和错误阶段，再扩大系统复杂度。
9. 将 phase-aware replay、retrieval-only adaptation、world-model TTT 和 critical-phase planning 作为明确基线。
10. 将贡献表述为跨具身、失败条件化、阶段 token 级的测试时参数写入，而不是泛化的“视频增强”或“阶段采样”。
