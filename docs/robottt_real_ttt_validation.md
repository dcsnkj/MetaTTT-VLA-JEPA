# robottt：真实 VLA-JEPA NPU TTT 验证

验证批次：metattt-npu-validation-pair-20261003。完成时间：2026-10-03 23:45:36 +08:00。

## 结论与边界

**运行链路通过**：真实checkpoint严格加载 → 真实RoboInter双视角图像 → contact-only masked JEPA loss → 共享Qwen LoRA的3步更新 → held-out/action gate → 提交或回滚 → adapter快照落盘。

这不是LIBERO rollout或成功率实验。源视频为固定选择，动作探针使用真实视频图像和明确标记的8维零状态fixture，不是机器人遥测；不得据此声称真实机器人性能、成功率或Delta_select提升。held-out代理loss的变化很小，仍需要正式对照评测。

## 固定设置

- 实例：robottt（9b6ac857-d68f-40d3-8d9c-79b481f25764），cn-southwest-2。
- 实际设备：单张Ascend910B3；每张64GiB，未使用8卡并行。
- 模型参数：2,770,333,319；56个LoRA投影模块，112个参数张量，共802,816可训练参数。
- 训练视频：4；held-out视频：全部10条；每条contact target mass=1.5。
- 更新：3步，lr=1e-5；seed=7，模型/adapter初始化与动作探针均显式设种子。
- 原生NPU路径、eager attention；不做全局CUDA接口替换。
- torch2.7.1+cpu + torch_npu2.7.1；transformers4.57.1；diffusers0.35.1。

## 两条事务路径都通过

| 指标 | 正常安全门 | 强制收紧的回滚探针 |
|---|---:|---:|
| action drift上限 | 0.1 | 0 |
| 完成优化步骤 | 3 | 3 |
| held-out phase improvement | 0.00002861022949 | 相同 |
| nonphase degradation | -0.00001358985901 | 相同 |
| action drift | 0.004688621033 | 相同 |
| 更新过程中归一化动作最大变化 | 0.0234375 | 0.0234375 |
| 事务结束后动作最大变化 | 0.0234375 | **0** |
| 事务结束后adapter参数最大变化 | 0.00003039836884 | **0** |
| 冻结参数发生变化 | 0 | 0 |
| 结果 | **committed=true** | **rolled_back=true** |
| 事务耗时（不含模型加载等阶段） | 9.46s | 10.16s |
| 框架统计NPU峰值分配 | 10,171,801,088B（约9.47GiB） | 相同 |

已逐项确认两次运行的源码、训练/验证视频、种子、基线loss、三步loss/梯度轨迹相同，唯一变化是动作安全阈值。回滚原因明确包含action drift超限；所有adapter参数以及动作输出精确恢复到更新前。没有放宽正常安全门，也没有要求正常运行强行提交。

三步训练loss：1.5769306421 → 1.5767757893 → 1.5767674446。
梯度范数：0.00090789795、0.00091934204、0.00091552734，全部有限且非零。

## 修复和验收加强

1. 初次完整模型已加载成功，但在优化前的动作探针处遇到BF16不能直接转NumPy。仅将动作导出改为先转float32，再转CPU/NumPy；没有改变原始权重、训练精度或mask。
2. Notebook文本接口返回了含surrogate的文本，直接文本PUT失败。改用Base64原始字节读取；先核对原文件SHA与冻结源码相同，再做单处ASCII补丁并以二进制写回，避免损坏其余源码。
3. 新smoke验证拒绝“数值失败导致零步回滚却称成功”：必须完成全部步骤、存在有限非零梯度、执行held-out/action验证、事务结果一致；提交必须改变adapter，回滚必须精确还原。
4. 增加初始化种子、只能收紧不能放宽的action gate测试选项、实际源码SHA记录和动作变化验收。

本地全仓：391 passed / 5个既有Windows兼容或权限失败 / 1 skipped；分布式上游用例仍按本地环境限制排除收集。远端相关回归：**67 passed**。正常/错误路径的新增smoke验收测试共19项。

## 报告与权重

远端当前完成的验证批次：

    /home/ma-user/work/<USER>/outputs/metattt-npu-validation-pair-20261003/status.json
    /home/ma-user/work/<USER>/outputs/metattt-npu-validation-pair-20261003/heldout10/report.json
    /home/ma-user/work/<USER>/outputs/metattt-npu-validation-pair-20261003/forced_rollback/report.json
    /home/ma-user/work/<USER>/outputs/metattt-npu-validation-pair-20261003/heldout10/adapter_state.pt

已提交adapter的本地备份：

    E:\VS Code\embodied AI\MetaTTT\.runtime\huaweicloud\robottt_results\heldout10_adapter_state.pt

大小1,647,651B；本地与远端SHA-256一致：

    6141f37bfed5c1929c0ec10d2d899d53a24f32fd6650e84a62315e00e9f5e237

这是**已提交LoRA参数快照**，不是完整模型，也不含用于长期训练恢复的全部优化器/调度器状态；使用时仍需对应基座权重、LoRA配置与源码。强制回滚目录中的快照是回滚后的基线状态，不能当成另一个训练成功的adapter。

本地报告镜像与配对一致性检查：

    E:\VS Code\embodied AI\MetaTTT\.runtime\huaweicloud\robottt_results\

最终上游NPU补丁（基于记录的本地上游revision，统一换行以便审阅）：

    E:\VS Code\embodied AI\MetaTTT\.runtime\huaweicloud\robottt_deploy_20261003\npu_upstream.final.patch

本地C500 Git checkout未修改，也未使用C500服务器算力。模型组件和数据都已在个人SFS目录完整校验，已不依赖本机上传。

## 当前资源和下一步

本轮验证进程已结束，未自动停止Notebook。旧的metattt-robointer-20261003-v2流水线保留初次BF16导出失败记录，不要看到旧FAILED就重复启动上传或覆盖结果；本次新批次状态是COMPLETE。

下一阶段是正式NPU版在线检索/策略runner、LIBERO环境与受控对照评测，不是把这个固定数据smoke直接当论文结果。不要默认启动长时间训练、多卡占用或自动停机。
