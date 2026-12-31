# robottt 运行交接

> 最新已完成批次：metattt-npu-validation-pair-20261003；状态 **COMPLETE**。
> 三份权重均已完整上传、SHA-256核对并解压。本机上传已经结束，不再需要保持Windows开机来维持本次文件传输。
> 真实单卡3步TTT已通过；4条train+全部10条held-out的正常门控提交与独立强制回滚探针均通过。冻结参数未变，回滚后adapter参数和动作均恢复。**不是LIBERO成功率结论。**

## 最新入口

- 完整结论：E:\VS Code\embodied AI\MetaTTT\docs\robottt_real_ttt_validation.md
- 当前状态：/home/ma-user/work/<USER>/outputs/metattt-npu-validation-pair-20261003/status.json
- 正常提交报告：/home/ma-user/work/<USER>/outputs/metattt-npu-validation-pair-20261003/heldout10/report.json
- 回滚报告：/home/ma-user/work/<USER>/outputs/metattt-npu-validation-pair-20261003/forced_rollback/report.json
- 已提交adapter：/home/ma-user/work/<USER>/outputs/metattt-npu-validation-pair-20261003/heldout10/adapter_state.pt
- 本地报告和adapter备份：E:\VS Code\embodied AI\MetaTTT\.runtime\huaweicloud\robottt_results\
- 远端项目：/home/ma-user/work/<USER>/code/metattt_robointer_20261003
- 权重：/home/ma-user/work/<USER>/models/vla_jepa_libero_20261003
- 解释器：/home/ma-user/work/<USER>/tools/metattt-npu-env/bin/python

远端相关测试67 passed；本地全仓391 passed、5个已知Windows失败、1 skipped。原上传等待和BF16导出失败的旧任务输出保留供审计，不要当成最新状态重新启动。本轮没有自动停止实例；验证任务已结束，tmux会话随命令退出属于正常现象。

后续Agent仍须以用户本次指定的实例为准。本文件只记录robottt案例；通用工作规范见 E:\VS Code\link\ROBOTTT_MODELARTS_CONNECTION.md。

---

## 历史过程记录（以下百分比、会话和“等待上传”均为当时快照，不是当前状态）


### 当前目标与边界

用户明确授权把 MetaTTT/RoboInter 任务上传到 ModelArts robottt 并在其资源上运行，不再使用 C500 算力。仅使用本地 E:/VS Code/embodied AI/C500 中已有的代码/权重作为输入。远端写入范围固定为 /home/ma-user/work/<USER>/；不修改同 SFS 的 zhr 等其他目录，不停止其他实例，不修改桶权限。

实例 ID：9b6ac857-d68f-40d3-8d9c-79b481f25764；区域 cn-southwest-2；pool-8288。已实测 8×Ascend910B3，单卡 64 GiB；SFS wangfei-sfs-1 挂载 /home/ma-user/work，检查时剩余约4.7T。通过已授权的 Notebook REST/terminal API 访问，无需开启 SSH。

### 已验证的输入

| 文件 | 压缩后字节数 | 本地 SHA-256 与提供清单 |
|---|---:|---|
| VLA-JEPA-LIBERO-checkpoint.tar.gz | 4,941,984,744 | 一致 |
| VLA-JEPA-LIBERO-Qwen3-VL-2B.tar.gz | 3,418,913,586 | 一致 |
| VLA-JEPA-LIBERO-VJEPA2-runtime.tar.gz | 1,213,834,028 | 一致 |

完整记录：.runtime/huaweicloud/weight_archive_verification_20261003.json。
OBS 列举成功，但向自己的 <USER>/metattt-20261003 前缀上传返回403 AccessDenied；没有改变权限或借用别人目录。改用 Notebook 官方 Contents API 分片直传 SFS。该服务对不存在文件返回400而不是标准404，已按明确的 not-exist 响应处理；通过小文件验证追加语义，分片超时以远端字节数判断是否已写入，避免重复追加。

### 远端路径

- 代码：/home/ma-user/work/<USER>/code/metattt_robointer_20261003
- 经验库：/home/ma-user/work/<USER>/code/metattt_robointer_20261003/robointer_contact_bank
- 权重压缩包：/home/ma-user/work/<USER>/models/archives
- 解压权重：/home/ma-user/work/<USER>/models/vla_jepa_libero_20261003
- 隔离 Python：/home/ma-user/work/<USER>/tools/metattt-npu-env/bin/python
- tmux：/home/ma-user/work/<USER>/tools/tmux-env/bin/tmux
- 当前任务输出：/home/ma-user/work/<USER>/outputs/metattt-robointer-20261003-v2
- 当前会话：metattt-robointer-v2-20261003
- 汇总日志：/home/ma-user/work/<USER>/outputs/metattt_robottt_pipeline_v2_20261003.log

### 后台任务内容

一次性流水线会等待文件上传完成（总等待上限6小时），逐包验证SHA-256，安全解压到个人目录，然后依次执行：
1. 全 bank 审计；
2. bank/TTT/runner 的48项回归测试；
3. 真实 V-JEPA2 NPU 前向；
4. 完整 checkpoint 的4条train+2条held-out、3步、lr=1e-5 LoRA事务 smoke。

任务使用原生 npu:0，只开放一张卡给验证子进程；没有把CUDA全局接口替换成NPU。完整 smoke 的 action probe 使用真实视频图像与明确标记的零状态输入，是模型/梯度/事务验证，**不是真实机器人遥测或LIBERO成功率评测**。任一阶段失败即停止并保留日志，不自动重启训练。

### 已完成的真实验证

- 隔离环境：torch 2.7.1+cpu + torch_npu 2.7.1，transformers4.57.1，diffusers0.35.1；系统镜像的torch/torch_npu未被替换。
- 原生 NPU BF16矩阵计算和反向传播：通过。
- 300路MP4真实解码与全部bank硬门：通过。
- robottt上的相关测试：48 passed，30.24s。
- 真实 V-JEPA2 NPU 编码器：ENCODER_PASS；features [4,1024,1024]，std=2.9634773731，NPU峰值1,438,603,264 bytes。
- 最近检查状态：WAITING_FOR_UPLOAD，等待完整checkpoint。Qwen和V-JEPA2包已传完；代码和数据已校验并解压。checkpoint本地传输进度最近为约73%，不要将其写成全模型TTT完成。

### 本轮修复

- 部署副本中的 Qwen3 读取配置的 device_map/attention backend；VLA-JEPA和Qwen使用实际device.type做autocast；编码器backend显式配置。本地 C500 Git checkout 未修改。
- 新增 metattt/scripts/smoke_robointer_npu.py。
- 实测发现现有bank JSON为CRLF，而Linux builder默认LF导致6项字节审计失败。已在builder显式固定CRLF并增加回归测试，原bank JSON哈希完全不变，不放宽审计。
- 首次流水线失败记录保留在 outputs/metattt-robointer-20261003；v2校验267个部署源文件的SHA后执行修复版本。
- 镜像默认私有pip索引找不到所需版本；隔离环境改用官方HTTPS PyPI并成功验证，没有修改全局pip配置。

### 查看状态

在 robottt 终端执行：

    cat /home/ma-user/work/<USER>/outputs/metattt-robointer-20261003-v2/status.json
    tail -f /home/ma-user/work/<USER>/outputs/metattt_robottt_pipeline_v2_20261003.log
    /home/ma-user/work/<USER>/tools/tmux-env/bin/tmux attach -t metattt-robointer-v2-20261003

尚在运行的本机上传器记录：.runtime/huaweicloud/transfers_20261003/direct_uploads.json；每个 *.direct.json 给出字节进度。**checkpoint上传结束前保持本机联网、Codex运行且不进入睡眠；上传完成后远端tmux任务独立继续。** 不要盲目重启流水线；先读status和阶段日志，避免重复训练或覆盖结果。

本地可复现迁移副本、NPU补丁、流水线和源文件哈希：.runtime/huaweicloud/robottt_deploy_20261003/。
凭据仅在工具进程内存/标准输入使用；不要把AK/SK或Notebook token写入脚本、日志或交接文件。
