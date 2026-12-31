# RoboInter contact bank：runner 接线修复

日期：2026-10-03（Asia/Shanghai）。修改位置：本地 MetaTTT overlay；未改 C500 checkout、未提交/推送、未启动真实训练或 simulator rollout。

## 本轮输入、输出和验收边界

输入为现有 150 条 contact bank、标准 phase manifest、train/held-out selections 和既有 M5/Stage 1 runner。输出为可复用的 bank 运行配置解析、显式固定源工程 smoke、时间偏移对照、无模型预检及回归测试。

本轮验收要求：旧 LIBERO 默认行为保持不变；RoboInter 相对路径能解码双视角；contact 不漏采；训练/验证源互斥；五个 phase-token 条件共享实验锁；wrong/random 的预算与 correct 一致；没有缓存时不伪装成动态检索；不改原始标注、既有实验注册、梯度白名单或安全门。

## 已修改

- **路径与配置**：新增 `metattt/evaluation/phase_bank_runtime.py`。runner 支持 `--phase-video-config`、`--phase-manifest`，自动识别唯一的传统/RoboInter manifest，给 MP4 decoder 传正确的 bank 根目录。
- **窗口**：RoboInter 使用 8 帧、pre=3/post=2、tubelet=2；冲突 CLI/YAML 和回退到 4/4 都提前拒绝。传统 bank 保留 8/4/4。
- **预处理**：显式使用配置中的 `decode_size`，支持 null；本次保留原来的 256×256，没有未经验证切换原生长宽比。报告记录配置 SHA、尺寸和窗口。
- **真实双视角报告**：MP4 bank 不再被标为“单视角复制”。
- **固定源 smoke**：`--fixed-source-selections` + `--held-out-selections` 显式启用，默认从有序 train 文件取前 4 条、使用全部 10 条 held-out。全文件先验证重复、泄漏、phase 与 manifest split，再截取前缀。报告明确 `dynamic_retrieval_performed=false`；它不能替代注册 Stage 1 的源选择。
- **时间偏移对照**：新增 `phase_controls.py` 和 `--wrong-phase-offset-frames`。例：-8 将 contact span 前移 8 个原始帧，保留长度，生成仅在内存中的 `temporal_offset_control`；拒绝越界、重叠、零偏移和隐式裁剪。不是伪造原生 pre_contact。偏移与固定源协议写入实验锁；默认旧路径的锁序列化不变。
- **注册入口**：Stage 1 显式传注册的 manifest 路径并校验窗口身份；M5 按预注册 SHA 选择 manifest（可通过 phase_bank.manifest_file 消歧），保持 embedding digest 硬门，并传递注册中的可选 offset。
- **配对审计**：新增预处理、窗口、配置 SHA、源文件选择和视角协议漂移检查。原有注册 artifact digest 检查仍归 study validator，保留其错误诊断。

## 无 GPU、无 checkpoint 的预检

从仓库根目录执行以下一行；输出文件必须尚不存在：

```text
python tests/smoke_m5_libero_ttt.py --phase-video-config configs/robointer_contact_v1.yaml --fixed-source-selections robointer_contact_bank/related_train_selections.json --held-out-selections robointer_contact_bank/related_heldout_selections.json --condition wrong_phase --wrong-phase-offset-frames -8 --bank-preflight-only --output .runtime/robointer_preflight.json
```

实际运行已通过，证据：`.runtime/robointer_audit/runner_preflight_after_fix_20261003.json`。它检查配置、选择集合和控制窗口，**不**解码媒体、不加载模型。媒体验证另由 bank auditor 和真实像素测试完成。

## C500 上下一步怎么运行

先将 overlay 的完整 RoboInter 增量合入含 starVLA 的权威仓库（本轮没有代做同步），按既有严格模型预检准备 runtime checkpoint、LIBERO 依赖和 worker-scoped LIBERO_CONFIG_PATH。然后沿用上面的参数：

1. 去掉 `--bank-preflight-only`，加入 `--checkpoint <经过验证的 runtime checkpoint>`。
2. 用新的输出文件，选择 `correct_phase`；明确 `--update-steps 3 --learning-rate 1e-5`。
3. 只有报告显示真实 contact trigger、3 个更新步骤、真实 action closure 和 commit/rollback，才算真模型 TTT smoke，不以“命令结束”替代验收。
4. 五条件比较时保持相同选择文件及顺序、held-out、offset、预算、任务/init/seed。这里只是工程选择方案，不是动态检索或论文级研究注册。
5. 要启用真正的失败条件化嵌入检索，先生成经真实编码器/预处理协议验证的 phase_embeddings.pt；**不得**用空缓存、随机向量或固定选择冒充检索。

## 测试与证据

| 验证 | 结果 |
|---|---|
| 相关 8 个文件的 focused suite（bank/TTT/runner/M5 conditions/pipeline/audit/study） | **95 passed** |
| 新增 runner 用例 | **22 passed**（真实双视角、窗口、split、全部 150 条 offset 范围、五条件真实像素、CLI 和注册路径） |
| 新增配对审计用例 | **2 passed** |
| 全仓，排除无法收集的上游 distributed 用例 | **371 passed, 5 failed, 1 skipped** |
| bank audit，300 路 MP4 planned frames 实际解码 | **PASS：0 violation、0 帧数差异、0 相同视角对；mask mass 全为 1.5** |
| 原始/派生 bank JSON | 哈希未改变 |

测试进程需在此 Windows 工具环境显式指定 TORCHINDUCTOR_CACHE_DIR，避免缺少 USERNAME 导致 PyTorch 默认缓存初始化触发 pwd 导入错误；只设置子进程环境，未修改全局环境。

全仓剩余 5 项与本轮修改无关、且与前次 baseline 一致，不能写成“全仓全绿”：
- test_libero_config 的并发 os.replace 在 Windows 命中 WinError 5；
- test_m5_launcher / test_stage1_launcher 无创建符号链接权限（WinError 1314）；
- test_phase_review_bundle / test_robocasa_smoke 的 Windows 反斜杠转义比较。

完整日志：`.runtime/robointer_audit/full_suite_runner_fix_verified_20261003.txt`。
数据审计：`.runtime/robointer_audit/bank_audit_runner_fix_20261003.json`。
修改前备份：`.runtime/robointer_audit/runner_fix_backup_20261003/`。

研究核对：framework §12.4 的同锁、互斥 held-out 和 matched-token 要求保留；Revised proposal 第 3 页明确包含 “wrong phase or temporally shifted window”，本实现只增加显式可追踪的后者。未宣称有成功率提升、负迁移结论或独立人工阶段标注。

## 仍未完成

真实完整 VLA-JEPA + Qwen LoRA + LIBERO smoke、多任务/多 seed 对照、动态检索缓存生成、服务器部署，以及原生比例 vs 当前缩放的预处理实验。本轮是代码/数据接线验收，不是这些实验的替代品。
