# WorldAgen-TTT 复现材料准备 · 执行交接

> 执行时间：2026-10-09 09:00–09:20（Asia/Shanghai）
> 目标实例：`notebook-ckx`（RUNNING，8×Ascend 910B3）
> 任务范围：**只做材料准备**，未启动任何训练/评测

---

## 0. 实例上下文（本次核对）

| 字段 | 值 |
|---|---|
| 实例名 / ID | `notebook-ckx` / `9b6ac857-0247-48be-930e-e02a99378e2c` |
| 状态 | **RUNNING** |
| 规格 | `modelarts.bm.arm.192u.npu.8snt9b2`（8×Ascend 910B3，64GB HBM/卡） |
| 镜像 | `pytorch_2.7.1-cann_8.3.rc1-py_3.11-hce_2.0.2509-aarch64-snt9b` |
| 架构 | **aarch64** |
| Region / Project / Workspace | `cn-southwest-2` / `<CLOUD_PROJECT_ID>` / `0` |
| SFS | `a7e9c91c-bd38-11f1-a23f-fa16445a2e80` → 挂载 `/home/ma-user/work`（4.8T，已用 1.3T） |
| 个人边界 | `/home/ma-user/work/<USER>/` |
| NPU 占用 | **0–7 全空闲**（选它的原因） |

### 为什么不用 `robottt` / `notebook-v3tf2`

- `robottt`（`9b6ac857-d68f-...5764`）：**STOPPED**，需启动授权，未启动。
- `notebook-v3tf2`（`9b6ac857-e70a-...3323`）：RUNNING，但**已有约 20 个用户自己的进程在跑**
  `code/t3vf_paper_20261005_v1/T3VF/`，占用 NPU 0/1/2（28.5/43.9/44.0 GB），最早进程已跑 4h41m。
  → 不干扰，改用同 SFS 的 `notebook-ckx`（两实例挂载同一 SFS，材料互通）。

---

## 1. 已完成材料（全部在 SFS，两实例互通）

**项目根**：`/home/ma-user/work/<USER>/code/worldagen_20261009/`

| 项目 | 路径 | 状态 |
|---|---|---|
| 源码 | `code/WorldAgen/` | ✅ commit `1b66dabda8264576f737afa25daae3d42db2cbfb`（main, grafted），53 tracked files，91MB |
| 权重（原始下载） | `checkpoints/hf_download/` | ✅ 3.1GB，6/6 文件 |
| 权重（WorldAgen 期望布局） | `checkpoints/{vit_mae,libero_traj7_len_1img_3act,scratch_qwen_16win_1img_5act}/` | ✅ 软链就位，已验证可读 |
| 独立环境 | `/home/ma-user/work/<USER>/tools/worldagen-npu-env` | ✅ venv，python 3.11.10，torch_npu 2.7.1，8 卡可见 |
| 日志 | `logs/` | dl_ckpt.log（下载完成）、pip_install.log（进行中） |

### 权重明细（HF `MLL-Lab/worldagen`，公开，非 gated）

| 文件 | 字节数 | 用途 |
|---|---:|---|
| `mae/mae_pretrain_vit_base.pth` | 343,249,461 | MAE 预训练 ViT-B backbone（CALVIN/LIBERO 共用） |
| `libero/libero_traj7_len_1img_3act/38.pth` | 1,490,125,586 | LIBERO-10 预训练 checkpoint |
| `calvin/scratch_qwen_16win_1img_5act/16.pth` | 1,490,168,210 | CALVIN ABC-D 预训练 checkpoint |
| `networkx/networkx.zip` | 3.0MB | CALVIN 用的 networkx 兼容修复 |

下载方式：服务器直连 `HF_ENDPOINT=https://hf-mirror.com`，2m30s 完成，约 15MB/s。

---

## 2. 服务器环境（notebook-ckx 实测）

- Python：`/home/ma-user/anaconda3/envs/PyTorch-2.7.1/bin/python3` = 3.11.10
- **CPU 版 torch**：`torch 2.7.1+cpu` + `torch_npu 2.7.1`，`torch.npu.is_available()=True`，`device_count=8`
- 系统已具备：transformers 4.53.1、peft 0.14.0、timm 1.0.9、numpy 1.26.4、h5py、omegaconf、matplotlib、tensorboard、easydict、cloudpickle
- **缺**：moviepy、einops_exts、ftfy、loralib、wandb、gdown、flamingo_pytorch、robosuite、mujoco、gym
- **无 CUDA / nvidia-smi**（预期）
- **EGL 可用**：`/usr/lib64/libEGL.so.1`、`libEGL_mesa.so.0` → MuJoCo 无头渲染有基础
- tmux 3.5a：`/home/ma-user/work/<USER>/tools/tmux-env/bin/tmux`（✅ 可用）
- 网络：github 200、hf-mirror 200、pip 内网源（`pip.modelarts.private.com:8888`，44MB/s）

### 环境构建模式（沿用仓库既有惯例）

所有历史环境（`t3vf-npu-env` / `metattt-npu-env` / `robottt-eval-env`）均为：

```
/home/ma-user/anaconda3/envs/PyTorch-2.7.1/bin/python -m venv --system-site-packages <tools>/<name>-env
```

`worldagen-npu-env` 采用同一模式，继承 base 的 torch_npu，避免重装 NPU 版 torch。

---

## 3. 可直接复用的既有资源（无需重复下载）

| 资源 | 路径 | 说明 |
|---|---|---|
| LIBERO 源码树 | `datasets/libero_original_20261005/` | 含 `libero/` 包、`configs/`、`lifelong/`、`setup.py` → 可 `pip install -e` |
| LIBERO 数据集（LeRobot 格式） | `datasets/fastwam_libero_20261004/` | `libero_{10,goal,object,spatial}_no_noops_lerobot` |
| LIBERO 配置 | `datasets/libero_cfg_sr69/` | |
| 历史 tmux 环境 | `tools/tmux-env/` | tmux 3.5a 已验证 |

⚠️ **格式待核对**：WorldAgen 期望的是 LIBERO 原始 HDF5/RLDS 数据，经 `utils/convert_libero_per_step.py` 转换为逐 step 格式。
现有 `fastwam_libero_*` 是 **LeRobot 格式**，与 WorldAgen 的 `--root_dir` 期望**可能不兼容**，需要核对或重新下载原始 LIBERO 数据集。

---

## 4. ⚠️ 核心风险：CUDA → 昇腾 NPU 适配

**WorldAgen 是纯 CUDA 项目，本机只有昇腾 NPU。这是复现的主要工作量。**

### 4.1 证据（本地已扫描）

- `requirements.txt` 钉死 `torch==2.2.0+cu121`、`torchvision==0.17.0+cu121`、`torchaudio==2.2.0+cu121`
- `test_time_training/ttt.py:281`：`self.device = 'cuda'`（**硬编码，TTT 主路径**）
- `utils/distributed_utils.py:151-156`：`device = "cuda:%d" % args.local_rank` / `torch.cuda.set_device(device)`
- `eval_libero.py:132`：`device_id = args.rank % torch.cuda.device_count()`
- `utils/distributed_utils.py:120,131` 与 `eval_libero.py:175`：硬设 `NCCL_BLOCKING_WAIT`
- 扫描命中量：`ttt.py` 30 处、`model.py` 20 处、`train_utils.py` 22 处、`qwen3.py` 11 处、`distributed_utils.py` 10 处、`eval_libero.py` 9 处、`train_libero.py` 8 处 —— **合计 100+ 处**

### 4.2 适配清单（预估）

| 项 | 现状 | 需改为 |
|---|---|---|
| 设备字符串 | `cuda` / `cuda:%d` | `npu` / `npu:%d` |
| 设备切换 | `torch.cuda.set_device` | `torch.npu.set_device` |
| 计数 | `torch.cuda.device_count()` | `torch.npu.device_count()` |
| 随机种子 | `torch.cuda.manual_seed[_all]` | `torch.npu.manual_seed[_all]` |
| 分布式后端 | `nccl` + `NCCL_*` | `hccl` + `HCCL_*` |
| 混合精度 | CUDA AMP | NPU AMP（`torch_npu.npu.amp`） |
| 算子 | 个别 CUDA-only op | 需替换或 `torch_npu` 原生 |

**做法建议**：不改上游源码，改为**加载前注入兼容垫片**（`sitecustomize` 或 `import` 前置的 `npu_compat.py`），
把 `torch.cuda` 命名空间 alias 到 `torch.npu`，再对少数 API 差异做补丁。这样保留上游可对照性，且可回滚。

### 4.3 其他待验证项

- `flamingo_pytorch` / `openai CLIP` 在 aarch64 上的安装与编译
- LIBERO 依赖链 `robosuite==1.4.0 + robomimic==0.2.0 + mujoco + bddl==1.0.1 + gym==0.25.2` 在 aarch64 的 wheel 可用性
- MuJoCo EGL 在昇腾容器内的实际渲染（库存在，但需实机验证）
- 数据集格式匹配（见 §3）

---

## 5. 当前状态与下一步

### 状态

| 项 | 状态 |
|---|---|
| 代码 | ✅ 就位 |
| 权重 | ✅ 就位（含 WorldAgen 期望布局） |
| 隔离环境骨架 | ✅ venv 建成，torch_npu 可用 |
| 依赖安装 | ⏳ 后台进行中（moviepy/einops_exts/ftfy/loralib/wandb/gdown/flamingo_pytorch） |
| LIBERO 安装 | ⬜ 未做（源码现成，需装 robosuite/mujoco 链） |
| 数据集 | ⬜ 未做（需核对格式） |
| NPU 适配垫片 | ⬜ 未做 |

### 待用户决策

1. **复现目标**：只跑 TTT 评测（LoRA，论文称 4090 上 2min/场景），还是也要完整训练？
2. **是否做 NPU 适配移植**：这是 100+ 处 CUDA 引用的移植工作，非零成本。
3. **实例选择**：本次用 `notebook-ckx`（空闲）；若改用 `notebook-v3tf2`，需确认其上 T3VF 任务是否继续占用 0/1/2 卡。

### 未启动项（明确声明）

- 未启动任何训练或评测进程
- 未停止、修改任何实例
- 未触碰 `robottt`、`notebook-v3tf2` 上的既有任务
- 未安装 LIBERO / robosuite / mujoco


---

## 2026-10-09 续接补记：单卡适配与实际运行

截至 2026-10-09 10:28（Asia/Shanghai），原材料准备状态已更新：真实 EGL 渲染、NPU 前向/LoRA 更新、12 步真实环境闭环均已通过；受控长 pilot 已运行，PID 1615179，物理 NPU 0，tmux `worldagen-npu-pilot-20261009`，最多 3 小时。当前为第二个初始状态的基线评估；第一个初始状态已在第 486 步成功。未声称长试验完成。

**重要修正**：公开上游缺失 `test_time_training/ttt_libero.py`，当前是明确标注的重建工程 pilot，不是严格官方论文复现。另补齐了 CLIP 权重、私人 Mesa/LLVM 软件渲染驱动，并绕过 Numba JIT 段错误。没有修改上游源码原件、系统 Torch 或 v3tf2 任务。

最新证据、命令、科学边界与续接说明：`E:\VS Code\embodied AI\C500\VLA-JEPA\docs\worldagen_npu_20261009\handoff.md`。远端副本：`/home/ma-user/work/<USER>/code/worldagen_20261009/adaptation/REPRO_STATUS_20261009.md`。上方保留为首次准备的历史记录。
