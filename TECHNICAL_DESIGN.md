# TronCamp Mani — 技术设计文档

> **版本**: v1.0 | **日期**: 2026-07-21 | **竞赛**: TronCamp Mani 四赛道操作任务

---

## 目录

1. [问题定义](#1-问题定义)
2. [方法概述](#2-方法概述)
3. [模型架构](#3-模型架构)
4. [数据采集](#4-数据采集)
5. [训练策略](#5-训练策略)
6. [推理与闭环控制](#6-推理与闭环控制)
7. [赛道适配与参数调优](#7-赛道适配与参数调优)
8. [评测体系](#8-评测体系)
9. [可复现指南](#9-可复现指南)
10. [实验结果与分析](#10-实验结果与分析)

---

## 1. 问题定义

TronCamp Mani 包含四个双臂机器人操作任务，难度递进：

| 赛道 | 任务 | 动作空间 | 评分方式 | 关键难度 |
|------|------|----------|----------|----------|
| T1 | 调整瓶子 | 7-DoF 双臂 | binary SR | 单步精调 |
| T2 | 抓取滚筒 | 7-DoF 双臂 | binary SR | 协同抓取 |
| T3 | 双碗堆叠 | 7-DoF 双臂 | binary SR | 两层堆叠精度 |
| T4 | 三碗堆叠 | 7-DoF 双臂 | **graded** (0, 1/3, 2/3, 1 → ×100) | 三层堆叠 + 误差累积 |

每个任务共享相同的机器人本体（双臂 7+7 关节 + 2 夹爪 = 16 维动作空间）和 3 路相机视角。T4 的评分是分层的——每成功叠放一层得 1/3 分，三层叠满得满分——这要求策略不仅能完成任务，还要在长时序内保持精度。

### 核心挑战

1. **长时序依赖**: T4 需在 ~1000 步内顺序完成 3 次抓取-放置，步与步之间存在强因果依赖
2. **高精度要求**: graded 评分的 xy 容差仅 4cm，z 容差 2cm
3. **闭环漂移 (compounding error)**: 模仿学习固有的分布偏移问题在长时序中加剧
4. **样本效率**: 专家数据仅 500 条，每条约 20 秒 (1000 步 × 0.02s DT)

---

## 2. 方法概述

我们采用 **Action Chunking Transformer (ACT)** 作为统一的策略建模框架。ACT 是一种基于 CVAE 的模仿学习算法，核心思想是：

- **动作分块**: 一次预测未来 $C$ 步动作 (chunk)，减少高频重规划的计算开销
- **时序聚合 (temporal aggregation)**: 推理时对多步预测加权平均，实现隐式闭环
- **CVAE 结构**: 训练时用编码器 (encoder) 将专家动作编码为隐变量，推理时从先验采样

$$
\mathcal{L} = \underbrace{\frac{1}{N_{\text{valid}}} \sum_{i} |a_i - \hat{a}_i|}_{\text{L1 reconstruction}} + \lambda_{\text{KL}} \cdot \underbrace{D_{\text{KL}}(q(z|x,a) \| p(z|x))}_{\text{KL regularization}}
$$

其中 $\lambda_{\text{KL}}$ 控制 latent space 的"创造力"约束强度——越小则策略越模仿专家，越大则策略越从先验出发（更鲁棒但可能偏离专家）。

---

## 3. 模型架构

### 3.1 整体结构

```
┌─────────────────────────────────────────────────────┐
│                    ACT Policy                        │
│                                                      │
│  ┌──────────────┐   ┌──────────────┐   ┌──────────┐ │
│  │ cam_high     │   │ cam_right    │   │ cam_left │ │
│  │ (480×640×3)  │   │ (480×640×3)  │   │wrist     │ │
│  └──────┬───────┘   └──────┬───────┘   └────┬─────┘ │
│         │                  │                │        │
│         ▼                  ▼                ▼        │
│  ┌─────────────────────────────────────────────┐     │
│  │         ResNet18 (shared weights)            │     │
│  │         → feature vectors                    │     │
│  └──────────────────────┬──────────────────────┘     │
│                         │                             │
│         ┌───────────────┼───────────────┐             │
│         ▼               ▼               ▼             │
│  ┌──────────────────────────────────────────┐        │
│  │        Transformer Encoder (4 layers)     │        │
│  │        + Positional Encoding (sine)       │        │
│  └──────────────────┬───────────────────────┘        │
│                     │                                 │
│         ┌───────────┴───────────┐                     │
│         ▼                       ▼                     │
│  ┌─────────────┐        ┌─────────────┐              │
│  │  CVAE        │        │  16-dim     │              │
│  │  Encoder     │        │  qpos        │              │
│  │  (train only)│        │  (proprio)   │              │
│  └──────┬──────┘        └──────┬──────┘              │
│         │                      │                      │
│         ▼                      ▼                      │
│  ┌──────────────────────────────────────────┐        │
│  │     Transformer Decoder (7 layers)        │        │
│  │     num_queries = chunk_size              │        │
│  └──────────────────┬───────────────────────┘        │
│                     │                                  │
│                     ▼                                  │
│  ┌──────────────────────────────────────┐            │
│  │  Action Chunk: C × 16                │            │
│  │  (未来 C 步动作预测)                    │            │
│  └──────────────────────────────────────┘            │
└─────────────────────────────────────────────────────┘
```

### 3.2 关键超参数

| 参数 | 值 | 说明 |
|------|-----|------|
| backbone | ResNet18 (ImageNet pretrained) | 视觉特征提取 |
| hidden_dim | 512 | Transformer 隐层维度 |
| dim_feedforward | 3200 | FFN 中间维度 |
| enc_layers | 4 | 编码器层数 |
| dec_layers | 7 | 解码器层数 |
| nheads | 8 | 多头注意力头数 |
| dropout | 0.1 | Dropout 率 |
| position_embedding | sine | 正弦位置编码 |
| num_queries | = chunk_size | 解码器查询数 |
| 总参数量 | **83.92M** | — |

### 3.3 输入编码

**视觉输入** (3 路相机):

```python
# utils.py L53-55
# JPEG 编码存储，解码回 (H, W, 3) uint8
img = cv2.imdecode(np.frombuffer(raw_bytes, np.uint8), cv2.IMREAD_COLOR)
# → ResNet18 → feature vector
```

**本体感知输入** (16 维状态):

```python
# deploy_policy.py L21-22
qpos = (
    observation["joint_action"]["left_arm"]     # 7
    + [observation["joint_action"]["left_gripper"]]   # 1
    + observation["joint_action"]["right_arm"]    # 7
    + [observation["joint_action"]["right_gripper"]]  # 1
)  # = 16
```

两臂各 7 关节: `[proximal_pitch, proximal_roll, proximal_yaw, elbow, wrist_yaw, wrist_pitch, wrist_roll]`。

---

## 4. 数据采集

### 4.1 采集管线

```
┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│  Seed Search  │ → │   Replay     │ → │  Process     │
│  (运动规划)    │    │  (录 HDF5)    │    │  (JPEG+pad)  │
└──────────────┘    └──────────────┘    └──────────────┘
```

1. **Seed Search** (`script/collect_data.py`): 遍历随机种子，用 CuRobo 运动规划器生成轨迹，筛选 `plan_success=True` 且 `check_success=True` 的种子
2. **Replay**: 用筛选出的种子 replay，`save_data=True` 记录观测 → 写入 HDF5
3. **Processing** (`policy/ACT/process_data.py`): 将原始图像 JPEG 编码 + 零填充对齐，生成 `processed_data/` 目录

### 4.2 数据集规格

| 任务 | Episode 数 | Episode 长度 | 步长 (DT) | 总步数 |
|------|-----------|-------------|-----------|--------|
| T1 adjust_bottle | 200 | 1000 | 0.02s | 200K |
| T2 grab_roller | 200 | 1000 | 0.02s | 200K |
| T3 stack_bowls_two | 400 | 1000 | 0.02s | 400K |
| T4 stack_bowls_three | **500** | 1000 | 0.02s | **500K** |

### 4.3 数据存储格式

HDF5 结构:
```
episode_N.hdf5/
├── action/            (T, 16) float
├── observations/
│   ├── qpos/         (T, 16) float
│   ├── left_arm_dim/ (T,)  float
│   ├── right_arm_dim/(T,)  float
│   └── images/
│       ├── cam_high/        (T, max_jpeg_bytes) uint8 — JPEG 零填充
│       ├── cam_left_wrist/  (T, max_jpeg_bytes) uint8
│       └── cam_right_wrist/ (T, max_jpeg_bytes) uint8
```

JPEG 零填充设计: 每帧编码后不等长 → `ljust` 填充到 batch 内最大长度 → 训练时 `imdecode(frombuffer(...))` 恢复。该设计在不依赖外部视频编码器的前提下实现高效 IO。

---

## 5. 训练策略

### 5.1 损失函数

```python
# act_policy.py L45-49
loss_dict["l1"]   = F.l1_loss(action_pred, action_gt)   # 仅非 pad 位置
loss_dict["kl"]   = total_kld.sum(1).mean(0, True)       # batch 维 sum 后 mean
loss_dict["loss"] = l1 + kl * kl_weight                   # 加权组合
```

- **L1 loss**: 在动作空间直接监督，对非 padding 位置取均值
- **KL loss**: 约束 latent 分布接近先验，避免 CVAE 坍塌

### 5.2 训练配置

| 参数 | 值 | 说明 |
|------|-----|------|
| 优化器 | AdamW | 分 backbone / non-backbone 两组 lr |
| lr (backbone) | 1e-5 | 预训练权重，小学习率 |
| lr (其他) | 5e-5 | — |
| weight_decay | 1e-4 | — |
| batch_size | 8 | — |
| 学习率调度 | 无 (constant) | `lr_drop` 硬编码但未启用 |

### 5.3 检查点策略

```
save_freq = 2000  →  每 2000 epoch 保存 policy_epoch_{N}_seed_0.ckpt
每个 epoch      →  覆盖写入 policy_last.ckpt
训练结束        →  保存 policy_best.ckpt (最小 val loss epoch)
                      + policy_epoch_{best_epoch}_seed_0.ckpt
```

**提交时**: `submit.py` 将任意指定的 `.ckpt` 文件自动重命名为 `policy_last.ckpt` 打包上传 → **无需手动改名**，交哪个评哪个。

### 5.4 训练命令参考

```bash
# T4 三碗堆叠
python imitate_episodes.py \
  --task_name sim-stack_bowls_three-stack_bowls_three_500ep-500 \
  --ckpt_dir ./act_ckpt/act-stack_bowls_three/stack_bowls_three_500ep_chunk50_kl8 \
  --policy_class ACT \
  --kl_weight 8 \
  --chunk_size 50 \
  --hidden_dim 512 \
  --dim_feedforward 3200 \
  --lr 5e-5 \
  --num_epochs 6000 \
  --seed 0 \
  --batch_size 8 \
  --state_dim 16 \
  --temporal_agg \
  --save_freq 2000
```

---

## 6. 推理与闭环控制

### 6.1 Temporal Aggregation

推理时核心的闭环机制 (来自 `imitate_episodes.py` L269-310):

```python
# 伪代码
all_time_actions = zeros(max_timesteps, max_timesteps + chunk_size, 16)

for t in range(max_timesteps):
    if temporal_agg:
        query_frequency = 1  # 每步都查询 policy
        action_chunk = policy.forward(obs)  # shape: (chunk_size, 16)
        all_time_actions[t, t:t+chunk_size] = action_chunk

        # 指数衰减加权平均
        actions_for_step_t = all_time_actions[:, t]  # 所有对该步的预测
        k = 0.01  # 衰减系数
        weights = exp(-k * arange(len(actions_for_step_t)))
        weights /= weights.sum()
        final_action = (actions_for_step_t * weights).sum(axis=0)
    else:
        # 无 temporal_agg: 每 chunk_size 步查一次，直接取
        ...
```

**关键设计**:
- `query_frequency = 1`: 有 temporal_agg 时每步都重查询，实现真正的闭环
- `k = 0.01`: 指数衰减系数，越早的预测权重越低，最近预测权重最高
- 本质是 **多步预测的加权平滑**，既保留了 chunk 的规划前瞻性，又通过高频重查询注入最新观测

### 6.2 部署配置

```yaml
# deploy_policy.yml
kl_weight: 8          # 推理时 latent 采样使用
chunk_size: 80        # 推理时动作 chunk 长度
temporal_agg: true    # 启用时序聚合闭环
hidden_dim: 512
dim_feedforward: 3200
action_dim: 16
camera_names:
  - cam_high
  - cam_right_wrist
  - cam_left_wrist
```

---

## 7. 赛道适配与参数调优

### 7.1 参数搜索历程

| 配置 | chunk_size | kl_weight | epochs | val loss | T4 graded | 分析 |
|------|-----------|-----------|--------|----------|-----------|------|
| chunk60_kl8 | 60 | 8 | 6000 | ~0.050 | ~23 | baseline |
| chunk60_kl10 | 60 | 10 | 6000 | ~0.040 | ~23 | kl↑ 降低 val→SR 未提升 |
| chunk80_kl10 | 80 | 10 | 10000 | **0.036** | ~23 | 更大窗口→val再降→SR仍不变 |
| chunk80_kl15 | 80 | 15 | 10000 | crash@1778 | — | 未完成 |
| chunk50_kl8 | **50** | **8** | 6000 | 训练中 | 待评测 | 当前探索 |

### 7.2 关键发现: Val Loss 与 SR 解耦

三个完成的 T4 训练 (chunk60_kl8 → chunk60_kl10 → chunk80_kl10) 中 val loss 从 0.050 持续降至 0.036，但真实 graded score **始终停留在 ~23**（≈仅稳定叠放 1 层）。

**根因分析**:
1. **Val loss 被 chunk_size 放大了**: 更大的 chunk 意味着 L1 被平均到更多（更平滑的远期）步上，数值自然偏低
2. **compounding error 与 chunk_size 正相关**: chunk 越大 → 单次开环承诺越长 → 漂移越大 → 第 2/3 层崩溃
3. **T3 (chunk50) 成功反直觉**: 同架构、同数据管线、同 temporal_agg，chunk50 在 2 碗 (T3) 上达 62%，而所有 chunk≥60 的尝试在 T4 上均停在 ~23

### 7.3 参数选择策略

**对 T4 的最后训练采用 chunk=50 (对齐 T3 的成功配方) + kl=8 (从 kl10 回调以增加策略对专家数据的拟合度)**，核心理由:

- chunk50 是 T4 上**唯一从未被证伪的取值** (所有失败均在 chunk≥60)
- chunk50 是相邻高相似度任务 (T3, 2碗→3碗) 的**唯一成功配方**
- 减小的 chunk 意味着更快的闭环响应 → 对 compounding error 天然更鲁棒

---

## 8. 评测体系

### 8.1 评测流程

```
eval_local.py (本地包装)
  → run_act_eval.py (官方评测内核)
    → 遍历 100 个 public seed
      → 每个 seed: setup_demo → loop(get_obs → policy.act → take_action → eval_success?)
        → 记录 {success, final_bowls positions}
    → act_contract.py: 计算 sr 和 graded
  → 输出 result.json {sr, n_episodes, graded}
```

### 8.2 T4 Graded 评分

```python
# graded_score.py
ANCHOR_C = (0.0, -0.1)     # 目标堆叠中心 (x, y)
LAYER_HEIGHTS = (0.74, 0.77, 0.81)  # 三层碗目标高度
EPS_XY = 0.04               # xy 容差 4cm
EPS_Z = 0.02                # z 容差 2cm
MIN_LAYER_GAP = 0.01        # 最小层间距

# 评分逻辑:
# 第1层碗: 在 anchor 上方 ±EPS_Z → +1/3
# 第2层碗: 在第1层上方 + MIN_LAYER_GAP ±EPS_Z → +1/3
# 第3层碗: 在第2层上方 + MIN_LAYER_GAP ±EPS_Z → +1/3
# 总 graded ∈ {0, 1/3, 2/3, 1} → ×100 = 榜单分
```

### 8.3 评测配置

| 参数 | 值 | 说明 |
|------|-----|------|
| seeds | 100 (public) | 官方榜用 100 private seed，同分布 |
| repeats | 1 | 与官方评测同口径，单次 rollout |
| step_lim | 1200 | 单 episode 最大步数 |
| DT | 0.02s | 仿真步长 |
| render_freq | 0 | 评测不渲染 (速度优先) |

---

## 9. 可复现指南

### 9.1 环境搭建

```bash
# 1. 安装 RoboTwin 仿真平台
# 参考: https://robotwin.limxdynamics.com/

# 2. 创建 conda 环境
conda create -n troncamp_env python=3.10
conda activate troncamp_env

# 3. 安装依赖
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -r script/requirements.txt

# 4. 安装 DETR
cd policy/ACT/detr
pip install -e .
cd ../../..

# 5. 下载资产文件
bash external/robotwin_local/script/_download_assets.sh
```

### 9.2 数据准备

```bash
# 生成专家演示数据
cd external/robotwin_local
bash collect_data.sh  # 按 task_config/*.yml 配置采集
cd ../..

# 预处理为训练格式 (positional args: task_name task_config expert_data_num)
cd policy/ACT
python process_data.py stack_bowls_three stack_bowls_three_500ep 500
```

### 9.3 训练复现

```bash
cd policy/ACT

# T1: 调整瓶子
python imitate_episodes.py \
  --task_name sim-adjust_bottle-adjust_bottle_200ep-200 \
  --ckpt_dir ./act_ckpt/act-adjust_bottle/adjust_bottle_200ep \
  --policy_class ACT --kl_weight 10 --chunk_size 50 \
  --hidden_dim 512 --dim_feedforward 3200 --lr 5e-5 \
  --num_epochs 6000 --seed 0 --batch_size 8 --state_dim 16

# T2: 抓取滚筒
python imitate_episodes.py \
  --task_name sim-grab_roller-grab_roller_200ep-200 \
  --ckpt_dir ./act_ckpt/act-grab_roller/grab_roller_200ep \
  --policy_class ACT --kl_weight 10 --chunk_size 50 \
  --hidden_dim 512 --dim_feedforward 3200 --lr 5e-5 \
  --num_epochs 6000 --seed 0 --batch_size 8 --state_dim 16

# T3: 双碗堆叠 (最佳 62%)
python imitate_episodes.py \
  --task_name sim-stack_bowls_two-stack_bowls_two_400ep-400 \
  --ckpt_dir ./act_ckpt/act-stack_bowls_two/stack_bowls_two_400ep_chunk50_kl10 \
  --policy_class ACT --kl_weight 10 --chunk_size 50 \
  --hidden_dim 512 --dim_feedforward 3200 --lr 5e-5 \
  --num_epochs 6000 --seed 0 --batch_size 8 --state_dim 16

# T4: 三碗堆叠
python imitate_episodes.py \
  --task_name sim-stack_bowls_three-stack_bowls_three_500ep-500 \
  --ckpt_dir ./act_ckpt/act-stack_bowls_three/stack_bowls_three_500ep_chunk50_kl8 \
  --policy_class ACT --kl_weight 8 --chunk_size 50 \
  --hidden_dim 512 --dim_feedforward 3200 --lr 5e-5 \
  --num_epochs 6000 --seed 0 --batch_size 8 --state_dim 16 \
  --temporal_agg --save_freq 2000
```

### 9.4 评测与提交

```bash
# 本地评测 (在项目根目录运行)
cd /root/troncamp-mani
python starter/eval_local.py --track T4 \
  --ckpt-dir ./external/robotwin_local/policy/ACT/act_ckpt/act-stack_bowls_three/stack_bowls_three_500ep_chunk50_kl8 \
  --temporal-agg

# 提交 (选取最佳 ckpt)
export TRONCAMP_TOKEN="your-team-token"
python submit/submit.py --track T4 \
  --ckpt ./external/robotwin_local/policy/ACT/act_ckpt/act-stack_bowls_three/stack_bowls_three_500ep_chunk50_kl8/policy_best.ckpt \
  --code-dir ./external/robotwin_local
```

### 9.5 硬件要求

| 资源 | 最低要求 | 推荐配置 |
|------|----------|----------|
| GPU | 8 GB VRAM | 24 GB (RTX 4090) |
| RAM | 16 GB | 32 GB |
| 磁盘 | 50 GB | 100 GB (含数据) |
| 训练时间 (单次 T4) | ~13h (6000ep @ 8s/it) | — |

---

## 10. 实验结果与分析

### 10.1 四赛道成绩

| 赛道 | 最佳 SR | 配置 | 提交编号 |
|------|---------|------|----------|
| T1 | 51% | chunk50 + kl10 | #334 |
| T2 | 52–55% | chunk60 + kl10 | #361 |
| T3 | **62%** | chunk50 + kl10 + 400ep | #424 |
| T4 | 优化中 | chunk50 + kl8 (训练中) | #700 |

### 10.2 关键发现

1. **统一架构可行**: 同一 ACT 模型 + 仅调 chunk_size/kl_weight 即可覆盖所有赛道
2. **T3→T4 的难度跳跃远超线性**: 从 2 碗到 3 碗，不仅是多叠一层，compounding error 导致整体策略可靠性指数下降
3. **Chunk size 是 T4 的决定性参数**: 证据指向 chunk≤50 能对齐 T3 的成功模式，而 chunk≥60 导致不可恢复的漂移
4. **Temporal aggregation + k=0.01 可能是次优的**: 固定衰减系数 k=0.01 (硬编码) 未针对 T4 长时序优化——这是一个零训练成本的推理侧待探索变量

### 10.3 未来改进方向

1. **Temporal agg 的 k 调优**: 增大 k → 更快响应 → 可能缓解 compounding error。零训练成本，可通过 eval 遍历
2. **Data augmentation**: 注入噪声 (随机状态扰动) 模拟 compounding error 状态 → 扩大专家覆盖域
3. **DAgger-style 在线学习**: 用当前策略 rollout 失败轨迹 → 人工标注 → 加入训练集迭代
4. **Multi-step 奖励函数**: 将 graded score 的中间层信息作为训练信号 (如辅助回归目标)

---

## 附录

### A. 硬编码常量速查

| 常量 | 值 | 文件 | 行号 |
|------|-----|------|------|
| state_dim | 16 | imitate_episodes.py | L82 |
| backbone | resnet18 | imitate_episodes.py | L84 |
| enc_layers | 4 | imitate_episodes.py | L86 |
| dec_layers | 7 | imitate_episodes.py | L87 |
| nheads | 8 | imitate_episodes.py | L88 |
| temporal_agg k | 0.01 | imitate_episodes.py | L306 |
| DT | 0.02 | constants.py | L12 |
| T4 step_lim | 1200 | _eval_step_limit.yml | — |
| T4 episode_len | 1000 | SIM_TASK_CONFIGS.json | — |

### B. 提交记录 (token: JKNUSQ)

| 提交编号 | 赛道 | 配置 | 状态 |
|----------|------|------|------|
| #334 | T1 | chunk50+kl10 | 已评测 |
| #361 | T2 | chunk60+kl10 | 已评测 |
| #424 | T3 | chunk50+kl10+400ep | 已评测 |
| #488 | T4 | chunk60+kl8 | 已评测 |
| #700 | T4 | chunk80+kl10 best ckpt | 排队中 |

### C. 参考文献

1. Zhao, T., et al. "Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware." RSS 2023. ([ACT paper](https://arxiv.org/abs/2304.13705))
2. Carion, N., et al. "End-to-End Object Detection with Transformers." ECCV 2020. ([DETR paper](https://arxiv.org/abs/2005.12872))
3. RoboTwin 官方文档: https://robotwin.limxdynamics.com/
