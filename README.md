# TronCamp Mani — ACT-based Bimanual Manipulation

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/)

**TronCamp Mani** 是一个基于 [Action Chunking Transformer (ACT)](https://arxiv.org/abs/2304.13705) 的双臂机器人操作竞赛方案，在 [RoboTwin](https://robotwin.limxdynamics.com/) 仿真平台上完成四个赛道的灵巧操作任务。

## 🏆 赛道与成绩

| 赛道 | 任务 | 成功率 | 说明 |
|------|------|--------|------|
| **T1** | 调整瓶子 (adjust_bottle) | 51% | 单臂精调位姿 |
| **T2** | 抓取滚筒 (grab_roller) | 52–55% | 双臂协同抓取 |
| **T3** | 双碗堆叠 (stack_bowls_two) | **62%** | 层层堆叠两碗 |
| **T4** | 三碗堆叠 (stack_bowls_three) | 持续优化 | 难度最高的三层堆叠 |

## 📐 方案概览

- **统一架构**：四赛道共用同一 ACT (CVAE + DETR) 模型，仅任务配置不同
- **多模态输入**：3 路相机 (cam_high / cam_right_wrist / cam_left_wrist) + 16 维本体状态 (双臂 14 关节 + 2 夹爪)
- **动作预测**：时序 chunk 预测 + temporal aggregation 闭环推理
- **训练**：500 条专家轨迹 (scripted policy + 运动规划) → L1 reconstruction + KL regularization
- **参数量**：~84M (ResNet18 backbone + 4-layer encoder + 7-layer decoder)

详细技术方案见 [TECHNICAL_DESIGN.md](./TECHNICAL_DESIGN.md)。

## 🚀 快速开始

### 环境要求

- Python 3.10
- PyTorch ≥ 2.0 (CUDA 12.x)
- NVIDIA GPU (≥ 8 GB VRAM)
- RoboTwin 仿真平台 (按 [官方文档](https://robotwin.limxdynamics.com/) 安装)

```bash
# 安装依赖
pip install -r script/requirements.txt

# 安装 DETR 子模块
cd policy/ACT/detr && pip install -e . && cd ../../..
```

### 数据处理

```bash
# 从 HDF5 episode 文件生成训练数据集
cd policy/ACT
bash process_data.sh
```

### 训练

```bash
# T4 三碗堆叠 (以 chunk50 + kl8 为例)
cd policy/ACT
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

训练关键参数：
| 参数 | 作用 | 推荐取值范围 |
|------|------|-------------|
| `--chunk_size` | 动作预测窗口长度，越小响应越快 | 40–80 |
| `--kl_weight` | KL 正则权重，平衡多样性与精度 | 8–15 |
| `--num_epochs` | 训练总 epoch | 6000–10000 |
| `--temporal_agg` | 推理时闭环聚合 (T4 必开) | flag |

### 本地评测

```bash
# 在项目根目录运行
python starter/eval_local.py --track T4 \
  --ckpt-dir ./external/robotwin_local/policy/ACT/act_ckpt/act-stack_bowls_three/stack_bowls_three_500ep_chunk50_kl8 \
  --temporal-agg
```

### 提交

```bash
export TRONCAMP_TOKEN="your-token"
python submit/submit.py --track T4 \
  --ckpt ./external/robotwin_local/policy/ACT/act_ckpt/act-stack_bowls_three/stack_bowls_three_500ep_chunk50_kl8/policy_best.ckpt \
  --code-dir ./external/robotwin_local
```

## 📁 仓库结构

```
├── policy/ACT/              # ACT 策略核心代码
│   ├── imitate_episodes.py  # 训练主脚本
│   ├── act_policy.py        # ACT 模型 (CVAE + DETR)
│   ├── deploy_policy.py     # 推理部署
│   ├── process_data.py      # 数据预处理
│   ├── record_sim_episodes.py # 专家数据采集
│   ├── detr/                # DETR 编解码器
│   └── *.yml                # 推理/训练配置
├── recipes/
│   ├── eval/                # 官方评测内核
│   │   ├── run_act_eval.py  # 评测主入口
│   │   ├── graded_score.py  # T4 分层评分
│   │   └── act_contract.py  # 评测契约
│   └── train/               # 训练辅助脚本
├── starter/
│   ├── eval_local.py        # 本地评测包装
│   └── watch_rollout.py     # 单条 rollout 检查
├── submit/
│   └── submit.py            # 提交 CLI
├── script/                  # 数据采集与工具脚本
├── task_config/             # 任务配置 YAML
├── TECHNICAL_DESIGN.md      # 完整技术设计文档
└── external/robotwin_local/ # RoboTwin 原始目录结构
```

## 📄 许可证

本项目代码基于 MIT 许可证开源。DETR 子模块保留其原始许可证。

## 🙏 致谢

- [ACT: Action Chunking Transformers](https://github.com/tonyzhaozh/act) — 核心算法
- [DETR](https://github.com/facebookresearch/detr) — Transformer 编解码器
- [RoboTwin](https://robotwin.limxdynamics.com/) — 仿真平台
- TronCamp 主办方 — 竞赛组织与评测平台
