# 校园突发公共卫生事件应急物资调配：规则启发式与深度强化学习的策略比较

本仓库是一篇实证论文的复现代码与结果，包含：

- 一个 Gymnasium 风格的应急物资调配模拟环境（5 个功能分区 + 中央仓库）；
- 两类规则基线（静态均分预置、贪婪调配）；
- 两类学习型策略（分解式表格 Q-learning、PPO）；
- 主实验、参数迁移、信号漏报、消融、行为分析等全套实验脚本与结果；
- 论文表格与图表的生成脚本。

## 环境

Python 3.13（本包全部训练与评估均在 3.13.12 下完成），依赖见 `requirements.txt`：

```bash
pip install -r requirements.txt
```

主要版本：Stable-Baselines3 2.9.2、PyTorch 2.15.0（CPU）、Gymnasium 1.4.0、NumPy 2.5.3。

模型文件不内嵌任何代码对象（学习率调度用 `LinearSchedule`），因此可跨 Python 小版本加载。

## 复现流程

按顺序执行，全部结果写回本目录。全流程在 8 核 CPU 上约 45 分钟。

```bash
python bc_pretrain.py        # 1. 行为克隆预训练 → Train Models/bc_policy.zip
python train_ppo.py          # 2. PPO 训练：5 种子 × 350k 步 → Train Models/ppo_seed*.zip
python run_main.py           # 3. 主实验 → results_main.json + results_main_episodes.npz
python run_transfer.py       # 4. 参数迁移 → results_transfer.json
python run_robustness.py     # 5. 信号漏报 → results_robustness.json
python run_ablation.py       # 6. 规则加成消融 → results_ablation.json
python retrain_extremes.py   # 7. 需求两端重训 → results_extremes.json
python retrain_weights.py    # 8. 成本权重重训 → results_weights.json
python run_supplement.py     # 9. BC 基线与配对检验 → results_supplement.json
python analyze_behavior.py   # 10. 行为轨迹 → behavior_trace.json
python make_tables.py         # 11. 论文表格 → ../Tables/*.csv（默认路径，可用 --out 指定）
python make_figures.py        # 12. 论文图表 → ../Figures/*.tiff|pdf（默认路径，可用 --out 指定）
```

> 本仓库为投稿包 `04 Code and Data` 目录的公开同步副本；在投稿包结构中，
> 第 11/12 步用 `--out "../03 Tables"` 与 `--out "../02 Figures"` 分别写入
> `03 Tables/` 与 `02 Figures/`，其余步骤完全相同。

`bc_pretrain.py` 必须最先运行：`train_ppo.py` 会读取 `Train Models/bc_policy.zip`
做热启动，文件不存在时将从零训练，结果不可比。

## 文件说明

| 文件 | 内容 |
|------|------|
| `campus_env.py` | 模拟环境：泊松需求 × 疫情曲线 × 两波爆发；转运延迟 1 天；奖励 = −(缺口 + w × 人力成本) |
| `policies.py` | 规则基线：静态均分预置、贪婪就近调配、贪婪调配（去确认加成，调优基线） |
| `qlearning.py` | 分解式表格 Q-learning（每区独立动作值函数） |
| `evaluate.py` | 统一评估协议与统计量汇总 |
| `stats.py` | 配对 t 检验与描述统计（不依赖 scipy） |
| `train_ppo.py` | PPO 训练（同时被 `retrain_extremes.py`、`retrain_weights.py` 复用） |
| `run_main.py` | 主实验：5 策略 × 100 回合（含调优基线） |
| `run_transfer.py` | 参数迁移：固定策略、不重训 |
| `run_robustness.py` | 监测信号漏报 |
| `run_ablation.py` | 贪婪规则两项信号加成的消融 |
| `retrain_extremes.py` / `retrain_weights.py` | 关键参数点上重训，与迁移分析互为对照 |
| `run_supplement.py` | 行为克隆零样本基线 + 策略层面配对检验 |
| `analyze_behavior.py` | 固定爆发场景下的逐日行为轨迹 |
| `make_tables.py` / `make_figures.py` | 表格与图表 |

## 环境设定

- **观测（22 维）**：各分区库存/100、**决策当日**上报需求率/50、信号状态（0 无 / 1 预警 / 2 确认）、
  中央库存/1000、回合进度、各分区在途调运量/100。观测与决策日严格同日，不含 1 天滞后。
- **动作**：每区每日独立选择 0 / 40 / 120 / 240 箱，次日晨到达。
- **需求**：基础需求 × 日曲线（峰值 2.5 倍）× 爆发冲击（×5，持续 10 天）。
  每回合随机 2 个分区先后爆发（首波第 5—9 天，次波第 10—14 天）。
- **库存**：总库存 = floor(0.65 × 蒙特卡洛期望总需求)，需求强度变化时自动重标定，保证稀缺度不变；
  取整为整数箱，避免小数尾差进入缺口。
- **奖励**：r = −(物资缺口 + w × 人力成本)，w 默认 0.3；成本 = 2 + 0.15 × 运量。
- **回合长度**：30 天，以 `truncated` 标记时间上限，价值函数在末尾正常自举。

## 评估协议

- 评估回合种子固定为 1000–1099（100 回合），与训练种子完全隔离。
- PPO 训练 5 个种子（0–4），Q-learning 训练 10 个种子（0–9，训练回合种子 20000 起）。
- 统计量口径：
  - `mean`：策略均值（多种子时为各种子均值的平均）；
  - `sd_episode`：**回合间**标准差（多种子时为各种子回合内标准差的平均）；
  - `sd_seed`：**种子间**标准差（各种子回合均值的标准差），单种子策略为 `null`。
  
  三类统计量均使用样本标准差（ddof=1），不可混用：回合间 SD 反映场景随机性（约 540–820 箱），
  种子间 SD 反映训练稳定性（PPO 约 20 箱，Q-learning 约 160 箱）。
- 显著性检验以**策略**为独立单位（n = 种子数），回合级 pooling 仅作参考。
- 主结果同时报告**调优基线**（`贪婪调配(去加成)`：把确认爆发信号按无加成处理）。
  该基线是消融实验证明更优的规则版本，应作为“规则启发式”的代表，而非只与含加成的贪婪规则比较。

## 关于可复现性

- **评估**是确定性的：给定模型与评估种子，结果逐位一致。
- **训练**在同一环境下可逐位复现：完整重训后，26 个模型文件的权重（`policy.pth`）MD5 与随包版本完全相同，
  `results_main.json` 等结果文件逐字节一致。计算环境固定为 Python 3.13.12 / NumPy 2.5.3（见 `requirements.txt`）。
  因此本包全部数值均可由所附代码与种子精确重建；结论统一以多种子均值 ± 标准差报告，不使用单次训练结果。

## 目录

```
.
├── Train Models/              # 训练产物（模型、学习曲线、训练元信息）
│   ├── extremes/              # 需求强度两端重训的模型
│   └── weights/               # 不同成本权重重训的模型
├── results_*.json             # 各实验的聚合结果
├── results_main_episodes.npz  # 主实验逐回合明细（供图表与检验使用）
└── behavior_trace.json        # 行为轨迹
```
