# 博弈主导的高速公路换道决策与强化学习权重自适应仿真平台

本仓库包含两套独立的实现，换道决策均由博弈求解器负责。

- **运行时与适配层**。平台无关的 `core/` 只依赖 Python 标准库。求解器决定横向意图，`LaneChangeFsm` 管理确认、执行、锁定、冷却与中止。`adapters/` 负责读取仿真器状态并转换动作。可选的 `ppo/` 只调整纵向加速度。
- **论文数值实验层**。第二章使用独立的数值规划器，第三章在此基础上用 PPO 调节规划代价权重。两章共冻结 6 个源文件，以 SHA256 校验。运行时回归测试与论文实验分别执行，结果不能混用。

## 1. 仓库目录结构（清理归档后）

```text
highway-env_PPO_RSS/
├── .gitattributes                            # 禁止 Git 转换冻结文件的行尾
├── AGENTS.md                                 # 仓库架构红线与验证规范
├── README.md                                 # 项目总览与快速复现入口
├── GAME_THEORY_IMPLEMENTATION.zh-CN.md       # 主从博弈换道模型与状态机说明
├── THESIS_CHAPTER2_GAME_LOGIC.zh-CN.md       # 第二章逻辑链路、公式审计与图表索引
├── SCENARIO_VALIDATION_MATRIX.zh-CN.md       # 仿真至实车递进验证场景与指标矩阵
├── CHAPTER3_RESEARCH_DESIGN.zh-CN.md         # 第三章研究定位与代表性文献梳理
├── CHAPTER3_SPEED_EFFICIENCY_STATUS.zh-CN.md # 第三章效率与权重自适应最新实验状态
├── core/                                     # 平台无关主从博弈求解器、RSS 安全距离与换道状态机
├── adapters/                                 # highway-env 场景快照与动作转换适配器
├── simulation/                               # 确定性回归场景与 Monte Carlo 随机不变量测试
├── ppo/                                      # 早期纵向离散残差接口（供核心边界单测回归）
├── tests/                                    # 核心算法与适配器单元测试套件
├── tools/
│   ├── verify_frozen_sources.py              # 核对 6 个冻结源文件的 SHA256
│   ├── run_core_validation.py                # 确定性场景回归与随机不变量验证（默认 1000 个样本）
│   ├── run_highway_validation.py             # highway-v0 相同种子换道对照回归
│   ├── make_thesis_chapter2_figures.py       # 第二章博弈机理与决策边界图生成脚本
│   ├── chapter2_experiment/                  # 第二章：两参数 QP + 遗传后车响应数值实验与绘图
│   └── chapter3_speed_efficiency/            # 第三章：轻量级 PPO 规划权重在线自适应训练、评估与 8 张图生成
└── runs/                                    # 本地生成，Git 忽略
    ├── thesis_chapter2/                      # 第二章机理与消融图输出
    ├── chapter2_1113/                        # 第二章 363 次配对实验与修订图输出
    └── chapter3_speed_efficiency/            # 第三章最新训练模型、1600 次测试数据与图件
```

## 2. 从新克隆的仓库复现

以下命令在仓库根目录运行。建议使用 Python 3.12 和独立虚拟环境。完整复现使用 `requirements-rl.txt`，它包含 `requirements.txt`。仅运行核心、适配器和第二章时可只安装后者。论文绘图依赖 Windows 字体目录中的 Times New Roman（`times.ttf`）和宋体（`simsun.ttc`），字体不随仓库分发。

### 2.1 安装与运行时验证

```powershell
python -m pip install -r requirements-rl.txt
python tools/verify_frozen_sources.py
python -m unittest discover -v
python tools/run_core_validation.py --samples 1000
python tools/run_highway_validation.py
```

### 2.2 第二章数值实验

```powershell
python tools/chapter2_experiment/simulate.py --seeds 30
python tools/chapter2_experiment/run_c1.py
python tools/chapter2_experiment/plot_revision.py
python tools/chapter2_experiment/validate_revision.py
python tools/chapter2_experiment/revision_delivery.py
```

输出位于 `runs/chapter2_1113/`。验证覆盖 363 次运行的配对条件、基准与 C1 回放和图件。首次运行没有历史清单时，`original_hashes_unchanged` 为 `null`。交付包默认写入 `delivery/`，可用 `--dest` 指定目录。另运行 `python tools/make_thesis_chapter2_figures.py` 可生成运行时博弈机理图。

### 2.3 第三章训练、评估与绘图

按顺序执行，开发集搜索生成固定权重基线，训练生成三个种子的模型，评估和轨迹导出生成绘图所需的 CSV。

```powershell
python tools/chapter3_speed_efficiency/check_environment.py
python tools/chapter3_speed_efficiency/dev_study.py
python tools/chapter3_speed_efficiency/train.py
python tools/chapter3_speed_efficiency/evaluate.py
python tools/chapter3_speed_efficiency/export_visual_traces.py
python tools/chapter3_speed_efficiency/make_deliverables.py
```

图 3.1–3.8 共 8 张，默认输出至 `runs/chapter3_speed_efficiency/delivery/figs/`，并同步到实验目录的 `figs/`。可给 `make_deliverables.py` 传入 `--dest` 指定交付目录。

### 2.4 交互演示

演示默认加载 `policy_seed0.zip`。模型由第三章 `train.py` 生成，也可自行放入 `runs/chapter3_speed_efficiency/data/`，或用环境变量 `CHAPTER3_MODEL_DIR` 指向本地模型目录。`.gitignore` 排除了 `runs/` 与 `*.zip`。

```powershell
python tools/chapter3_speed_efficiency/demo_chapter3_showcase.py --live
```
