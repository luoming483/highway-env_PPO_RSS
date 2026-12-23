# 高速公路换道决策与轨迹规划

前车很慢，左后方有快车。现在并线会不会逼它急刹？再等几秒，自车与慢车的距离还够吗？本项目用真实跟车记录估计旁车反应，让博弈求解器比较不同的通过顺序，再用 PPO 学习不同路况下速度与平顺性的取舍。

## 论文的五章怎样连起来

| 章节 | 这一章回答什么 | 给下一步提供什么 |
|---|---|---|
| 第一章　绪论 | 只凭当前车距和速度决定换道，有什么局限？ | 明确研究问题，提出安全、效率、平顺性和对后车影响四类评价指标。 |
| [第二章　在线贝叶斯驾驶风格辨识与短时预测](docs/chapter2_behavior_estimation.zh-CN.md) | 后车平时跟得紧还是松？有人并入时会怎样变速？ | 根据跟车记录更新六个固定时距点的概率，给出短时预测，并将后验合并为三类供博弈使用。 |
| [第三章　博弈求解与轨迹规划](docs/chapter3_heterogeneous_game.zh-CN.md) | 自车该保持车道、先并线，还是等后车通过？ | 对每个候选重新预测后车反应，求解自车四段加速度，筛掉不可行的方案，选出换道时机与轨迹。 |
| [第四章　PPO 学习代价函数参数](docs/chapter4_rl_weight_adaptation.zh-CN.md) | 什么时候更看重提速，什么时候更看重平顺？ | 每秒更新速度偏差、加速度和加加速度的权重，交给规划器重新评分。目标速度固定为 28 m/s。 |
| [第五章　综合仿真验证与研究展望](docs/chapter5_validation.zh-CN.md) | 连起来以后能否按计划行驶？哪些情况下仍会失败？ | 配对比较数值仿真和 CARLA 中的车辆执行结果，实车试验列入后续工作。 |

**一次决策如何发生**　若短、中、长期望跟车时距的后验概率为 60%、30%、10%。第三章按概率从高到低选到累计至少 85%，此时需要检查前两种反应。自车每换一个并线时刻，后车面临的空隙也会变化，因此要重新预测。规划器向前看 8 秒，每 0.5 秒重算一次。第四章每组权重用两次规划。横向选择始终由博弈求解器作出，`LaneChangeFsm` 管理准备、执行锁定、中止和冷却。

**目前进度**　[五章正文与联合验证说明](docs/thesis_joint/README.zh-CN.md)记录当前论文配置。六点辨识、博弈求解和三份重新训练的 PPO 策略已接入 CARLA Town04。数值平台与 CARLA 在 8 个相同初始场景上各运行 128 次。论文仿真采用净距 5 m、碰撞时间 2 s 的判据，运行时 RSS 逻辑保持独立。验证范围和失败样本见[第五章正文](docs/thesis_joint/chapter5.zh-CN.md)。

## 从干净的仓库开始

在仓库根目录使用 Python 3.12。下面的检查无需下载原始交通数据、PPO 模型或 CARLA。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-rl.txt
python -m unittest discover -v
python tools/run_core_validation.py --samples 1000
python tools/run_highway_validation.py
```

`requirements-rl.txt` 包含基础依赖和 PPO 训练依赖。核心回归检查确定性场景和随机不变量。`highway-v0` 比较博弈策略与仅纵向策略，结果写入 `runs/validation/`。要单独试跑第三章的开发场景，可执行 `python -m tools.chapter3.run_experiment --dev --workers 2`，结果写入 `runs/chapter3/dev/`。

## 代码与复现入口

| 目录 | 用途 |
|---|---|
| `core/` | 仅用标准库实现行为估计、基础博弈、安全、纵向控制和换道状态机。 |
| `adapters/` | 读取 US-101、Bosch HEE 记录，连接 highway-env 和 CARLA。 |
| `simulation/planning/` | `calibrated.py` 读取标定，`highway.py` 管理双车道博弈，`multilane.py` 管理三车道仿真，`refinement.py` 用于补充实验。 |
| `ppo/` | 自建三车道 Gymnasium 环境及策略类，保留模型反序列化路径。 |
| `tools/chapter2/`、`tools/chapter3/`、`tools/chapter4/` | 各章数据处理、实验、训练、绘图与复核脚本。 |
| `tools/extension/` | [高速切入与 CARLA 小场景](docs/extension_validation.zh-CN.md)、[感知误差和控制延迟对照](docs/robust_v2.zh-CN.md)。 |
| `tests/` | 核心逻辑、分章实验与仿真适配测试。 |

第三、四章优先读取本地 `runs/chapter2/data/cutin.json`。文件缺失时使用随代码保存的[US-101 冻结参数](simulation/planning/us101_calibration.json)，其中只有数据版本、预测时长和模型参数。若本地文件损坏，程序会报错。重新标定需先运行 `python -m tools.chapter2.fetch_us101`，再按第二章说明操作。

完整实验按章节顺序执行。下列命令会写入各章的 `runs/` 目录并覆盖同名结果和模型，请在独立实验目录中重训，保留原始基线。

```powershell
python -m tools.chapter2.run_behavior_validation
python -m tools.chapter2.calibrate_cutins
python -m tools.chapter3.run_experiment
python -m tools.chapter4.train_rl
python -m tools.chapter4.run_eval
```

## 复核冻结基线归档

原始数据、模型、轨迹、CARLA 服务端、视频及论文文稿由本地单独保存。已有归档包含第三章 960 条 CSV、第四章 8,300 条 NPZ 和 3 份 PPO 模型。分章检查可运行 `python -m tools.chapter3.verify` 与 `python -m tools.chapter4.verify`。

仅在原有完整归档齐全时使用 `python tools/sync_and_verify_acceptance.py --all`。它重建图表，核对冻结模型哈希与实验结果，同步第二至四章交付包并运行回归。重新训练的模型不保证哈希相同。绘图需要 Windows 的 Times New Roman 和宋体。绘图及同步默认写入当前用户的 `Desktop/key`，可用环境变量 `THESIS_OUTPUT_ROOT` 指定交付根目录。同步也会检查已知旧版交付目录，对重复文件去重并保留独有文稿。
