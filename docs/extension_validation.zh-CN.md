# 第二、三章补充实验与 CARLA 小场景

本轮保留原始章节数据、训练权重和默认控制流程。结果存放在 `runs/extension/`，汇报入口为 `handout/index.html`。测试只在第三章实验入口显式注入环境、观测、控制器延迟或外部物理车。横向意图由原博弈求解器产生，状态机控制准备、锁定与中止。未启用 PPO。

## 复现步骤

在项目根目录使用含 SciPy、NumPy 和 pandas 的 Python 3.12 环境。先确保第二章的 `runs/chapter2/data/cutin.json`、第三章的 `runs/chapter3/traces` 已就绪。重新执行会更新补充实验目录中相应批次的结果。

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
python -B -m tools.extension.paired --workers 7
python -B -m tools.extension.paired --holdout --workers 7
python -B -m tools.extension.fetch_hee
python -B -m tools.extension.hee_transfer
python -B -m tools.extension.hee_scale
```

CARLA 采用独立的本地 Windows 服务端和 Python API。当前工作区已准备好 API。新环境可从 [CARLA 0.9.16](https://github.com/carla-simulator/carla/releases/tag/0.9.16) 获取 Windows 包放入 `runs/extension/carla/CARLA_0.9.16.zip`，按下面前两行准备一次。解压程序只保留运行时需要的 Engine 和 CarlaUE4，跳过调试符号，拒绝覆盖已有 server 目录。视频需要 ffmpeg。

```powershell
python -m pip install --target runs/extension/carla/api --only-binary=:all: --no-deps carla==0.9.16
python -B -m tools.extension.extract_carla
./tools/extension/run_carla.ps1
./tools/extension/run_carla.ps1 -NoRgb -Seeds 50000,60002,70000,80000
./tools/extension/run_carla.ps1 -Town04
./tools/extension/run_carla.ps1 -Town04 -NoRgb -Seeds 50000,60002,70000,80000
python -B -m tools.extension.compare
python -B -m tools.extension.report
```

启动脚本使用独立进程及空闲端口 22900–22902，验证 RPC 进程归属后才创建场景，结束时回收本次启动的进程。仅限私有试验实例，Python 入口会替换当前地图。Low 和关闭渲染是两个模式，前者保留相机。参考 [同步与时间步](https://carla.readthedocs.io/en/latest/adv_synchrony_timestep/)、[渲染选项](https://carla.readthedocs.io/en/latest/adv_rendering_options/) 和 [OpenDRIVE](https://carla.readthedocs.io/en/latest/adv_opendrive/)。

## 配对试验

两个批次分别使用原来的 160 个场景和新生成的 160 个场景。后者仍来自同一生成机制，只能检验种子变化。每个场景测试 13 种条件下的固定先验与在线后验。计算起点的四车纵向位置、速度逐项核对，容差 1e-6。原批次 320 条对照轨迹与归档逐元素比较，绝对容差 1e-8。

- 原始跟驰为 IDM。替代模型以实际净距减去 2 米和期望时距对应的距离，乘 0.18，再加上 0.5 倍相对速度。巡航项按终端速度与当前速度差的 0.6 倍限幅，最终加速度限制在 −5 到 1.5 m/s²。两阶段单独替换只用于定位原因，切换瞬间可能发生加速度跳变。
- 仅将提前对转向信号的响应统一为关闭或最大。最大响应在打灯 0.4 秒后开始，1 秒后权重达到 0.65。实际侵入车道后的跟车反应仍然存在。没有取消全部风格差异。
- 对周车位置和速度分别加入标准差 0.5 m 和 0.3 m/s 的独立高斯噪声。自车和周车加速度未加噪。相同场景与时刻的扰动在两种方法间配对。控制延迟以 4 个物理步的队列实现，只延迟纵向命令，前 4 步输入为零。
- 卡尔曼滤波跟踪位置与速度。预观测统一 2 Hz，执行时分别试验 2 Hz 和 20 Hz。高频条件只增加中间观测，决策周期仍为半秒。每个半秒速度过程噪声标准差为 0.35 m/s。
- 论文口径继续使用 5 米、2 秒。执行后按 2.5 ms 间隔对真实状态插值复核。达标需要跑完且未触犯边界。提前停表示当前求解没有得到通过审查的路径，无法说明后续仍安全。TTC 表示按当前相对速度推算的碰撞时间。两种方法均到达才计入速度与制动的差值，区间用场景配对自助抽样 10,000 次。
- 逐条结果见 `paired_50000_40` 和 `paired_90000_40` 下的 `trials.csv`。两批合并 8,320 次运行，8,109 次达标，157 次提前停，54 次完成但 TTC 低于 2 秒，已记录的轨迹没有碰撞或净距低于 5 米。混合多种刻意设置的干扰，不能直接作为道路失败率。

## 高速切入数据

数据来源为 Bosch Research [Highway Eagle Eye](https://github.com/boschresearch/hee_dataset/tree/94ccbda4440b44c1ea2bcbaa5e75992d583b9e9a)。引用 Geiger, Philipp & Christoph-Nikolas Straehle (2021). [Learning Game-Theoretic Models of Multiagent Trajectories Using Implicit Layers](https://arxiv.org/abs/2008.07303). AAAI 35(6), 4950–4958。原始数据及其投影、筛选与统计派生数据遵循 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)，保留原 README 与许可文件。

`adapters/hee.py` 按视频处理 16 段记录。用两条 KML 虚线推断三条主干车道，将经纬度投影到道路方向。用连续 25 帧位移和速度列的比值检查 25 Hz 假设。地图误差和车道边界抖动可能影响事件。新车来自相邻车道且此前至少连续 13 帧稳定，后车保持车道，切入前有完整跟驰历史，切入后 1.6 秒仍是同一前车，跨线前后横向位移至少 1 米。该筛选会排除很快又变换前车的样本。使用未来帧确认样本和读取目标速度，模型输入截止切入当帧，风格辨识截止前一帧。速度取向后 0.5 秒的差分。

默认等效车长 4.8 米，另以 4、6 米重做筛选。初筛速度范围 22.975–28.656 m/s 只作探索，论文对照使用第三章明确给出的初速范围 25.5–29.5 m/s。这只匹配后车速度，尚未匹配切入间距和相对速度联合分布。初速范围内共 99 辆后车，冻结后验相对匀速的 MAE 差为 +0.0330 m/s，按车辆配对的 95% 区间为 [−0.0924, 0.1571]。

另做按视频留一的反应强度标定。对每一种模型分别拟合 0 到 1 的单个系数，最小化预测速度变化与真实变化之间的绝对误差。每次用其余 14 段的所有入选事件拟合后才预测留出的 1 段。按视频重采样已得到的预测误差，区间不含重新训练的不确定性。此改动由观察外部数据误差后提出，不能当作未见数据的独立验证。查看 `hee/summary.csv`、`hee/by_video.csv` 和 `hee/by_video_predictions.csv`。冻结模型与第三章控制器保持原样。

## CARLA 试验边界

直线长度 1,250 米，车道宽 3.5 米，自车从右侧车道进入左道，计分路段 320 米。四辆车统一使用 Model 3 物理模型。低层控制器只跟踪博弈规划给出的横向位置、速度和加速度，周车按各自跟车或巡航命令执行。初始跟驰历史来自第三章预观测。计分前做滚动预热，直路 4 秒，Town04 为 2.8 秒。这段时间逐步设定速度，让轮速和变速箱进入巡航状态，同时估计稳态油门。计分开始后只根据实测位置、速度和航向下发油门、刹车与转向，不再设定速度或位姿。后车根据实际横向侵入程度响应。每 0.5 秒将实测纵向状态送回原求解器，横向参考仍按原时间轨迹和状态机执行，完成状态另查终点是否距车道中心小于 0.20 米。物理仿真在首次到达 320 米后的完整步停止。

`carla/rgb` 和 `carla/physics` 分别保存带相机和无相机记录。轨迹 CSV 复用第三章字段，控制日志保留帧号和跟踪误差。净距与 TTC 使用原论文矩形和车道中心假设，另记录周车横向偏差与自车碰撞传感器。两者不能替代完整实车验证。相机画面不参与感知。


## 本机运行与核查记录

- Windows、Python 3.12、CARLA 0.9.16，服务端隔离在项目的 runs 目录。Windows 包共 7,812,252,810 字节，已对 ZIP 全部条目执行 CRC 检查。本地计算的 SHA-256 为 `0972f26fa3f1c741fbfcb4602b4ccf520415b8f8cf3d06cb83c9502fe8118bd2`，用于识别本次下载。
- 本机 RX 6500 XT 4 GB 上，DX11 启用 RGB 后发生首帧超时，改用 DX12。使用 Town04_Opt 西行高速路的两条相邻车道，按实际道路中心线投影，并读取生成点的道路高程。Town04 带相机运行采用 Low、离屏、单路 RGB、960 × 540、20 Hz。进程专用显存最高采样值 2,840 MiB，包含加载过程，采样约每 1.5 秒一次。详见 `carla/resources_35584.csv`。决策、物理控制及视频写入的主循环为 88.7 至 90.4 步/秒，不含启动、预热、尾帧和最终封装。该数值仅限本次小场景。
- 直路和 Town04 分别在 50000、60002、70000、80000 场景运行两方法，共 16 次无相机测试。60002 另在两张地图上各完成两次有相机测试。20 次全部完成，自车接触记录均为 0，论文几何复算最小净距 5.859 m，最小 TTC 2.899 s，最大横向跟踪误差 0.070 m。固定先验在 80000 的直路和 Town04 上选择不同的先行顺序，地图与初始物理状态的影响有待分离。调试期轮速没有稳定即开始的失败试验保留在 `carla/initialization_diagnostic`，不计入正式测试。
- `carla/town04_rgb` 为两个独立物理闭环的相机原片及轨迹。对照视频按 CSV 时间和相机帧号对齐，叠加实际速度及红蓝两车的纵向坐标差。左侧提前到达后保持末帧 0.70 秒，右侧继续播放。相机使用随车视角，规划不使用像素。
- 89 项单元测试和 1,000 次核心随机检查通过。独立的 highway-v0 回归中，博弈策略 15 回合 0 次碰撞，仅纵向策略 15 回合 3 次碰撞，两者最低预测 TTC 均为 0。这个预测量与第三章已执行轨迹上的几何复算口径不同。日志见 `runs/extension/reports/`。
