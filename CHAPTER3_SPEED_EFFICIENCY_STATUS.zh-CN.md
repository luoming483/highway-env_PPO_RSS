# 第三章效率与速度优化探索状态（2026-12-02 最新）

- 代码目录：`tools/chapter3_speed_efficiency/`
- 仓库内结果目录：`runs/chapter3_speed_efficiency/`
- 默认交付目录为 `runs/chapter3_speed_efficiency/delivery/`。

## 核心进展摘要

1. **完成问题重构与轻量级实现**：针对固定权重导致的换道迟疑与通行效率偏低问题，定义了 16 维物理观测状态空间、3 维对称对数直接权重动作空间（$w_i = w_{i,0}\cdot 2^{u_i} \in [0.5\times, 2.0\times]$）、精确时间积分型效率—平顺—安全奖励函数及双层 `64×64` MLP 轻量级 PPO 网络；第二章 `simulate.py` 与原物理适配器哈希保持字节不变，零动作四场景逐点误差为 `0.0`。
2. **完成单次三种子训练与 1600 次双工况测试**：
   - 三种子高度一致（常规集平均车速 `22.513 / 22.494 / 22.499 m/s`，全测试 100% 完成、0 碰撞）；
   - 相对固定基准 `C0`：常规集平均车速 `+0.633 m/s`（`21.869 -> 22.502 m/s`），速度误差 `-15.32%`（$p = 1.96\times 10^{-7}$），纵向冲击度 `-21.04%`，最小安全净距 `+3.39 m`；
   - 相对首步冻结 `Afreeze`：常规与严苛偏移双测试集均通过全部三项判据（偏移集冲击度 `-9.90%`，$p = 1.15\times 10^{-3}$）；
   - 相对极限静态提速角点 `F = [2.0, 0.075, 0.10]`：保留 `85.7%` 提速收益的同时，将 `F` 的冲击度在常规与偏移集上分别降低 `-19.47%` 与 `-26.30%`，最小 TTC 提升 `+0.061 s` 与 `+0.117 s`。
3. **图表生成**。`make_deliverables.py` 导出图 3.1–3.8 共 8 张图，包含 PNG、PDF 和 SVG。

## 本地演示

模型权重 `policy_seed0.zip` 至 `policy_seed2.zip` 由第三章 `train.py` 生成，也可自行放入 `runs/chapter3_speed_efficiency/data/`。`.gitignore` 已排除这些文件。 在仓库根目录运行 `python tools/chapter3_speed_efficiency/demo_chapter3_showcase.py --live`。
