# 第二章　在线贝叶斯驾驶风格辨识与短时预测

初次下载原始归档请运行 `python -m tools.chapter2.fetch_us101`。在仓库根目录运行以下命令。已有结果可直接运行最后一条。第一条仅检查本地归档，中间两条从原始数据重新估计参数并覆盖本章相应统计文件。

```powershell
python -m tools.chapter2.fetch_us101 --check
python -m tools.chapter2.run_behavior_validation
python -m tools.chapter2.calibrate_cutins
python -m tools.chapter2.make_figures
```

## 时间隔离与标定

数据来自 `data/raw/ngsim_us101/` 中平滑窗口为 11 的三个 US-101 归档。按全局时间剔除与前一段重合的记录，避免同一时刻跨集合。车辆数按段内 ID 计数。

| 名义时段 | 用途 | 跟驰窗口 | 跟驰车辆 | 切入事件 |
|---|---|---:|---:|---:|
| 07:50–08:05 | 标定 | 9,478 | 1,900 | 277 |
| 08:05–08:20 | 开发 | 9,689 | 1,474 | 205 |
| 08:20–08:35 | 留出 | 10,019 | 1,257 | 198 |

`adapters/ngsim.py` 提取跟驰窗口和切入事件。`core/behavior.py` 在 0.7、1.3、2.0 s 网格上更新 IDM 时距信念。标定集确定先验，开发集选择加速度观测标准差 0.75 m/s²。`core/interaction.py` 提供交互基线。`core/cutin.py` 用连续响应模型预测未来 1.6 s 的速度，开发集在三个延迟候选中选出 0.4 s。留出数据只用于报告预测表现。

`runs/chapter2/data/` 下的 `behavior.json` 保存划分与先验，`holdout.csv` 和 `cut_ins.csv` 记录跟驰与切入基线。后续两章共用 `cutin.json`，对应事件见 `cutin_train.csv`、`cutin_development.csv`、`cutin_replay.csv`。绘图时重算 `convergence.csv` 和 `recovery.csv`。

## 图表阅读顺序

| 图 | 内容 | 对应统计表（省略 table2_ 和 .csv） |
|---|---|---|
| 2-1 | 跟驰净时距、切入减速度及两种构成比例 | 1_splits、1_distribution |
| 2-2 | 三类驾驶员与弱激励条件下的后验、时距和熵 | 参见 convergence.csv |
| 2-3 | 观测窗口和噪声对时距误差与 Brier 评分的影响 | 3_sensitivity |
| 2-4 | 留出集跟驰与切入预测、配对误差区间 | 4_holdout、4_paired |
| 2-5 | 连续时距恢复、置信分层及覆盖率 | 5_recovery |

留出集跟驰后验 MAE 为 0.6843 m/s，较先验低 0.1789 m/s。172 辆车的 198 次切入中，连续响应 MAE 为 0.5758 m/s，较匀速低 0.0709 m/s。与静态先验的差值为 −0.0020 m/s，95% 区间跨零。MAE 先按车平均，再对车辆等权汇总。RMSE 按窗口计算。六个配对比较用双侧符号检验和 Holm 校正。

图 2-3、2-5 使用 600 名合成驾驶员。3 s 观测与 0.75 m/s² 噪声下，时距 MAE 为 0.2652 s，经验覆盖率为 87%。这一覆盖率只适用于合成实验。

图、六张 CSV 三线表与质检结果分别见 `runs/chapter2/{figs,tables,qa}/`。三章产物齐全后运行 `python tools/sync_and_verify_acceptance.py` 生成完整交付包。
