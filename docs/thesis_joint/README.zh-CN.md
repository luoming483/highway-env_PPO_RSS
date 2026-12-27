# 五章正文与联合验证说明

当前导师审阅用的章节逻辑和版本清单见[导师审阅版目录说明](final_review_index.zh-CN.md)。

本文研究自车在高速公路上接近慢车、邻道后车同时赶上时，怎样确定换道位置和时机。研究范围从可观测的跟车行为开始，到仿真车辆执行并反馈状态为止。实车试验列在后续工作。

## 正文与试验的对应关系

| 阅读顺序 | 本章解决的问题 | 交给下一步的结果 |
|---|---|---|
| [第一章](chapter1.zh-CN.md) | 为什么同一车距下会有不同的换道选择 | 将问题分为后车辨识、交互规划和纵向权重调节 |
| 第二章独立 Word，第 2.3、2.4 节 | 怎样用过去几秒钟的跟车记录估计驾驶风格 | 六点后验与最新观测。短时预测轨迹用于检验模型，换道时按候选方案重新计算响应 |
| [第三章](chapter3.zh-CN.md) | 现在并入还是等后车通过 | 三类响应按累计概率 85% 选取。每个保留类别分别检验，同一条自车轨迹要全部通过 |
| [第四章方法](chapter4_methods.zh-CN.md)与[结果](chapter4_results.zh-CN.md) | 如何改变加速与平顺性的取舍 | PPO 每秒输出三项纵向代价权重，博弈求解器每 0.5 s 规划。换道状态机负责执行和中止 |
| [第五章](chapter5.zh-CN.md) | 有误差、有延迟时能否按计划行驶 | 数值试验分解干扰来源，CARLA 以油门、制动、转向实际执行并反馈车辆状态 |

合订 Word 共 38 页。第一章在第 1～2 页，第二章在第 3～16 页，第三章在第 17～23 页，第四章在第 24～32 页，第五章在第 33～38 页。第二章保留章末文献，原参考论文隐去作者姓名，文献 [3] 按现有信息著录。第一章提供背景、研究内容和章节安排。全篇文献综述、学校封面、摘要和全篇参考文献统编仍需结合学校模板处理。

第二章当前分开保留两个 Word 文件。正文文件为 `第二章/第二章改写稿/第二章_基于在线贝叶斯推断的目标车道后车驾驶风格辨识与短时纵向运动预测_正文版_15页.docx`，对应 PDF 同名。为回应导师对预测方法表述的意见，正文标题明确写出在线贝叶斯推断和短时纵向预测，正文新增了“IDM加速度模型、离散运动学递推和后验加权”的方法说明。综述文件为 `第二章/第二章改写稿/第二章_驾驶风格辨识与轨迹预测_十篇文献综述_含贡献与问题版.docx`，在十篇文献之后增加了文献汇总、本文贡献和仍未充分解决的问题。Markdown 版本见[第二章十篇文献综述](chapter2_literature10.zh-CN.md)。合并稿和旧版本已移入桌面目录下的归档文件夹，实验复核材料继续保留。

## 本轮主要结论及适用范围

**概率校准。** 固定 0.70、0.90、1.10、1.45、1.85、2.05 s 六点。原三点模型、六点初始配置和上一轮校准配置均保留。在开发集比较十组参数，三组满足原有概率检查及短时距召回、四车辨识与覆盖要求。按两种跟车模型与四车场景三项布里尔分数的均值排序，选定 a。最终先验按 4、2、5、18、19、23 除以 71 得到。跟车模型自由流速度参数依次为 28、32、42、42、28、26 m/s，舒适减速度参数依次为 1.5、6、6、1.5、1、2 m/s²，误差方差取 0.05² + 1.8D。未更换贝叶斯算法。原论文运行版本继续使用冻结配置，联合试验显式指定 THESIS_MODEL。

| 未参与筛选的仿真样本 | 六点初始校准误差 | 本轮校准误差 | 本轮首选正确率 | 本轮 85% 集合覆盖率 |
|---|---:|---:|---:|---:|
| IDM，每种配置 24,000 条 | 5.99 个百分点 | 3.41 个百分点 | 76.43% | 97.89% |
| 线性跟车，每种配置 24,000 条 | 8.54 个百分点 | 4.12 个百分点 | 76.09% | 95.22% |

表中校准误差按概率最高的类别分箱统计。两种模型对应相同两批初始条件，不能合称 48,000 个独立驾驶员。IDM 短时距首选召回率为 42.23%，上一轮为 36.45%，六点初始配置为 54.67%。这一类的单类校准误差仍有 10.34 个百分点。85% 集合保留了其中 97.84% 的短时距样本，因此同时报告首选和覆盖。

US-101 连续跟车 10,019 个窗口来自 1,257 辆车，速度和位移平均绝对误差分别为 0.666 m/s、0.750 m。US-101 的 198 次切入按 172 辆后车等权，HEE 的 366 次切入按事件等权。速度误差分别为 0.729 和 0.533 m/s，和六点初始配置比较，两组配对差异区间均包含零。真实记录用于检验运动预测，没有驾驶风格真值。第二章切入回放中的 0.8 s 滞后和第三章换道信号的 0.4 s 响应时间用途不同。统一的是六点辨识参数。

**换道决策。** 表 3.3 的固定先验与在线辨识只改变是否使用跟车记录。首次意图有 38 处不同，319 个双方都完成的场景中有 30 处通过顺序不同。表 3.4 固定后验，只改变响应选取规则。最高概率、时距均值、累计 85%、全三类分别有 2、18、0、0 个中止场景，均最终完成。85% 是预设工作值。四车组首选正确率 95.31%，平均置信度 75.46%，此处不能宣称跨场景校准已解决。无噪声四车记录和第二章的含噪样本单独统计。

**纵向调权。** 三份 PPO 在三车道数值环境中各训练 65,536 步。留出 290 个测试场景组合，其中同初态分支共享 30 组初态。每个场景组合运行 8 次，共 2,320 次。轨迹复核涉及 184,629 次规划及 16,029 次响应。相对同一策略第一次输出后冻结，持续调权在高密度扰动、同初态分支中分别平均缩短 0.188、0.750 s，伴随加加速度增加。三组中优选固定权重均更快，在线调权更平顺。第四章结果不支持 PPO 在所有指标上领先。

**扰动与闭环。** 七种数值条件共用 160 个场景。两种辨识配置和有无两项余量共 4,480 次运行。表 5.1 只比较当前配置的 2,240 次。加余量后由 1,097/1,120 提高到 1,118/1,120，余下两次在同一个初态提前结束。表 5.2 为另外 8 个场景 × 2 种工况 × 8 种策略运行，每个平台各 128 次。全部通过，127 对通过顺序相同。CARLA 中改变顺序和中止后完成发生在两个不同场景。在线调权的 48 次运行中有 228 次策略推理实际使用目标后车时距后验，记录到 604 次权重变化。摄像机单独录像，未计入正式试验。双车道迁移试验沿用第四章的纵向代价和第三章的换道附加代价。

## 追溯实验数字

仓库附有本轮的[六点辨识配置](../../runs/thesis_joint/profile.json)、[开发集排序](../../runs/thesis_joint/ranking.csv)、[留出集分组指标](../../runs/thesis_joint/holdout_summary.csv)和[第二至五章联合验收结果](../../runs/thesis_joint/verification.json)。下载这些文件即可查阅各组结果。重新执行验收脚本还需要下表中的本地实验归档。

下表路径相对于仓库根目录。桌面交付目录的“实验依据”另附主要汇总文件。原始交通记录、模型、逐步决策和轨迹留在本机 runs 目录。

| 正文 | 数据文件 |
|---|---|
| 第二章表 2.3、表 2.4，图 2.7～2.13 | runs/thesis_joint/profile.json、ranking.csv、holdout_summary.csv、following.csv、cutins.csv，runs/thesis_chapter2_sync/verification.json |
| 第三章表 3.3、表 3.4 | runs/thesis_joint/game_holdout_summary.csv、game_holdout_changes.csv、coverage_summary.csv、coverage_thresholds.csv |
| 第四章图 4.1，表 4.3～4.5 | runs/chapter4_bridge/profile_6c82def26ed5 下 training/data/dev_*.csv 及 trained/holdout 中的 summary.csv、paired.csv、metrics.csv、verification.json |
| 第五章表 5.1 | runs/chapter5_bridge/Thesis_Headway_Game_QP/holdout_40 下的 summary.csv、failures.csv |
| 第五章表 5.2、图 5.1 | runs/thesis_joint 下 numerical/holdout 与 carla/holdout 中的 trials.csv、summary.csv、verified_protocol.json 和各次控制记录 |
| 全部联合检查 | runs/thesis_joint/verification.json，runs/thesis_bound/text.json |

## 复核与复现

在仓库根目录使用原项目 Python 环境。先复核已有归档即可，无需启动 CARLA 或重新训练。

~~~powershell
python -m unittest discover -v
python tools/run_core_validation.py --samples 1000
python tools/run_highway_validation.py
python -m tools.chapter4.verify_bridge --profile thesis --batch holdout --policy trained
python -m tools.thesis.verify_joint
~~~

本轮通过 185 个单元测试和 1,000 组核心随机检查。独立的 highway-v0 回归中，原运行时博弈组 15 回合无碰撞，平均不安全决策占比 0.5%，最小 TTC 指标为 0，纯纵向基线碰撞率 20%。该回归保留原 RSS 与运行时定义，不能并入论文四车成功率。

重新生成实验需要已有的 US-101、HEE 和响应标定归档，独立的 CARLA 0.9.16 本机服务端及对应 Python 客户端。以下为生成顺序，正式留出结果与开发结果分开保存，勿在已有成果目录中覆盖训练记录。

~~~powershell
python -m tools.thesis.joint --batch development
python -m tools.thesis.joint --batch holdout
python -m tools.thesis.game --batch development --workers 5
python -m tools.thesis.game --batch holdout --workers 5
python -m tools.thesis.support --workers 5
python -m tools.chapter4.train_bridge --profile runs/thesis_joint/profile.json --learners 3 --workers 7
python -m tools.chapter4.bridge --profile thesis --policy trained --batch development --workers 4
python -m tools.chapter4.bridge --profile thesis --policy trained --batch holdout --workers 4
python -m tools.chapter4.verify_bridge --profile thesis --batch holdout --policy trained
foreach ($batch in 'development','replay','holdout') {
    python -m tools.chapter5.robustness --method Thesis_Headway_Game_QP --batch $batch --workers 5
}
python -m tools.thesis.transfer --batch development
python -m tools.thesis.transfer --batch holdout
./tools/extension/run_carla.ps1 -Town04 -NoRgb -Thesis development -Port 22940
./tools/extension/run_carla.ps1 -Town04 -NoRgb -Thesis holdout -Port 22940
./tools/extension/run_carla.ps1 -Town04 -Thesis showcase -Port 22960
python -m tools.thesis.verify_joint
~~~

Word 使用原第二章样式，需保留 runs/chapter2_added14/chapter.docx。图表由项目 Python 生成，Word 脚本使用含 python-docx、Pillow、pypdf 与 Poppler 的文档运行环境。下列 $DocumentPython 表示该环境的 python.exe 路径。另需 WPS、Pandoc，具体位置见 tools/thesis/text_document.py。

~~~powershell
python -m tools.thesis.chapter2_results
& $DocumentPython tools/thesis/chapter2_document.py
./tools/thesis/render_chapter2.ps1 -DocumentPython $DocumentPython
& $DocumentPython tools/thesis/check_chapter2.py
python -m tools.thesis.joint_figures
& $DocumentPython tools/thesis/text_document.py
./tools/thesis/render_text.ps1 -DocumentPython $DocumentPython
& $DocumentPython tools/thesis/assemble.py
./tools/thesis/render_text.ps1 -DocumentPython $DocumentPython -Directory runs/thesis_bound
~~~
