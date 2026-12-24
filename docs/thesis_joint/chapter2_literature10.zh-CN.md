# 第二章驾驶风格辨识与轨迹预测文献综述

本节选取十项与驾驶风格辨识、在线行为推断和车辆轨迹预测相关的研究。综述重点放在研究对象、辨识方法、主要贡献以及与本文工作的关系。

1. **Chu 等，2023。** 该文从长期驾驶记录和短时观测两个角度总结问卷、轨迹特征、监督学习和无监督学习等路线，指出短时观测应优先使用车辆运动特征。本文采用期望车头时距作为可解释的短时特征。
2. **吕能超等，2022。** 该文利用约 3 s 内的车头时距区分驾驶风格，说明短窗口也能形成稳定差异。其输出主要是离散类别，本文进一步保留风格概率并将其用于轨迹预测。
3. **Xue 等，2019。** 该文用车速、相对速度、距离和加速度等轨迹特征识别风险风格，并比较多种特征提取方法和分类器。DWT 与 SVM 取得较好结果，本文则把风格描述集中在跟车间隔偏好。
4. **Bhattacharyya 等，2020。** 该文利用粒子滤波在线估计 IDM 参数，使规则模型能够适应个体驾驶行为，并检验预测轨迹的安全性。本文保持规则模型的可解释性，但输出期望时距的后验概率，以便接入换道决策。
5. **Higgs 和 Abbas，2013。** 该文先分割连续跟驰片段，再对片段进行聚类，发现同一驾驶员在一个跟驰过程中也会改变行为。该研究揭示了行为的时变性，但不直接给出短时轨迹预测。
6. **Wang 等，2022。** 该文从 NGSIM 数据中区分保守型和激进型，并分别建立跟驰控制模型，比较安全、舒适和效率差异。本文在三类风格内部继续保留时距差异。
7. **Hénein，2022。** 该文将时变 IDM 与神经过程结合，生成已观测和未观测风格的跟驰轨迹。本文不引入复杂生成网络，而用六个时距点表示风格不确定性。
8. **Gindele 等，2010。** 该文用动态贝叶斯网络联合估计交通行为和未来轨迹，并考虑车辆交互与观测噪声。本文把贝叶斯更新限定在目标车道后车的切入前跟驰记录。
9. **Galceran 等，2017。** 该文用贝叶斯变点检测识别邻车正在执行的离散策略，并把结果用于自车规划。本文只对目标车道后车进行局部辨识，并用 85% 概率覆盖控制进入博弈的响应数量。
10. **Liu 等，2019。** 该文将驾驶员特征、意图估计和高斯过程结合，输出带不确定性的轨迹预测。本文关注高速公路短时切入后的纵向响应，并在每个候选切入方案下重新计算后车运动。

## 与本文工作的比较

已有研究已经证明，驾驶风格可以从车速、加速度、车头时距和车辆交互中辨识，也可以通过参数估计、贝叶斯模型或数据驱动模型进入轨迹预测。本文的工作重点不在于提出新的贝叶斯理论，而在于形成一条适合高速公路换道的应用链条。具体而言，本文以期望车头时距作为风格变量，在每一类内部设置两个辨识点，用在线贝叶斯方法得到六点后验概率。该概率只由切入前跟驰记录更新，随后同时用于连续跟驰预测、换道切入响应和第三章换道博弈。与只输出单一风格标签的研究相比，本文保留概率覆盖范围，与只估计模型参数的研究相比，本文进一步把不确定性传递到换道安全筛选中。

| 代表研究 | 辨识或预测方法 | 主要输出 | 与本文的区别 |
|---|---|---|---|
| Chu等[7] | 长期与短时驾驶风格综述 | 方法分类与应用场景 | 本文选择车头时距并继续计算换道响应 |
| 吕能超等[10] | 短时车头时距分类 | 离散风格类别 | 本文输出后验概率 |
| Xue等[11] | 风险指标、DWT和SVM | 风险风格标签 | 本文描述跟车间隔偏好并预测纵向运动 |
| Bhattacharyya等[12] | 粒子滤波在线估计IDM参数 | 个体模型参数 | 本文用六点时距概率直接服务博弈 |
| Higgs和Abbas[21] | 跟驰片段切分与聚类 | 行为片段类别 | 本文用滚动窗口更新概率并检验短时预测 |
| Wang等[22] | NGSIM无监督分类与跟驰控制 | 保守、激进两类模型 | 本文保留三类内部的时距差异 |
| Hénein[23] | 时变IDM与神经过程 | 已观测和未观测风格轨迹 | 本文采用更简单的六点概率表示 |
| Gindele等[24] | 动态贝叶斯网络 | 行为和轨迹联合估计 | 本文聚焦目标车道后车的切入前跟驰 |
| Galceran等[25] | 贝叶斯变点检测与多策略规划 | 邻车行为策略概率 | 本文用85%覆盖率控制博弈响应规模 |
| Liu等[26] | 驾驶员特征、意图和高斯过程 | 带不确定性的轨迹 | 本文重心是切入后的纵向响应和候选方案重算 |

## 新增文献

- Higgs B., Abbas M. A two-step segmentation algorithm for behavioral clustering of naturalistic driving styles. 2013, IEEE International Conference on Intelligent Transportation Systems. DOI: [10.1109/ITSC.2013.6728339](https://doi.org/10.1109/ITSC.2013.6728339).
- Wang K., Yang Y., Wang S., Shi Z. Research on Car-Following Model considering Driving Style. 2022, Mathematical Problems in Engineering, 2022, 7215697. DOI: [10.1155/2022/7215697](https://doi.org/10.1155/2022/7215697).
- Hénein G. A generative car-following model conditioned on driving styles. 2022, Transportation Research Part C: Emerging Technologies, 145, 103926. DOI: [10.1016/j.trc.2022.103926](https://doi.org/10.1016/j.trc.2022.103926).
- Gindele T., Brechtel S., Dillmann R. A probabilistic model for estimating driver behaviors and vehicle trajectories in traffic environments. 2010, IEEE International Conference on Intelligent Transportation Systems. DOI: [10.1109/ITSC.2010.5625262](https://doi.org/10.1109/ITSC.2010.5625262).
- Galceran E., Cunningham A. G., Eustice R. M., Olson E. Multipolicy decision-making for autonomous driving via changepoint-based behavior prediction: Theory and experiment. 2017, Autonomous Robots, 41, 1367–1382. DOI: [10.1007/S10514-017-9619-Z](https://doi.org/10.1007/S10514-017-9619-Z).
- Liu J., Luo Y., Xiong H., Wang T., Huang H., Zhong Z. An integrated approach to probabilistic vehicle trajectory prediction via driver characteristic and intention estimation. 2019, IEEE International Conference on Intelligent Transportation Systems. DOI: [10.1109/ITSC.2019.8917039](https://doi.org/10.1109/ITSC.2019.8917039).
