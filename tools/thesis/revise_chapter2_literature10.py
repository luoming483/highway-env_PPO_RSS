from pathlib import Path
from docx import Document
from docx.oxml import OxmlElement
ROOT=Path(__file__).resolve().parents[2]
SRC=ROOT/"runs/thesis_chapter2_thesis14/chapter.docx"
OUTDIR=ROOT/"runs/thesis_chapter2_literature10"
OUT=OUTDIR/"chapter.docx"

REVIEW = [
"（1）Chu等从长期驾驶记录和短时观测两个角度总结了驾驶风格辨识方法，比较了问卷、统计特征、监督学习和无监督学习的适用场景。该综述说明，短时观测下需要选择能够直接从车辆运动中获得的特征，本文选用期望车头时距作为主要描述量。［7］",
"（2）吕能超等利用约3 s内的车头时距特征对驾驶风格进行分类，说明短时间窗口也可以形成可区分的跟驰特征。该方法适合快速分类，但分类结果主要是离散标签，未继续给出风格概率及其对后车轨迹的影响。［10］",
"（3）Xue等以碰撞风险为标签，利用车速、相对速度、车间距离和加速度等轨迹特征进行识别，并比较了多种特征提取和分类器，DWT结合SVM取得较好的识别效果。其贡献在于把短时跟驰轨迹与风险等级联系起来，但风格被处理为风险标签，未单独描述跟车间隔偏好。［11］",
"（4）Bhattacharyya等将IDM参数作为驾驶行为的可解释表示，利用粒子滤波在线估计个体参数，并检验了预测轨迹的安全性。该研究证明了规则模型可以在线适应不同驾驶员，本文沿用可解释的跟驰模型思路，但把辨识目标简化为期望时距的概率分布，以便直接传递给换道决策。［12］",
"（5）Higgs和Abbas先把连续跟驰过程切分为多个行为片段，再对片段进行聚类，指出同一驾驶员在一个跟驰过程中也可能出现行为变化。该方法揭示了驾驶行为的时变性，但样本规模较小，聚类结果也不直接给出短时轨迹预测。［21］",
"（6）Wang等从NGSIM数据中提取跟驰事件，利用无监督学习区分保守型和激进型，并为两类驾驶风格分别建立跟驰控制模型。该研究展示了风格差异对安全、舒适和效率的影响，本文进一步保留三类内部的时距差异，而不是只保留两个类别。［22］",
"（7）Hénein提出由时变IDM和神经过程组成的生成式跟驰模型，用于描述驾驶员之间以及同一驾驶员随时间变化的行为。该方法能够生成已观测和未观测风格的跟驰轨迹，但模型结构较复杂。本文保持参数含义清晰，采用六个时距点表示不确定性。［23］",
"（8）Gindele等利用动态贝叶斯网络同时估计交通参与者行为并预测未来轨迹，将车辆之间的交互关系纳入概率模型。该研究说明贝叶斯方法适合处理观测噪声和行为不确定性，但其行为状态主要由交通情境描述，未针对换道切入后的后车跟驰时距建立专门响应模型。［24］",
"（9）Galceran等利用贝叶斯变点检测，从邻车历史状态中判断其正在执行的离散行为策略，并将行为预测结果用于自车决策。其贡献在于把在线行为推断与规划过程连成闭环，但当同时考虑的车辆较多时，策略组合会带来计算负担。本文只对目标车道后车进行局部辨识，并以概率覆盖方式控制进入博弈的响应数量。［25］",
"（10）Liu等将驾驶员特征和驾驶意图估计与高斯过程轨迹预测结合，既输出预测轨迹，也描述预测不确定性。该方法适合处理换道等高层意图变化，本文的重点则是高速公路短时切入后的纵向响应，使用连续跟驰观测更新时距概率，再按候选切入位置重新计算后车运动。［26］",
]
NEW_REFS = [
"[21] Higgs B., Abbas M. A two-step segmentation algorithm for behavioral clustering of naturalistic driving styles. 2013, IEEE International Conference on Intelligent Transportation Systems. DOI: 10.1109/ITSC.2013.6728339.",
"[22] Wang K., Yang Y., Wang S., Shi Z. Research on Car-Following Model considering Driving Style. 2022, Mathematical Problems in Engineering, 2022, 7215697. DOI: 10.1155/2022/7215697.",
"[23] Hénein G. A generative car-following model conditioned on driving styles. 2022, Transportation Research Part C: Emerging Technologies, 145, 103926. DOI: 10.1016/j.trc.2022.103926.",
"[24] Gindele T., Brechtel S., Dillmann R. A probabilistic model for estimating driver behaviors and vehicle trajectories in traffic environments. 2010, IEEE International Conference on Intelligent Transportation Systems. DOI: 10.1109/ITSC.2010.5625262.",
"[25] Galceran E., Cunningham A. G., Eustice R. M., Olson E. Multipolicy decision-making for autonomous driving via changepoint-based behavior prediction: Theory and experiment. 2017, Autonomous Robots, 41, 1367–1382. DOI: 10.1007/S10514-017-9619-Z.",
"[26] Liu J., Luo Y., Xiong H., Wang T., Huang H., Zhong Z. An integrated approach to probabilistic vehicle trajectory prediction via driver characteristic and intention estimation. 2019, IEEE International Conference on Intelligent Transportation Systems. DOI: 10.1109/ITSC.2019.8917039.",
]

def clear(p, text):
    p.clear(); p.add_run(text)

def remove_paragraph(p):
    el=p._element; el.getparent().remove(el); p._p=None

def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    d=Document(SRC)
    # Locate paragraphs before mutating the document.
    p44=next(p for p in d.paragraphs if p.text.startswith("驾驶风格可由问卷"))
    p45=next(p for p in d.paragraphs if p.text.startswith("从表2.2的标定时段"))
    p48=next(p for p in d.paragraphs if p.text.startswith("车速和相对速度接近时"))
    p49=next(p for p in d.paragraphs if p.text.startswith("本文以期望时距表示"))
    h23=next(p for p in d.paragraphs if p.text.startswith("2.3　基于在线贝叶斯推断"))
    clear(p44, "现有驾驶风格研究大体分为三类。第一类从车速、加速度和车头时距等轨迹特征出发进行分类，第二类把风格作为跟驰模型参数在线估计，第三类将行为概率与周车轨迹预测或规划决策连接起来。下面选取与本文数据形式、在线推断和短时预测最接近的十项研究进行说明。")
    # Put literature review before the existing data figure. Calls preserve order.
    for item in REVIEW:
        p45.insert_paragraph_before(item, style="Normal")
    clear(p45, "为检验车头时距在本数据中的区分作用，本文仍保留标定时段的602个跟驰片段及图2.6。该图只用于说明样本的时距分布，不再展开逐车统计。")
    clear(p48, "图2.6表明，在车速和相对速度接近时，不同车辆仍保持不同的净时距。该现象支持采用期望时距描述跟车偏好。")
    clear(p49, "本文在上述研究基础上，将期望时距划分为短、中、长三类，并在每类内部设置两个辨识点。切入前更新风格概率，切入后根据新前车状态预测后车响应。")
    # Insert a concise comparison immediately before section 2.3.
    h23.insert_paragraph_before("与已有工作相比，本文的差异集中在应用链条和表示方式。本文不把驾驶员永久划为单一标签，而是用六个期望时距点保留类内差异，并由在线贝叶斯推断给出后验概率。概率只由切入前的跟驰加速度记录更新，随后同时用于连续跟驰预测、换道切入响应和第三章的博弈计算。这样既保留模型的可解释性，也为后续安全筛选保留了不确定性。", style="Normal")
    # Replace a few overly detailed result paragraphs with compact thesis statements.
    for prefix, text in {
        "当期望时距为2.05 s时":"首次观测中，2.05 s时距点对实测减速度的解释更好，更新后长时距型概率达到84.14%。该例说明单次观测会改变概率，但不替代后续滚动更新。",
        "首次更新后，平均期望时距":"概率每隔0.5 s更新一次，最多使用最近5 s的完整观测，并从先验重新计算，避免重复累计重叠窗口。",
        "后车在前3 s内短暂匀速":"随着观测继续加入，长时距型概率逐步升高，说明在线更新能够反映跟车间隔偏好的变化。",
        "在US-101检验时段的10 019个连续跟驰片段中":"连续跟驰检验使用US-101的10 019个片段，示例图只用于说明三类预测轨迹与后验加权轨迹的关系。",
        "图2.10中，短、中、长时距型":"示例中，后验加权轨迹位于三类轨迹之间，并接近实测位移。",
        "图2.11（a）另取":"图2.11比较先验加权与后验加权的整体误差，按车辆等权统计。",
        "US-101检验表明":"US-101检验表明，后验加权后终点车速和位移平均绝对误差分别由0.9861 m/s降至0.6658 m/s和由1.1681 m降至0.7504 m。",
    }.items():
        for p in d.paragraphs:
            if p.text.startswith(prefix):
                clear(p,text); break
    # Add the six new references before the chapter reference heading.
    ref_heading=next(p for p in d.paragraphs if p.text.strip()=="本章参考文献")
    for ref in NEW_REFS:
        ref_heading.insert_paragraph_before(ref, style="Normal")
    d.core_properties.title="第二章 目标车道后车驾驶风格辨识与纵向运动预测（文献综述修订版）"
    d.core_properties.comments="增加十篇驾驶行为辨识与轨迹预测文献综述，压缩重复数据分析，保留六点概率接口"
    d.save(OUT)
    print(OUT)
if __name__=='__main__': main()
