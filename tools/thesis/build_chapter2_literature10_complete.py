from pathlib import Path
from docx import Document
from docx.shared import Cm, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
ROOT=Path(__file__).resolve().parents[2]
SRC=ROOT/"runs/thesis_chapter2_literature10_final/chapter.docx"
OUTDIR=ROOT/"runs/thesis_chapter2_literature10_complete"; OUTDIR.mkdir(exist_ok=True)
OUT=OUTDIR/"chapter.docx"
EXPANDED={
"（1）":"（1）Chu等从长期驾驶记录和短时观测两个角度总结了问卷、轨迹特征、监督学习和无监督学习等辨识路线，并讨论了辨识结果在智能车辆上的实时部署问题。该研究说明短时观测应优先使用车辆运动特征，本文据此选用期望车头时距作为可解释的短时风格变量。［7］",
"（2）":"（2）吕能超等利用约3 s内的车头时距特征区分驾驶风格，说明在缺少长期驾驶记录时，短窗口也能够形成稳定差异。该方法适合快速分类，但主要输出离散类别，未继续给出类别概率以及概率对后车轨迹预测的影响。［10］",
"（3）":"（3）Xue等从监控视频提取车速、相对速度、车间距离和加速度特征，并用碰撞风险指标对样本进行标注，再比较DWT、DFT和多种分类器。DWT结合SVM取得较好识别效果，其风格标签主要反映风险水平，本文则把驾驶风格具体表示为跟车间隔偏好，并继续计算纵向运动。［11］",
"（4）":"（4）Bhattacharyya等将IDM参数作为驾驶行为的可解释表示，利用粒子滤波在线估计个体参数，并以碰撞约束检验生成轨迹的安全性。该研究说明规则模型能够在线适应个体差异，本文沿用这一可解释思路，但把辨识对象简化为期望时距的概率分布，以便直接传递给换道决策。［12］",
"（5）":"（5）Higgs和Abbas先把连续跟驰过程按时间切分为多个行为片段，再对片段进行聚类，发现行为差异同时存在于驾驶员之间、同一驾驶员的不同片段之间以及同一片段内部。该方法揭示了驾驶行为的时变性，但样本规模较小，也没有把聚类结果继续转化为换道场景下的短时轨迹预测。［21］",
"（6）":"（6）Wang等从NGSIM数据中提取跟驰事件，利用无监督学习区分保守型和激进型，并分别建立跟驰控制模型，比较两类风格在安全、舒适和效率方面的差异。该研究强调了风格分类对跟驰控制的作用，本文进一步在短、中、长三类内部设置两个时距点，保留类内差异。［22］",
"（7）":"（7）Hénein提出由时变IDM和神经过程组成的生成式跟驰模型，用时变参数表示不同驾驶员之间以及同一驾驶员随时间变化的行为，并尝试生成未观测风格的跟驰轨迹。该方法具有较强的生成能力，但结构和训练过程较复杂，本文保持参数含义清晰，用六个时距点表示风格不确定性。［23］",
"（8）":"（8）Gindele等利用动态贝叶斯网络联合估计交通参与者行为和未来轨迹，把道路情境、车辆交互和观测噪声纳入同一概率框架。该工作证明贝叶斯模型适合处理行为不确定性，本文把贝叶斯更新限定在目标车道后车的切入前跟驰记录，并采用期望时距作为风格状态。［24］",
"（9）":"（9）Galceran等利用贝叶斯变点检测，从邻车历史状态中判断车辆正在执行的离散行为策略，再将策略概率用于自车规划。该方法把行为推断与规划过程连成闭环，但当同时考虑的车辆增多时，策略组合会增加计算负担。本文只对目标车道后车进行局部辨识，并用85%累计概率控制进入博弈的响应数量。［25］",
"（10）":"（10）Liu等将驾驶员特征和驾驶意图估计与高斯过程轨迹预测结合，同时输出预测轨迹和不确定性，重点解决换道等高层意图变化带来的预测差异。本文的应用范围更集中，关注高速公路短时切入后的纵向响应，并在每一个候选切入位置和时刻下重新计算后车运动。［26］",
}
ROWS=[
["Chu等[7]","综述长期和短时驾驶风格辨识方法","归纳特征、分类器和应用场景","本文选择可在线计算的车头时距，并进一步连接换道响应"],
["吕能超等[10]","短时车头时距分类","证明约3 s窗口具有区分能力","本文输出后验概率，不停留在离散标签"],
["Xue等[11]","风险指标、DWT、SVM","从轨迹特征识别风险风格","本文描述跟车间隔偏好，并预测后车纵向运动"],
["Bhattacharyya等[12]","粒子滤波在线估计IDM参数","在线适应个体驾驶行为并保持模型可解释","本文用六点时距概率，直接服务换道博弈"],
["Higgs和Abbas[21]","跟驰片段切分与聚类","揭示同一驾驶员的行为时变性","本文用滚动窗口更新概率并检验短时预测"],
["Wang等[22]","NGSIM无监督分类与跟驰控制","比较保守、激进风格的安全和效率","本文保留三类内部的时距差异"],
["Hénein[23]","时变IDM与神经过程生成模型","生成已观测和未观测风格轨迹","本文采用更简单的六点概率表示"],
["Gindele等[24]","动态贝叶斯网络行为和轨迹联合估计","处理交互关系与观测噪声","本文聚焦目标车道后车的切入前跟驰"],
["Galceran等[25]","贝叶斯变点检测与多策略规划","把行为概率接入自车决策","本文以85%覆盖率控制博弈响应规模"],
["Liu等[26]","驾驶员特征、意图和高斯过程","输出带不确定性的轨迹预测","本文重心是切入后的纵向响应和候选方案重算"],
]

def set_cell(cell,text,bold=False):
    cell.text=''
    p=cell.paragraphs[0]; p.paragraph_format.space_after=Pt(0); p.paragraph_format.line_spacing=1.0
    r=p.add_run(text); r.font.name='宋体'; r.font.size=Pt(8.5); r.bold=bold
    cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER

def main():
    d=Document(SRC)
    # Replace the ten short review notes with fuller explanations.
    for p in d.paragraphs:
        for prefix,text in EXPANDED.items():
            if p.text.startswith(prefix):
                p.clear(); p.add_run(text); break
    # Insert a direct comparison table before the retained US-101 headway figure.
    anchor=next(p for p in d.paragraphs if p.text.startswith('为检验车头时距'))
    cap=anchor.insert_paragraph_before('表2.3　驾驶风格辨识与轨迹预测研究比较', style='Caption')
    cap.alignment=WD_ALIGN_PARAGRAPH.CENTER
    table=d.add_table(rows=1, cols=4)
    table.style='Normal Table'; table.alignment=WD_TABLE_ALIGNMENT.CENTER; table.autofit=False
    widths=[Cm(2.45),Cm(3.45),Cm(3.55),Cm(5.0)]
    for i,w in enumerate(widths):
        for cell in table.columns[i].cells: cell.width=w
    headers=['代表研究','辨识或预测方法','主要贡献','与本文的区别']
    for i,h in enumerate(headers): set_cell(table.rows[0].cells[i],h,True)
    for row in ROWS:
        cells=table.add_row().cells
        for i,t in enumerate(row): set_cell(cells[i],t)
    # Move table from document end to the anchor position, after the caption.
    tbl_el=table._element; tbl_el.getparent().remove(tbl_el); anchor._p.addprevious(tbl_el)
    # Renumber the existing parameter and cut-in error tables after the new table.
    for p in d.paragraphs:
        p.text=p.text.replace('表2.3　期望时距网格及驾驶风格辨识参数','表2.4　期望时距网格及驾驶风格辨识参数')
        p.text=p.text.replace('表2.3中的速度','表2.4中的速度')
        p.text=p.text.replace('表2.4　换道切入后后车终点车速的平均绝对误差','表2.5　换道切入后后车终点车速的平均绝对误差')
        p.text=p.text.replace('终点车速误差见表2.4','终点车速误差见表2.5')
    # Add an explicit positioning paragraph before the data distribution figure.
    anchor.insert_paragraph_before('综上，现有研究已经覆盖特征分类、聚类分析、参数在线估计、贝叶斯行为推断和概率轨迹预测。本文的贡献集中在应用链条，采用期望车头时距这一可解释变量，在每类内部保留两个辨识点，以在线贝叶斯方法得到六点后验概率，再把概率同时传递给连续预测、切入响应和第三章换道博弈。', style='Normal')
    # Keep the references heading on the next available page without a forced blank page.
    for p in d.paragraphs:
        if p.text.strip()=='本章参考文献': p.paragraph_format.page_break_before=False
    ref_seen=False
    for p in d.paragraphs:
        if p.text.strip()=='本章参考文献':
            ref_seen=True
            continue
        if ref_seen:
            p.paragraph_format.space_after=Pt(0)
            p.paragraph_format.line_spacing=1.0
            for r in p.runs:
                r.font.size=Pt(8.5)
    d.core_properties.title='第二章 目标车道后车驾驶风格辨识与纵向运动预测（完整文献综述版）'
    d.core_properties.comments='十篇文献完整综述，新增研究比较表，突出本文与已有方法在概率输出、类内差异和换道博弈接口上的区别'
    d.save(OUT); print(OUT)
if __name__=='__main__': main()
