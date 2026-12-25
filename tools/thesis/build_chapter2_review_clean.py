"""Build a standalone, concise Word review for Chapter 2 literature."""
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs" / "chapter2_literature_review_clean" / "chapter2_literature_review.docx"


ITEMS = [
    (
        "Chu等（2023）",
        "文章系统梳理了驾驶风格研究的常见路线，包括问卷调查、车辆轨迹特征、监督学习和无监督学习。文章比较了长期驾驶记录与短时观测的适用场景，指出车速、加速度和车头时距等运动特征可以用于短时驾驶风格分析。",
    ),
    (
        "吕能超等（2022）",
        "文章利用约3 s的短时跟车记录，以车头时距为主要指标区分不同驾驶风格。研究说明短时间窗口能够形成可区分的跟车类别，并将识别结果用于后续车辆行为预测。",
    ),
    (
        "Xue等（2019）",
        "文章使用车速、相对速度、车间距离和加速度等轨迹特征识别驾驶风险风格，并比较了不同特征提取方法和分类器。研究结果显示，离散小波变换与支持向量机组合能够较好地区分不同风险水平的驾驶行为。",
    ),
    (
        "Bhattacharyya等（2020）",
        "文章采用粒子滤波在线估计跟驰模型中的个体参数，使IDM能够随观测数据适应不同驾驶员。研究同时检验了参数更新对后车轨迹预测和安全性的影响，重点解决驾驶行为随时间变化的问题。",
    ),
    (
        "Higgs和Abbas（2013）",
        "文章提出两步式跟驰片段分割与聚类方法，从自然驾驶记录中提取具有相似行为的驾驶片段。研究发现，同一驾驶员在不同跟驰片段中也可能表现出不同的驾驶方式，说明驾驶行为具有时变性。",
    ),
    (
        "Wang等（2022）",
        "文章基于NGSIM轨迹数据区分保守型和激进型驾驶行为，并分别建立跟驰控制模型。研究比较了不同驾驶风格在安全距离、速度保持和加速度变化方面的差异。",
    ),
    (
        "Hénein（2022）",
        "文章将时变IDM与神经过程结合，建立受驾驶风格条件约束的生成式跟驰模型。模型能够根据已观测的跟车过程生成未来轨迹，也能够对观测不足的驾驶风格给出预测。",
    ),
    (
        "Gindele等（2010）",
        "文章建立动态贝叶斯网络，同时估计交通参与者的行为状态和车辆未来轨迹。模型把车辆交互关系、观测噪声和行为变化放在同一概率框架中，用于交通环境中的行为预测。",
    ),
    (
        "Galceran等（2017）",
        "文章使用基于贝叶斯变点检测的行为预测方法，识别邻车正在执行的离散驾驶策略。识别出的策略被送入多策略决策规划模块，用于处理自动驾驶中的不确定交互行为。",
    ),
    (
        "Liu等（2019）",
        "文章联合使用驾驶员特征和驾驶意图估计，并结合高斯过程生成带不确定性的车辆轨迹预测。研究重点是将驾驶员差异、意图变化和未来轨迹的概率范围放在同一预测流程中。",
    ),
]


SUMMARY = (
    "综合上述研究可以看出，现有驾驶风格研究已经形成了三条较清晰的路线。第一类方法从车速、加速度和车头时距等运动特征出发，对驾驶员进行离线分类或在线识别。第二类方法把驾驶风格写入IDM、动态贝叶斯网络或生成式模型，用于预测车辆未来运动。第三类方法进一步把风格信息与意图识别、车辆交互或轨迹预测结合起来。已有研究说明驾驶风格确实会影响跟车距离、加速度变化和轨迹预测误差，但不同研究对“风格”的定义、观测时间长度和输出形式并不统一。"
    "本文的区别在于，第二章不把驾驶风格只输出为一个固定标签，也不把风格参数直接当作换道决策结果。本文固定六个可解释的期望车头时距点，以切入前连续跟车记录为输入，使用在线贝叶斯推断得到六点后验概率，并同时给出短时纵向预测。得到的概率在第三章继续使用，在每个换道候选下重新计算目标车道后车响应，再通过累计概率筛选需要检查的响应集合。这样，第二章的输出同时承担辨识不确定性和为第三章提供可计算的后车响应范围两项作用。本文的贡献重点是把驾驶风格辨识、概率覆盖、换道响应和安全筛选串成一条可复核的计算链，而不是单独追求更复杂的分类器。"
)

GAPS = [
    ("短观测窗口下的概率是否可靠", "许多研究能够在较短记录上给出类别或参数，但不同数据集对短时距、长时距样本的概率覆盖和校准结果并不一致。尤其在后车刚经历切入、加速或制动时，最高概率类别是否仍然可信，需要同时报告概率校准和覆盖率，不能只报告分类正确率。"),
    ("驾驶风格与交通情境是否被混在一起", "同一驾驶员在不同交通密度、前车速度和换道冲突下可能采取不同动作。已有方法有的把这种变化看作驾驶风格变化，有的把它看作情境影响，尚未形成简单、可解释的分离标准。车头时距可以作为稳定的跟车偏好变量，但它不能单独说明驾驶员在切入事件中是否愿意让行。"),
    ("概率输出如何进入安全决策", "许多工作输出风格标签、模型参数或多条预测轨迹，但没有明确说明概率达到什么程度才需要把某种响应交给规划器检查，也没有统一处理概率很低但后果严重的响应。本文用累计概率覆盖选择响应集合，并对集合中的每一种响应分别做几何安全检查，正是针对这一接口问题。"),
    ("辨识结果的跨场景迁移", "在一个数据集或一种交通密度下得到的风格分类，换到另一种道路、车辆或仿真平台后可能发生偏移。现有工作通常强调预测误差下降，较少同时报告真实道路、合成跟车和闭环仿真之间的参数一致性。本文因此把真实轨迹检验、留出场景和CARLA闭环分开报告，不把一种平台的结果直接当成另一种平台的真值。"),
    ("风格变化与模型失配的区分", "当预测误差突然增大时，原因可能是驾驶员风格改变，也可能是前车动作、感知误差或模型没有覆盖到新的交互状态。仅凭误差大小更新风格概率容易把情境变化误认为驾驶风格变化。本文保留固定六点网格，并把新前车切入后的运动用于响应预测和结果检验，避免用未来真实轨迹反向更新辨识结果。"),
]


def set_run_font(run, size=10.5, bold=None):
    run.font.name = "宋体"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold


def add_page_field(paragraph):
    run = paragraph.add_run()
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    run._r.append(fld)


def build():
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Cm(2.5)
    section.bottom_margin = Cm(2.5)
    section.left_margin = Cm(2.7)
    section.right_margin = Cm(2.7)

    normal = doc.styles["Normal"]
    normal.font.name = "宋体"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    normal.font.size = Pt(10.5)
    normal.paragraph_format.line_spacing = 1.25
    normal.paragraph_format.space_after = Pt(6)

    for name, size, bold in (("Title", 16, True), ("Heading 1", 13, True), ("Heading 2", 11, True)):
        style = doc.styles[name]
        style.font.name = "黑体" if name != "Title" else "宋体"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), style.font.name)
        style.font.size = Pt(size)
        style.font.bold = bold

    title = doc.add_paragraph(style="Title")
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_run_font(title.add_run("第二章驾驶风格辨识与轨迹预测文献综述"), 16, True)

    intro = doc.add_paragraph()
    intro.paragraph_format.first_line_indent = Cm(0.74)
    set_run_font(intro.add_run("本节选取十篇与驾驶风格辨识、在线行为推断和车辆轨迹预测相关的研究，仅概括各文献的研究对象、采用方法和主要工作。"))

    for index, (label, body) in enumerate(ITEMS, 1):
        if index == 6:
            doc.add_page_break()
        heading = doc.add_paragraph(style="Heading 2")
        heading.paragraph_format.keep_with_next = True
        set_run_font(heading.add_run(f"{index}. {label}"), 11, True)
        paragraph = doc.add_paragraph()
        paragraph.paragraph_format.first_line_indent = Cm(0.74)
        set_run_font(paragraph.add_run(body), 10.5)

    heading = doc.add_paragraph(style="Heading 1")
    heading.paragraph_format.keep_with_next = True
    set_run_font(heading.add_run("文献汇总与本文贡献"), 13, True)
    for body in (SUMMARY[:SUMMARY.find("本文的区别")], SUMMARY[SUMMARY.find("本文的区别"):]):
        paragraph = doc.add_paragraph()
        paragraph.paragraph_format.first_line_indent = Cm(0.74)
        set_run_font(paragraph.add_run(body), 10.5)

    heading = doc.add_paragraph(style="Heading 1")
    heading.paragraph_format.keep_with_next = True
    set_run_font(heading.add_run("尚未充分解决的细微问题"), 13, True)
    note = doc.add_paragraph()
    note.paragraph_format.first_line_indent = Cm(0.74)
    set_run_font(note.add_run("从上述文献及近年的相关研究看，以下问题仍没有形成统一且适用于换道安全计算的解决方案。这里的表述是“尚未充分解决”，不把单篇论文的局部改进扩大为整个领域的空白。"), 10.5)
    for index, (label, body) in enumerate(GAPS, 1):
        paragraph = doc.add_paragraph()
        paragraph.paragraph_format.first_line_indent = Cm(0.74)
        set_run_font(paragraph.add_run(f"{index}. {label}。{body}"), 10.5)

    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_run_font(footer.add_run("第二章文献综述　"), 9)
    add_page_field(footer)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT)
    print(OUT)


if __name__ == "__main__":
    build()
