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

    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_run_font(footer.add_run("第二章文献综述　"), 9)
    add_page_field(footer)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT)
    print(OUT)


if __name__ == "__main__":
    build()
