"""Update a copy of the 14-page manuscript from chapter2_results.py (document runtime)."""
import argparse
import csv
from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
import io
import json
from pathlib import Path
import re

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT/"runs/chapter2_added14/chapter.docx"
TEMPLATE_HASH = "2bba68398f30d7aa7d97592d0aa41863d3d66c2f246c614f7592247d944da17d"
DEFAULT = ROOT/"runs/thesis_chapter2_sync"
CAPTION = "首选类别的概率校准与多类跟驰风格的覆盖率"


def overwrite(paragraph, value):
    """Use the original paragraph and the first run's formatting for revised prose."""
    if paragraph._p.xpath(".//w:instrText|.//w:drawing|.//m:oMath|.//w:hyperlink"):
        raise ValueError("Do not overwrite a paragraph with fields, equations, figures or links")
    first = paragraph.runs[0]._r
    for run in paragraph.runs[1:]:
        paragraph._p.remove(run._r)
    segments = re.split(r"([TLPVπbpH]_i|P_c|I_c)", value)
    paragraph.runs[0].text = segments[0]
    for index, text in enumerate(segments[1:], 1):
        if index % 2 == 1:
            paragraph.add_run(text[0]).italic = True
            run = paragraph.add_run(text[-1])
            run.italic = True
            run.font.subscript = True
        elif text:
            paragraph._p.append(deepcopy(first))
            paragraph.runs[-1].text = text


def word_math(paragraph, model):
    """Extend the existing relative likelihood equation, preserving its native number."""
    if not model["use_variation"]:
        raise ValueError("Expected the established variable error model")
    math = paragraph._p.xpath("./m:oMath")[0]
    template = next(math.iter(qn("m:r")))
    def text(value):
        node = deepcopy(template)
        node.find(qn("m:t")).text = value
        return node
    def squared(value):
        node = OxmlElement("m:sSup")
        for tag, val in (("m:e",value),("m:sup","2")):
            child = OxmlElement(tag)
            child.append(text(val))
            node.append(child)
        return node
    coefficient = model["variation_weight"]
    term = "" if coefficient == 1 else f"{coefficient:g}"
    math.extend([text(",      "), squared("σ"), text(" = "), squared(f"{model['sigma']:g}"),
                 text(f" + {term}Q   (n ≥ 2)")])


def trajectory_equation(paragraph):
    """Make both predicted quantities in (2.11) editable hats with native subscripts."""
    math, = paragraph._p.xpath("./m:oMath")
    # Reuse the dot size and style of the existing p_i in this equation.
    pattern = math.find(qn("m:sSub"))
    for prefix, symbol in (("", "v"), (",       ", "x")):
        original, = [r for r in math.findall(qn("m:r"))
                     if r.find(qn("m:t")).text == prefix + symbol + "\u0302_j = "]
        if prefix:
            comma = deepcopy(original)
            comma.find(qn("m:t")).text = prefix
            original.addprevious(comma)
        indexed = deepcopy(pattern)
        base = indexed.find(qn("m:e"))
        run = base.find(qn("m:r"))
        run.find(qn("m:t")).text = symbol
        accent = OxmlElement("m:acc")
        props = OxmlElement("m:accPr")
        mark = OxmlElement("m:chr")
        mark.set(qn("m:val"), "\u0302")
        props.append(mark)
        accent.append(props)
        letter = OxmlElement("m:e")
        letter.append(run)
        accent.append(letter)
        base.append(accent)
        indexed.find(qn("m:sub")).find(".//"+qn("m:t")).text = "j"
        original.addprevious(indexed)
        original.find(qn("m:t")).text = " = "


def prob_text(p):
    if abs(round(p, 4)-p) < 1.e-10:
        return f"{p:.4f}".rstrip("0")
    f = Fraction(p).limit_denominator(500)
    return str(f) if abs(float(f)-p)<1.e-10 else f"{p:.5f}"


def settings_table(table, data):
    model = data["model"]
    prior = model["prior"]
    # Add the braking coefficient only for a per-node fit. Preserve three-line borders.
    custom = len(set(data["brakes"])) > 1 or data["brakes"][0] != 2.
    if custom:
        table.add_column(Cm(3.1))
        for row in table.rows:
            new, previous = row.cells[-1]._tc, row.cells[-2]._tc
            new.getparent().replace(new, deepcopy(previous))
    widths = [16,21,22,21,20] if custom else [19,24,29,28]
    headers = ["跟驰风格", "时距 / s", "先验概率", "速度 / (m/s)", "减速度 / (m/s²)"]
    for j, (width, col) in enumerate(zip(widths,table.columns, strict=True)):
        col.width = Cm(15.6*width/100)
        for i,cell in enumerate(col.cells):
            cell.width = col.width
            if i == 0:
                content = headers[j]
            elif j == 0:
                continue
            else:
                values = [prior["headways"], prior["weights"], data["speeds"], data["brakes"]][j-1]
                fmt = [lambda v:f"{v:.2f}", prob_text, lambda v:f"{v:g}", lambda v:f"{v:g}"][j-1]
                content = "，".join(fmt(v) for v in values[2*i-2:2*i])
            overwrite(cell.paragraphs[0], content)
    return custom


def paragraphs(doc, result):
    ps = doc.paragraphs
    model, ex = result["model"], result["example"]
    custom = settings_table(doc.tables[2], result)
    prior = model["prior"]["weights"]
    classes = [sum(prior[i:i+2]) for i in range(0,6,2)]
    if not model["correct_speed"]:
        raise ValueError("Expected a joint cruise correction")
    overwrite(ps[54], "式中，P(H_i) 为观测前的判断，称为先验概率。似然 p(D|H_i) 表示第 i 种跟车方式对这段记录的解释程度。将二者的乘积除以所有乘积之和，得到后验概率 P(H_i|D)。各方式的似然相等时，观测前后的概率相同。")
    overwrite(ps[55], "图2.3中，同一车距下短时距型后车可能加速，长时距型后车则可能减速。若实际减速度接近后者的计算值，这段记录就更支持长时距型。")
    overwrite(ps[58], "以0.70、1.30和2.00 s为代表时距，取相邻中点1.00、1.65 s为分界，边界归入较短一类。在两处分界两侧各取一点，短、长时距型再各补一点。比较88组网格与参数组合，保留正确率达到70%、覆盖率达到85%的38组，再按三类概率与设定类别间的平方偏差选定六点。")
    note = "表中速度与舒适减速度仅用于辨识。" if custom else "表中速度用于辨识。"
    cruise = f"车速较高且车距充足时，按最近一段起点的跟车状态修正速度参数。以{model['cruise_reference']:g} m/s为参考，按加速度在±0.18 m/s²内反算巡航速度，上限为{model['cruise_limit']:g} m/s。"
    overwrite(ps[60], note+cruise+"三类先验依次为"+"、".join(f"{p:.2%}".replace(".00%","%") for p in classes)+"，仅作初始权重。")
    wording = "以表2.3各点的舒适减速度代入式（2.4），" if custom else ""
    overwrite(ps[62], "取观测间隔 Δt＝0.5 s。"+wording+"由区间起点的车速和净距计算加速度。第 k 段实测平均加速度与第 i 个时距点计算值之差为")
    overwrite(ps[64], "设 n 段误差独立且服从零均值正态分布。仅有一段时，标准差 σ 取1.15 m/s²。从第二段起，记相邻实测加速度之差的平方均值为 Q。波动越大，单次偏差影响越小。由相对似然 L_i 和先验概率 π_i 得后验概率 p_i。")
    word_math(ps[65], model)
    overwrite(ps[67],"将同类两点的概率相加可得类别概率 P_c。以 I_c 表示第 c 类的时距点下标集合，平均期望时距按六点概率加权计算，有")
    first, online = ex["first"], ex["online"]
    last = first[-1]
    overwrite(ps[69], f"图2.7中，初始净距为{ex['state']['gap']:.2f} m，前车速度为{ex['state']['lead_speed']:.2f} m/s。0.5 s内后车由{online[0]['speed']:.2f} m/s减速至{online[1]['speed']:.2f} m/s，平均加速度为{last['observation']:.2f} m/s²。".replace("-","−"))
    overwrite(ps[72], f"期望时距为{last['headway']:.2f} s时，计算加速度为{last['estimate']:.2f} m/s²，与虚线所示的实测值接近。按式（2.8）求得该点的相对似然为{last['likelihood']:.4f}。结合先验概率，按式（2.9）得该点的后验概率为{last['posterior']:.2%}，与{first[-2]['headway']:.2f} s处的{first[-2]['posterior']:.2%}合并，长时距型的概率为{online[1]['long']:.2%}。".replace("-","−"))
    overwrite(ps[73], f"由式（2.10）可得，首次更新后，平均期望时距由{online[0]['mean']:.2f} s变为{online[1]['mean']:.2f} s。此后每隔0.5 s更新一次，最多使用最近5 s内的10个完整区间。每次从表2.3的先验出发，避免重复计入相邻窗口内相同的观测。连续更新结果如图2.8所示。")
    overwrite(ps[76], f"图2.8（a）中，后车在短暂匀速后再次减速。图2.8（b）每根柱子表示同一时刻三类跟驰风格的概率。观测至3 s和5 s时，长时距型的概率分别为{online[6]['long']:.1%}和{online[-1]['long']:.1%}。")
    if result["label"] == "thesis":
        ps[58].add_run("固定六点后对照10组参数，先检验概率校准和短时距型辨识效果，再将两类跟驰和换道前观测的评分等权平均，选取平均平方偏差最小的合格组合。")
    overwrite(ps[78], "实测轨迹未提供驾驶员期望时距。本文在0.65～2.25 s内均匀抽取期望时距，用IDM和线性跟驰模型分别生成后车轨迹。两组共用初始条件、前车运动和观测噪声。参数确定后，另取两批共24 000个工况，每次观测5 s，加速度观测噪声的标准差为0.75 m/s²。")
    overwrite(ps[79], "将概率最高的一类称为首选类别，首选与设定类别相同的样本比例为正确率。进一步按概率由高到低选取类别，直至累计概率达到85%，所选类别包含设定类别的样本比例为覆盖率。")
    ps[81].runs[-1].text = "  "+CAPTION
    a,b = [result["synthetic"][key] for key in ("idm","linear")]
    overwrite(ps[82], f"图2.9（a）以50%、60%、70%、80%、90%和95%为界，按首选类别的概率分组。各点越靠近虚线，平均预测概率与实际正确率越接近。按各组样本数对两者的绝对差加权平均，IDM和线性跟驰组的校准误差分别为{100*a['calibration_error']:.2f}和{100*b['calibration_error']:.2f}个百分点。")
    overwrite(ps[83], f"图2.9（b）中，两组首选正确率分别为{a['accuracy']:.1%}和{b['accuracy']:.1%}。按85%累计概率筛选后，平均保留{a['mean_set_size']:.2f}类和{b['mean_set_size']:.2f}类，实际覆盖率分别为{a['coverage85']:.1%}和{b['coverage85']:.1%}。")
    if result["label"] == "thesis":
        source, = [Path(p) for p in result["inputs"] if Path(p).name=="holdout_summary.csv"]
        with source.open(encoding="utf8",newline="") as stream:
            old = {r["law"]:float(r["calibration_error"])*100 for r in csv.DictReader(stream)
                   if r["model"]=="shared"}
        overwrite(ps[82], f"图2.9（a）以50%、60%、70%、80%、90%和95%为界，按首选概率分组。各点越靠近虚线，平均概率与实际正确率越接近。按样本数对各组绝对差加权平均，得到校准误差。固定六个时距点并调整辨识参数后，IDM组和线性跟驰组的校准误差分别由{old['idm']:.2f}和{old['linear']:.2f}个百分点降至{100*a['calibration_error']:.2f}和{100*b['calibration_error']:.2f}个百分点。")
        ps[83].add_run(f"其中，IDM组短时距型车辆首选判对的比例为{a['short_recall']:.1%}，保留多类后有{a['short_covered']:.1%}的短时距型车辆被纳入考虑。")
    trajectory_equation(ps[87])
    f = result["following"]
    v = f["spread"]
    probs = "、".join(f"{p:.1%}" if p>=.0005 else "不足0.1%" for p in f["probabilities"])
    overwrite(ps[92], f"图2.10中，短、中、长时距型的概率依次为{probs}。1.6 s后三类后车的预测位移分别为{v['short']:.2f}、{v['middle']:.2f}和{v['long']:.2f} m，后验加权位移为{v['posterior']:.2f} m，实测位移为{v['measured']:.2f} m。")
    ps[92].paragraph_format.keep_together = True
    pr, po = f["prior"], f["posterior"]
    overwrite(ps[96], f"图2.11中，按后验概率加权后，终点车速的平均绝对误差由{pr['speed']:.4f} m/s降至{po['speed']:.4f} m/s，终点位移的平均绝对误差由{pr['displacement']:.4f} m降至{po['displacement']:.4f} m。")
    c = result["cutins"]
    for i, name in enumerate(("cutin","hee"),1):
        for j, key in enumerate(("prior","posterior"),2):
            overwrite(doc.tables[3].cell(i,j).paragraphs[0],f"{c[name][key]:.4f}")
    diff = c["displacement_error"]
    direction = "落后" if diff>0 else "超前"
    overwrite(ps[114], f"图2.12中的阴影表示后车保持原有车速的反应阶段。图2.12（b）给出实测位移与预测位移之差。1.6 s后，预测位置比实测位置{direction}约{abs(diff):.2f} m。")
    overwrite(ps[118],"表2.4中，两种方法的误差接近。将同一事件六个预测车速的最大值与最小值之差称为极差。按实际净时距分组，计算各组的平均极差，结果见图2.13。")
    gap = {source:[x["mean"] for x in c["groups"] if x["source"] == source] for source in ("cutin","hee")}
    if any(not low > mid > high for low,mid,high in gap.values()):
        raise ValueError("Revisit discussion of the speed ranges")
    overwrite(ps[121],f"图2.13中，净时距不超过1 s时，US-101和HEE数据中预测车速的平均极差分别为{gap['cutin'][0]:.3f}和{gap['hee'][0]:.3f} m/s。净时距大于1.65 s时，两者降至{gap['cutin'][2]:.3f}和{gap['hee'][2]:.3f} m/s。间距充足时，式（2.14）中的间距不足项可降至零，调整各时距点的概率对预测结果影响较小。这里的极差反映不同跟驰偏好下的预测差异，预测精度仍由实测误差评价。")
    overwrite(ps[126],"图2.14中，红色虚线为自车相对后车的轨迹。自车先拉开距离再驶入，后车更易保持原有车速。两个方案共用切入前辨识得到的风格概率。")
    overwrite(ps[127],"本章用1.6 s的实测轨迹检验预测结果。第三章需要比较尚未执行的方案，因此按式（2.10）合并六点概率，按85%累计概率选取类别，以0.70、1.30和2.00 s为代表时距。对每个前插方案，按预计切入位置和时刻重新求解各类后车响应，逐一检查净距与碰撞时间。")
    overwrite(ps[129],"本章研究了前车发生更换时，如何利用后车原有的跟驰记录预测其运动。")
    overwrite(ps[130],"（1）在三类时距内各设两个计算点，按最近5 s内的跟车加速度偏差更新六点概率，既保留同类差异，又可合并为三类供换道决策使用。")
    overwrite(ps[131],"（2）切入时保留跟驰偏好，按新前车的速度与净距重算后车响应。564次切入的分析表明，净时距较短时，预测车速随跟驰偏好的变化更明显。")
    gains = [1.-po[k]/pr[k] for k in ("speed","displacement")]
    if min(gains)<0:
        raise ValueError("Update the results discussion before reporting a regression")
    overwrite(ps[132], f"（3）在US-101连续跟驰检验中，相较于先验加权，后验加权使终点车速和位移的平均绝对误差分别降低{gains[0]:.1%}和{gains[1]:.1%}。")


def build(directory, template=TEMPLATE):
    if sha256(template.read_bytes()).hexdigest()!=TEMPLATE_HASH:
        raise ValueError("Expected the unchanged 14-page source manuscript")
    result = json.loads((directory/"results.json").read_text(encoding="utf8"))
    for path, digest in result["inputs"].items():
        if sha256(Path(path).read_bytes()).hexdigest()!=digest:
            raise ValueError(f"Experiment changed, rebuild figures first: {path}")
    doc = Document(template)
    paragraphs(doc, result)
    for i in range(7,14):
        raw = (directory/f"fig{i}.png").read_bytes()
        if sha256(raw).hexdigest()!=result["images"][f"fig{i}.png"]:
            raise ValueError(f"Image mismatch {i}")
        shape = doc.inline_shapes[i-1]
        key = shape._inline.graphic.graphicData.pic.blipFill.blip.embed
        doc.part.related_parts[key]._blob = raw
        with Image.open(io.BytesIO(raw)) as im:
            shape.height = round(shape.width*im.height/im.width)
        if i == 9:
            shape._inline.docPr.set("descr", CAPTION)
    destination = directory/"chapter.docx"
    if destination.resolve() == template.resolve():
        raise ValueError("Use a separate output directory")
    if directory.resolve() == DEFAULT.resolve() and result["label"] != "thesis":
        raise ValueError("Put preview drafts in a separate working directory")
    doc.save(destination)
    saved = Document(destination)
    assert len(saved.tables)==4 and len(saved.inline_shapes)==14
    assert len(saved._element.xpath(".//m:oMath"))==16
    assert len(saved._element.xpath(".//w:hyperlink"))==len(Document(template)._element.xpath(".//w:hyperlink"))
    for i, shape in enumerate(saved.inline_shapes, 1):
        if 7 <= i <= 13:
            key = shape._inline.graphic.graphicData.pic.blipFill.blip.embed
            assert sha256(saved.part.related_parts[key].blob).hexdigest()==result["images"][f"fig{i}.png"]
    for line in ("三点辨识结果","0.95，0.99","1.90，2.10","相应的三点","例如"):
        if line in saved._element.xml:
            raise ValueError(f"Unexpected legacy text: {line}")
    print(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=DEFAULT)
    build(parser.parse_args().directory)
