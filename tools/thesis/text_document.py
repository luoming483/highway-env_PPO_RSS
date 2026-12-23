"""Assemble the companion chapters as native Word content.

Use the documents Python environment. Pandoc converts only the math and is
available via pip install --target runs/thesis_text/depends pypandoc_binary==1.17
or --pandoc PATH. Source figures and prose remain untouched.
"""

import argparse
import json
import re
import shutil
import subprocess
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH as Align
from docx.enum.text import WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, Twips
from docx.text.paragraph import Paragraph
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "runs/thesis_text"
TEMPLATE = ROOT / "runs/thesis_chapter2_sync/chapter.docx"
CHAPTERS = ("chapter1", "chapter3", "chapter4_methods", "chapter4_results", "chapter5")
DOCS = ROOT / "docs/thesis_joint"
TAGS = re.compile(r"\\tag\{([^{}]+)\}")
MATH = re.compile(r"(\${1,2})(.+?)\1", re.DOTALL)
TABLE_WIDTH = 8844


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def chapter_labels(text):
    """Match chapter 2 in Word, preserving arithmetic, ranges, and filenames."""
    text = re.sub(r"([图表])\s*([1-5])-(\d+)", r"\1 \2.\3", text)
    text = re.sub(r"(\\tag\{[1-5])-(\d+\})", r"\1.\2", text)
    return re.sub(r"((?:公式|式)\s*[（(][1-5])-(\d+[）)])", r"\1.\2", text)


def equations(sources, pandoc):
    """One native OMML conversion. Keep each display number in a separate run."""
    snippets = {}
    for text in sources:
        for match in MATH.finditer(text):
            token = match[0]
            snippets[token] = TAGS.sub("", token).replace("$$\n", "$$").replace("\n$$", "$$")
    if not snippets:
        return {}
    proc = subprocess.run(
        [str(pandoc), "-f", "markdown", "-t", "docx", "-o", "-"],
        input="\n\n".join(snippets.values()).encode("utf8"),
        capture_output=True,
        check=False,
    )
    if proc.returncode or proc.stderr:
        raise ValueError(proc.stderr.decode("utf8", errors="replace"))
    math = Document(BytesIO(proc.stdout))._element.xpath(".//m:oMath")
    if len(math) != len(snippets):
        raise ValueError(f"Expected {len(snippets)} editable equations, got {len(math)}")
    return dict(zip(snippets, math, strict=True))


def math_run(p, math, size):
    elem = deepcopy(math)
    for run in elem.iter(qn("m:r")):
        # WPS otherwise renders digits as italic variables in native equations.
        if run.find(qn("m:rPr")) is None and re.fullmatch(r"[0-9.,]+", run.findtext(qn("m:t"), "")):
            style = OxmlElement("m:rPr")
            plain = OxmlElement("m:sty")
            plain.set(qn("m:val"), "p")
            style.append(plain)
            run.insert(0, style)
        props = run.find(qn("w:rPr"))
        if props is None:
            props = OxmlElement("w:rPr")
            run.insert(int(run.find(qn("m:rPr")) is not None), props)
        font = OxmlElement("w:rFonts")
        font.set(qn("w:ascii"), "Cambria Math")
        font.set(qn("w:hAnsi"), "Cambria Math")
        props.insert(0, font)
        for name in ("w:sz", "w:szCs"):
            child = props.find(qn(name))
            if child is None:
                child = OxmlElement(name)
                props.append(child)
            child.set(qn("w:val"), str(int(size * 2)))
    p._p.append(elem)


def inline(p, text, math, *, rpr=None, size=11.5):
    emphasize = False
    for part in re.split(r"(\$[^$]+\$|\*\*)", text):
        if not part:
            continue
        if part == "**":
            emphasize = not emphasize
        elif part in math:
            math_run(p, math[part], size)
        else:
            if "$" in part:
                raise ValueError("Unparsed math: " + part)
            run = p.add_run(part)
            if rpr is not None:
                run._r.insert(0, deepcopy(rpr))
            if emphasize:
                run.bold = True
    if emphasize:
        raise ValueError("Incomplete bold span: " + text)


def cloned_paragraph(document, sample):
    node = deepcopy(sample._p)
    for child in list(node):
        if child.tag != qn("w:pPr"):
            node.remove(child)
    document._element.body.insert_element_before(node, "w:sectPr")
    return Paragraph(node, document._body)


def lengths(text):
    return sum(1 if ord(x) > 255 else 0.55 for x in text)


def widths(key, cells):
    # Normalized column widths in the 15.6 cm text block.
    fixed = {
        "4.1": (20, 70, 10),
        "4.2": (21, 41, 38),
        "4.3": (15, 19, 20, 19, 27),
        "4.4": (15, 26, 27, 32),
        "4.5": (23, 12, 14, 17, 12, 22),
    }
    if key in fixed:
        result = fixed[key]
    else:
        result = [
            max(4, lengths(col[0]) * 0.72, max(lengths(s) for s in col[1:]) ** 0.87)
            for col in zip(*cells, strict=True)
        ]
    if len(result) != len(cells[0]):
        raise ValueError(f"Unexpected table structure {key}")
    values = [round(TABLE_WIDTH * x / sum(result)) for x in result]
    values[-1] += TABLE_WIDTH - sum(values)
    return list(map(Twips, values))


def three_line_table(doc, reference, key, src, math):
    cells = [[col.strip() for col in line.strip("|").split("|")] for line in src.splitlines()]
    if len(cells) < 3 or not all(re.fullmatch(":?-+:?", col) for col in cells[1]):
        raise ValueError("Expected a Markdown table")
    cells.pop(1)
    sizes = widths(key, cells)
    target = doc.add_table(len(cells), len(sizes))
    target._tbl.replace(target._tbl.tblPr, deepcopy(reference._tbl.tblPr))
    for column, width in zip(target.columns, sizes, strict=True):
        column.width = width
    for i, row in enumerate(target.rows):
        sample = reference.rows[min(i, 1)]
        row._tr.insert(0, deepcopy(sample._tr.trPr))
        for j, cell in enumerate(row.cells):
            origin = sample.cells[0]
            cell._tc.replace(cell._tc.tcPr, deepcopy(origin._tc.tcPr))
            cell.width = sizes[j]
            p = cell.paragraphs[0]
            p._p.insert(0, deepcopy(origin.paragraphs[0]._p.pPr))
            p.paragraph_format.keep_with_next = i < len(cells) - 1
            p.paragraph_format.keep_together = True
            content = cells[i][j]
            if i and ((key == "4.1" and j == 1) or (key == "4.2" and j > 0)):
                p.alignment = Align.LEFT
            if i and key == "4.4" and j:
                content = content.replace("（", "\n（")
            if not i and key in ("4.3", "4.4", "4.5"):
                content = content.replace("（", "\n（")
            if not i and key == "4.5" and j == 3:
                content = content.replace("变化", "\n变化")
            inline(p, content, math, rpr=origin.paragraphs[0].runs[0]._r.rPr, size=10)


def verify_content(doc, chapters, figures):
    """Compare every saved non-math text run, including all cells, in reading order."""

    def equation_label(match):
        tag = TAGS.search(match[0])
        return f"({tag[1]})" if tag else ""

    def compact(text):
        return re.sub(r"\s+", "", text)

    source = MATH.sub(equation_label, "\n".join(chapters))
    source = re.sub(r"^#{1,3} +", "", source, flags=re.MULTILINE)
    source = re.sub(r"!\[([^\]]+)\]\([^)]+\)", r"\1", source)
    source = re.sub(r"^\|[ :|\-]+\|$", "", source, flags=re.MULTILINE)
    source = compact(source.replace("**", "").replace("|", ""))
    target = compact("".join(doc._element.xpath(".//w:t/text()")))
    if source != target:
        i = next(
            (n for n, (a, b) in enumerate(zip(source, target)) if a != b), min(len(source), len(target))
        )
        raise ValueError(
            f"Source/Word mismatch at {i}: {source[i : i + 28]!r} vs {target[i : i + 28]!r}"
        )
    images = [
        sha256(doc.part.related_parts[blip.get(qn("r:embed"))].blob).hexdigest()
        for blip in doc._element.xpath(".//a:blip")
    ]
    if images != figures:
        raise ValueError("Source and embedded images differ")


def build(sources, output, template, pandoc):
    content = {p: chapter_labels(p.read_text(encoding="utf-8-sig").strip()) for p in sources}
    math = equations(content.values(), pandoc)
    doc = Document(template)
    ps, table = doc.paragraphs, doc.tables[0]
    if [ps[i].style.name for i in (0, 2, 3, 10)] != ["Heading 1", "Heading 2", "Heading 3", "Normal"]:
        raise ValueError("Unexpected source chapter")
    body = doc._element.body
    for item in list(body):
        if item.tag != qn("w:sectPr"):
            body.remove(item)
    for rid, rel in list(doc.part.rels.items()):
        if rel.reltype.split("/")[-1] in ("image", "hyperlink"):
            doc.part.drop_rel(rid)
    headings, labels, tags, figures, sources_used = [], [], [], [], {}
    last = None
    section = None
    for src, text in content.items():
        sources_used[str(src.relative_to(ROOT))] = digest(src)
        blocks = [b.strip() for b in re.split(r"\n[ \t]*\n+", text) if b.strip()]
        for index, block in enumerate(blocks):
            heading = re.fullmatch(r"(#{1,3}) +([^\n]+)", block)
            label = re.fullmatch(r"表\s*(\d+[.]\d+)[ \t　]+(.+)", block.strip("*"))
            figure = re.fullmatch(r"!\[([^\]]+)\]\(([^)]+)\)", block)
            if heading:
                level = len(heading[1])
                section = heading[2].split()[0]
                p = cloned_paragraph(doc, ps[(0, 2, 3)[level - 1]])
                if level == 1:
                    p.paragraph_format.page_break_before = bool(headings)
                    headings.append(heading[2])
                inline(p, heading[2], math)
            elif block.startswith("$$"):
                if last is not None:
                    last.paragraph_format.keep_with_next = True
                p = cloned_paragraph(doc, ps[10])
                number = TAGS.search(block)
                p.add_run("\t")
                math_run(p, math[block], 12.5)
                if number:
                    tags.append(number[1])
                    p.add_run(f"\t({number[1]})")
                p.paragraph_format.keep_with_next = False
            elif label and index + 1 < len(blocks) and blocks[index + 1].startswith("|"):
                labels.append(label[1])
                p = cloned_paragraph(doc, ps[21])
                inline(p, block.strip("*"), math, rpr=ps[21].runs[0]._r.rPr)
            elif block.startswith("|"):
                three_line_table(doc, table, labels[-1], block, math)
                last = None
                continue
            elif figure:
                path = (src.parent / figure[2]).resolve()
                sources_used[str(path.relative_to(ROOT))] = digest(path)
                figures.append(sources_used[str(path.relative_to(ROOT))])
                with Image.open(path) as img:
                    width = min(15.50, 13.4 * img.width / img.height)
                p = cloned_paragraph(doc, ps[5])
                p.paragraph_format.keep_with_next = True
                shape = p.add_run().add_picture(str(path), width=Cm(width))
                shape._inline.docPr.set("descr", figure[1])
                p = cloned_paragraph(doc, ps[6])
                inline(p, figure[1], math, rpr=ps[6].runs[0]._r.rPr)
            else:
                p = cloned_paragraph(doc, ps[1])
                p.paragraph_format.widow_control = True
                # Keep the response comparison and chapter summary on one page.
                if section in ("3.4.3", "3.5"):
                    p.paragraph_format.line_spacing = Pt(19.5)
                if section == "4.5.3":
                    p.paragraph_format.keep_together = True
                if "$" in block:
                    p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.AT_LEAST
                inline(p, "".join(block.splitlines()), math)
            last = p
    if len(set(tags)) != len(tags) or len(set(labels)) != len(labels) or len(labels) != len(doc.tables):
        raise ValueError("Duplicated or missing equation numbers or table captions")
    doc.core_properties.title = "高速公路换道决策与轨迹规划"
    doc.core_properties.author = ""
    doc.core_properties.last_modified_by = ""
    doc.core_properties.comments = ""
    doc.save(output)
    verify = Document(output)
    verify_content(verify, content.values(), figures)
    nmath = len(verify._element.xpath(".//m:oMath"))
    if nmath != sum(len(MATH.findall(s)) for s in content.values()):
        raise ValueError("Equation count mismatch")
    with ZipFile(output) as saved:
        if saved.testzip():
            raise ValueError("Damaged Word package")
    meta = {
        "inputs": sources_used,
        "reference": digest(template),
        "document": digest(output),
        "chapters": headings,
        "paragraphs": len(verify.paragraphs),
        "table_labels": labels,
        "math_objects": nmath,
        "equations": tags,
        "figures": len(verify.inline_shapes),
    }
    output.with_suffix(".json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf8"
    )
    print(output, headings, labels, tags, nmath)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chapters", nargs="*", default=CHAPTERS)
    parser.add_argument("--out", type=Path, default=WORK)
    parser.add_argument("--template", type=Path, default=TEMPLATE)
    parser.add_argument("--pandoc", type=Path, default=WORK / "depends/pypandoc/files/pandoc.exe")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    program = args.pandoc if args.pandoc.exists() else shutil.which("pandoc")
    if not program:
        parser.error("Install pypandoc_binary into runs/thesis_text/depends or supply --pandoc")
    build(
        [DOCS / f"{c}.zh-CN.md" for c in args.chapters], args.out / "text.docx", args.template, program
    )
