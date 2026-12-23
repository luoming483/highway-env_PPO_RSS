"""Insert the native 14-page Chapter 2 and verify both sources after WPS pagination."""
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re

from docx import Document
from docx.oxml.ns import qn
import pypdf
from PIL import Image, ImageChops


RUNS = Path(__file__).resolve().parents[2]/"runs"
CH2 = RUNS/"thesis_chapter2_sync/chapter.docx"
OTHER = RUNS/"thesis_text/text.docx"
OUT = RUNS/"thesis_bound/text.docx"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def build():
    meta = json.loads(OTHER.with_suffix(".json").read_text(encoding="utf8"))
    if meta["reference"] != digest(CH2) or meta["document"] != digest(OTHER):
        raise ValueError("Generate and verify both chapters before binding")
    book, other = Document(CH2), Document(OTHER)
    first = book.paragraphs[0]
    first.paragraph_format.page_break_before = True
    boundary, = [p for p in other.paragraphs if p.text == meta["chapters"][1]]
    insertion = other._element.body.index(boundary._p)
    shapes = len(book.inline_shapes)
    expected = shapes + len(other.inline_shapes)
    equations = sum(len(d._element.xpath(".//m:oMath")) for d in (book, other))
    for i, node in enumerate(other._element.body):
        if node.tag == qn("w:sectPr"):
            continue
        block = deepcopy(node)
        for image in block.xpath(".//a:blip"):
            blob = other.part.related_parts[image.get(qn("r:embed"))].blob
            rid, _ = book.part.get_or_add_image(BytesIO(blob))
            image.set(qn("r:embed"), rid)
        for drawing in block.xpath(".//wp:docPr"):
            shapes += 1
            drawing.set("id", str(shapes))
            drawing.set("name", f"Picture {shapes}")
        if i < insertion:
            first._p.addprevious(block)
        else:
            book._element.body.insert_element_before(block, "w:sectPr")
    book.core_properties.title = other.core_properties.title
    OUT.parent.mkdir(exist_ok=True)
    book.save(OUT)
    check = Document(OUT)
    if len(check.inline_shapes) != expected or len(check._element.xpath(".//m:oMath")) != equations:
        raise ValueError("Missing figure or formula")
    info = dict(document=digest(OUT), chapter2=digest(CH2), other=digest(OTHER),
                chapter1_pages=meta["page_numbers"][boundary.text]-1,
                figures=expected, tables=len(check.tables), math_objects=equations)
    OUT.with_suffix(".json").write_text(json.dumps(info,indent=2),encoding="utf8")


def pages(path):
    result = []
    for n, page in enumerate(pypdf.PdfReader(path.with_suffix(".pdf")).pages,1):
        text = re.sub(r"\s+", "", page.extract_text())
        if not text.startswith(str(n)):
            raise ValueError((path, n, text[:12]))
        result.append(text[len(str(n)):])
    return result


def verify():
    info = json.loads(OUT.with_suffix(".json").read_text(encoding="utf8"))
    for label, path in (("document", OUT), ("chapter2", CH2), ("other", OTHER)):
        if digest(path) != info[label]:
            raise ValueError(path)
    split = info["chapter1_pages"]
    before, middle, final = pages(OTHER), pages(CH2), pages(OUT)
    expected = before[:split]+middle+before[split:]
    if len(middle) != 14 or len(final) != len(expected):
        raise ValueError((len(middle),len(expected),len(final)))
    visual_matches = []
    for n, (a,b) in enumerate(zip(expected,final,strict=True),1):
        if a != b:
            # WPS sometimes maps math glyphs to lone UTF-16 surrogates in PDF.
            # Accept such a mismatch only for pixel-identical printed bodies.
            source, page = (CH2, n-split) if split < n <= split+len(middle) else (
                OTHER,n if n<=split else n-len(middle))
            def body(doc, number):
                with Image.open(doc.parent/f"page-{number:02d}.png") as img:
                    return img.convert("RGB").crop((0,0,img.width,int(img.height*.93)))
            if (re.sub(r"[\ud800-\udfff]", "", a) == re.sub(r"[\ud800-\udfff]", "", b)
                    and not ImageChops.difference(body(source,page),body(OUT,n)).getbbox()):
                visual_matches.append(n)
                continue
            pos = next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))
            raise ValueError((n,pos,a[pos:pos+24],b[pos:pos+24]))
    info.update(pages=len(final), chapter2_pages=len(middle), pdf=digest(OUT.with_suffix(".pdf")),
                all_pages_match=True, math_glyph_pages_pixel_matched=visual_matches)
    OUT.with_suffix(".json").write_text(json.dumps(info,indent=2),encoding="utf8")
    print(info)


if __name__ == "__main__":
    import sys
    verify() if "--verify" in sys.argv else build()
