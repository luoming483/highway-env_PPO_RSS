"""Common rendering, matched inference, publication tables and PDF preflight."""
from pathlib import Path
import json
import re
import xml.etree.ElementTree as ET

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import pymupdf
from scipy.stats import binomtest, wilcoxon

from tools.figure_font import register
from tools.sync_and_verify_acceptance import DESKTOP, package, put, target

ROOT = Path(__file__).resolve().parents[1]
WIDTH = 14.6/2.54
TEAL, AMBER, BLUE, SLATE, RED = COLORS = ["#1B8A83", "#CC8B2C", "#2672A7", "#697987", "#B83A2D"]


def paired(delta, *, signed_rank=False):
    """Bootstrap paired means. Keep the original sign test for Chapter 2."""
    x = np.asarray(delta, dtype=float)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("Incomplete pairs")
    rng = np.random.default_rng(20261215)
    draws = np.concatenate([rng.choice(x, (500, len(x))).mean(axis=1) for _ in range(20)])
    lo, hi = np.quantile(draws, [.025, .975])
    n = np.count_nonzero(x)
    if not n:
        p = 1.  # No ranks remain after discarding zero differences.
    elif signed_rank:
        p = wilcoxon(x, zero_method="wilcox", alternative="two-sided").pvalue
    else:
        p = binomtest(np.count_nonzero(x > 0), n).pvalue
    return dict(n=len(x), nonzero=n, mean=x.mean(), low=lo, high=hi, p=p)


def holm(records):
    df = pd.DataFrame(records)
    ordered = df.p.sort_values()
    df["holm"] = (ordered*np.arange(len(df), 0, -1)).cummax().clip(upper=1.)
    return df


def grid(rows, cols, height):
    fig, axes = plt.subplots(rows, cols, figsize=(WIDTH, height/2.54), layout="constrained")
    fig.get_layout_engine().set(w_pad=.065, h_pad=.07, wspace=.04, hspace=.055)
    for ax in np.ravel(axes):
        ax.grid(axis="y", lw=.48, color="#dfe5e8")
        ax.set_axisbelow(True)
    return fig, axes


def title(ax, label):
    ax.set_title(label, loc="left", pad=5, color="#1c3446")


def check(base):
    with pymupdf.open(base.with_suffix(".pdf")) as doc:
        page = doc[0]
        text = page.get_text()
        fonts = page.get_fonts()
        assert len(doc) == 1 and text.strip() and "\ufffd" not in text
        assert abs(page.rect.width*2.54/72-14.6) < .002
        assert fonts and all(doc.extract_font(f[0])[3] and f[2] != "Type3" for f in fonts)
        assert all(page.rect.contains(pymupdf.Rect(*w[:4])) for w in page.get_text("words"))
        names = sorted({f[3] for f in fonts})
        assert any("ThesisTimesSimSun" in f for f in names)
        width = page.rect.width*2.54/72
    with Image.open(base.with_suffix(".png")) as png:
        dpi = png.info["dpi"]
        assert all(abs(d-600)<.05 for d in dpi) and abs(png.width-WIDTH*600)<=1
    svg = ET.parse(base.with_suffix(".svg"))
    nodes = svg.findall(".//{http://www.w3.org/2000/svg}text")
    assert nodes
    for node in nodes:
        raw_txt = "".join(node.itertext()).strip()
        cleaned = re.sub(r"^\([a-f]\)\s*", "", raw_txt)
        assert not any(ch in cleaned for ch in "()（）"), f"Parenthetical text found in {base.name}: {raw_txt}"
    return dict(figure=base.name, fonts=names, width_cm=width, dpi=dpi, passed=True)


class Journal:
    def __init__(self, chapter):
        mpl.rcParams.update({"font.family": register(), "mathtext.fontset": "stix", "pdf.fonttype": 42,
                             "svg.fonttype": "none", "font.size": 8.4, "axes.titlesize": 9.3,
                             "axes.labelsize": 8.4, "xtick.labelsize": 7.6, "ytick.labelsize": 7.6,
                             "legend.fontsize": 7.5, "legend.frameon": False, "legend.handlelength": 1.95,
                             "legend.columnspacing": 1.05, "lines.linewidth": 2.15,
                             "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .78,
                             "axes.prop_cycle": mpl.cycler(color=COLORS), "axes.unicode_minus": False,
                             "savefig.dpi": 600, "axes.labelpad": 3, "xtick.major.size": 2.6,
                             "ytick.major.size": 2.6})
        self.out = ROOT/"runs"/f"chapter{chapter}"
        self.data = self.out/"data"
        self.figs = self.out/"figs"
        self.table_dir = self.out/"tables"
        self.qa = self.out/"qa"
        self.dest = package(DESKTOP, chapter)
        for folder in (self.data, self.figs, self.table_dir, self.qa):
            folder.mkdir(parents=True, exist_ok=True)
        self.files, self.reports, self.tables = [], [], []

    def save(self, fig, name):
        for ext in ("pdf", "svg", "png"):
            path = self.figs/f"{name}.{ext}"
            fig.savefig(path)
            if ext == "svg":
                # The merged font is process-local. Keep installed fallbacks
                # available when the text is edited outside Matplotlib.
                svg = path.read_text(encoding="utf8")
                family = "'Thesis Times SimSun'"
                path.write_text(svg.replace(family, family+", 'Times New Roman', SimSun, serif"),
                                encoding="utf8")
            self.files.append(path)
        plt.close(fig)
        self.reports.append(check(self.figs/name))
        print(name, flush=True)

    def table(self, label, df):
        path = self.table_dir/(label+".csv")
        df.to_csv(path, index=False, encoding="utf-8-sig")
        self.files.append(path)
        self.tables.append(f"<h3>{label}</h3>"+df.to_html(index=False, border=0, float_format=lambda v: f"{v:.5g}"))

    def publish(self):
        qa = self.qa/"figure_qa.json"
        qa.write_text(json.dumps(self.reports, indent=2), encoding="utf8")
        html = self.table_dir/"tables.html"
        html.write_text("""<!doctype html><meta charset=utf-8><title>统计表</title><style>
            body{font:14px 'Times New Roman',SimSun;padding:2em}
            table{border-collapse:collapse;border-block:2px solid}
            thead{border-bottom:1px solid}td,th{padding:5px 8px;text-align:right}
            </style>"""+"".join(self.tables), encoding="utf8")
        for path in [*self.files, qa, html]:
            put(target(self.dest, path), path)
        print(self.dest)

    def verify(self, count, expected):
        pdfs = sorted(self.figs.glob("fig*.pdf"))
        assert len(pdfs) == count
        files = [self.qa/"figure_qa.json", self.table_dir/"tables.html", *self.table_dir.glob("table*.csv")]
        for pdf in pdfs:
            check(pdf.with_suffix(""))
            files.extend(pdf.with_suffix(ext) for ext in (".pdf", ".svg", ".png"))
        assert len(files) == expected
        for path in files:
            assert path.read_bytes() == target(self.dest, path).read_bytes(), path
        return pdfs
