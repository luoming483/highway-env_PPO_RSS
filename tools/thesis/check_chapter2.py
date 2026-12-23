"""Check the final Chapter 2 copy against both frozen studies and the WPS export.

Run with the document Python after render_chapter2.ps1. This verifier reads
archived CSVs directly, without calling the figure or manuscript generators.
"""
import argparse
from collections import defaultdict
import csv
from fractions import Fraction
from hashlib import sha256
import json
from math import exp, isclose
from pathlib import Path, PureWindowsPath
import re
from statistics import mean

from docx import Document
from docx.oxml.ns import qn
from PIL import Image
from pypdf import PdfReader


RUNS = Path(__file__).resolve().parents[2] / "runs"
SOURCE = RUNS / "chapter2_added14/chapter.docx"
SOURCE_HASH = "2bba68398f30d7aa7d97592d0aa41863d3d66c2f246c614f7592247d944da17d"


def require(condition, description):
    if not condition:
        raise ValueError(description)


def same(left, right, label):
    require(isclose(float(left), float(right), rel_tol=0, abs_tol=1e-10),
            f"{label} mismatch: {left} vs {right}")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def compact(text):
    return re.sub(r"\s+", "", text)


def mentions(paragraph, *terms):
    text = compact(paragraph.text)
    for term in terms:
        require(compact(term) in text, f"Missing {term!r} in {text[:36]}")


def links(doc):
    return [doc.part.rels[h.get(qn("r:id"))].target_ref for h in doc._element.xpath(".//w:hyperlink")]


def image_digest(doc, number):
    shape = doc.inline_shapes[number-1]
    key = shape._inline.graphic.graphicData.pic.blipFill.blip.embed
    return sha256(doc.part.related_parts[key].blob).hexdigest()


def check_document(doc, data, directory):
    require(digest(SOURCE) == SOURCE_HASH, "Original 14-page chapter has changed")
    original = Document(SOURCE)
    ps = doc.paragraphs
    require(len(doc.tables) == 4 and len(doc.inline_shapes) == 14, "Figure or table count")
    for i, table in enumerate(doc.tables, 1):
        borders = table._tbl.xpath(".//w:tblBorders/*/@w:val")
        rules = table._tbl.xpath("./w:tr[1]//w:tcBorders/w:bottom/@w:val")
        require(borders == ["single", "nil", "single", "nil", "nil", "nil"]
                and rules == ["single"]*len(table.columns), f"Three-line format of Table 2.{i}")
    for i in range(1, 15):
        expected = image_digest(original, i)
        if 7 <= i <= 13:
            name = f"fig{i}.png"
            expected = data["images"][name]
            require(digest(directory/name) == expected, f"Changed source for Figure 2.{i}")
        require(image_digest(doc, i) == expected, f"Embedded Figure 2.{i}")
    fields = doc._element.xpath(".//w:instrText/text()")
    require(len(fields) == 14 and all("SEQ FigChapterTwo" in f for f in fields), "Figure fields")
    captions = [p for p in ps if re.match(r"^[图表]\s*2\.\d+\s", p.text)]
    for kind, count in (("图", 14), ("表", 4)):
        numbers = [int(re.search(r"2\.(\d+)", p.text)[1]) for p in captions if p.text.startswith(kind)]
        require(numbers == list(range(1, count+1)), f"Caption sequence {kind}")
    equations = [p for p in ps if p._p.xpath("./m:oMath")]
    require(len(doc._element.xpath(".//m:oMath")) == 16 and
            [p.text.strip() for p in equations] == [f"(2.{i})" for i in range(1,17)], "OMML numbering")
    math = [compact("".join(p._p.xpath(".//m:t/text()"))) for p in equations]
    require(all(s and "_" not in s for s in math), "Empty equation or raw subscript")
    require(equations[10]._p.xpath(".//m:sSub[m:e/m:acc]/m:sub//m:t/text()") == ["j", "j"],
            "Predicted position and velocity subscripts in (2.11)")
    m = data["model"]
    require(f"σ2={m['sigma']:g}2+{m['variation_weight']:g}Q(n≥2)" in math[7], "Equation (2.8)")
    body = "\n".join(p.text for p in ps[:133])
    refs = [p.text for p in ps[134:]]
    cited = [int(n) for group in re.findall(r"\[(\d+(?:,\d+)*)\]", body) for n in group.split(",")]
    require(sorted(set(cited)) == list(range(1, 21)) and
            refs == [p.text for p in original.paragraphs[134:]] and len(refs) == 20 and
            all(t.startswith(f"[{i}]") for i,t in enumerate(refs,1)), "References and in-text citations")
    require(len(links(doc)) == 19 and links(doc) == links(original), "Reference hyperlinks")
    mentions(ps[31], "原图引自文献[3]")
    mentions(ps[111], "切入后的实测轨迹仅用于检验")
    mentions(ps[127], "合并六点概率", "85%", "0.70、1.30和2.00", "重新求解各类后车响应")
    require("例如" not in body and "三点辨识结果" not in body, "Legacy wording")
    return captions


def check_render(doc, directory, captions):
    pdf = PdfReader(directory/"chapter.pdf")
    require(len(pdf.pages) == 14, "WPS page count")
    pages, texts = [], []
    for i, page in enumerate(pdf.pages, 1):
        png = directory/f"page-{i:02}.png"
        with Image.open(png) as raster:
            box = raster.convert("L").point(lambda x: int(x < 110)).getbbox()
            require(raster.size == (827, 1170) and box and box[0] > 60 and box[1] > 60
                    and box[2] < 767 and box[3] < 1130, f"Page {i} content bounds at 100 dpi")
        text = compact(page.extract_text())
        require(text.startswith(str(i)) and len(text) > 100, f"Page {i} number or text")
        text = text[len(str(i)):]
        texts.append(text)
        titles = [p.text for p in captions if compact(p.text) in text]
        require(sum(t.startswith("图") for t in titles) == len(page.images), f"Page {i} figures/captions")
        pages.append(dict(page=i, characters=len(text), captions=titles, ink_bounds=box, sha256=digest(png)))
    full = "".join(texts)
    paragraphs = [p.text for p in doc.paragraphs]
    cells = [c.text for tab in doc.tables for row in tab.rows for c in row.cells]
    for item in paragraphs + cells:
        require(compact(item) in full, f"WPS text missing: {item[:36]}")
    require(sum(len(p["captions"]) for p in pages) == 18, "Missing or split caption")
    require(all(f"[{i}]" in texts[-1] for i in range(1,21)), "References on last page")
    return dict(renderer=pdf.metadata.creator, page_count=len(pages), pages=pages)


def check_selection(doc, data, study):
    profile = read(study/"profile.json")
    model = profile["selected"]
    require(data["label"] == "thesis" and data["model"] == model
            and profile["development"][profile["winner"]] == model, "Frozen model")
    require(profile["interval"] == .5 and profile["window"] == 10
            and profile["boundaries"] == [1, 1.65], "Observation settings")
    grid = RUNS/"unified_headway"
    picked = read(grid/"selection.json")
    trials = defaultdict(list)
    for row in records(grid/"selection_trials.csv"):
        trials[row["setting"]].append(row)
    valid = {name: mean(float(r["brier"]) for r in rows) for name,rows in trials.items()
             if len(rows) == 3 and all(float(r["accuracy"]) >= .70 and float(r["coverage85"]) >= .85
                                       for r in rows)}
    require((len(trials), len(valid)) == (88, 38) and min(valid, key=valid.get) == picked["setting"]
            and picked["parameters"]["prior"]["headways"] == model["prior"]["headways"], "Grid screening")
    ranked = records(study/"ranking.csv")
    dev = {(r["model"],r["law"]):r for r in records(study/"development_summary.csv")}
    for row in ranked:
        scores = [dev[row["model"], law] for law in ("idm","linear")]
        expected = mean([float(s["brier"]) for s in scores] + [float(row["game_brier"])])
        same(row["mean_brier"], expected, "Three equal development weights")
        eligible = all(s["accepted"] == "True" and float(s["short_recall"]) >=
                       float(dev["calibrated",s["law"]]["short_recall"]) for s in scores)
        eligible = (eligible and float(row["game_short_recall"]) >= .9 and
                    float(row["game_accuracy"]) >= .93 and float(row["game_coverage"]) >= .99)
        require(str(eligible) == row["eligible"], f"Development gate for {row['model']}")
    best = min((r for r in ranked if r["eligible"] == "True"),
               key=lambda r: (float(r["mean_brier"]),float(r["worst_ece"])))
    require(len(ranked) == 10 and best["model"] == profile["winner"], "Joint development winner")
    ps = doc.paragraphs
    mentions(ps[58], "88组", "38组", "10组", "1.00、1.65")
    prior = model["prior"]
    columns = [prior["headways"],prior["weights"],model["speed"],model["braking"]]
    for index, expected in enumerate(columns,1):
        values = [float(Fraction(v)) for row in doc.tables[2].rows[1:] for v in row.cells[index].text.split("，")]
        require(values == expected and len(values) == 6, f"Table 2.3 column {index}")
    weights = prior["weights"]
    same(sum(weights), 1, "Prior total")
    mentions(ps[60], *(f"{sum(weights[i:i+2]):.2%}" for i in (0,2,4)),
             f"{model['cruise_reference']:g}m/s", f"{model['cruise_limit']:g}m/s")
    mentions(ps[62], "0.5s")
    mentions(ps[64], "1.15")
    mentions(ps[73], "5s", "10个完整区间")
    return dict(grid_trials=len(trials), grid_eligible=len(valid), candidates=len(ranked),
                winner=best["model"], selected=model)


def check_holdout(ps, study):
    summary = records(study/"holdout_summary.csv")
    bins = records(study/"holdout_bins.csv")
    seeds = records(study/"holdout_per_seed.csv")
    held = read(study/"profile.json")["seeds"]
    require(set(held["development"]).isdisjoint(held["holdout"]), "Overlapping development/holdout seeds")
    mentions(ps[78], "24000个工况", "0.75m/s²")
    mentions(ps[79], "累计概率达到85%")
    output = {}
    for law in ("idm","linear"):
        for model in ("shared","thesis"):
            def match(r):
                return r["law"] == law and r["model"] == model
            row, = filter(match, summary)
            part = list(filter(match, bins))
            n = sum(int(b["count"]) for b in part)
            require(n == int(row["samples"]) == 24000 and [b["bin"] for b in part] ==
                    ["0-.5",".5-.6",".6-.7",".7-.8",".8-.9",".9-.95",">.95"], f"{law} {model} bins")
            ece = sum(int(b["count"])*abs(float(b["confidence"])-float(b["accuracy"])) for b in part)/n
            acc = sum(int(b["count"])*float(b["accuracy"]) for b in part)/n
            same(ece, row["calibration_error"], "Weighted ECE")
            same(acc, row["accuracy"], "Weighted accuracy")
            mentions(ps[82], f"{100*ece:.2f}")
            output[f"{law}_{model}"] = dict(samples=n, ece=ece, accuracy=acc)
            if model == "thesis":
                batches = list(filter(match, seeds))
                require({int(r["seed"]) for r in batches} == set(held["holdout"]) and len(batches) == 2 and
                        all(int(r["samples"]) == 12000 and r["accepted"] == "True" for r in batches),
                        f"{law} holdout batches")
                mentions(ps[83], f"{acc:.1%}", f"{float(row['coverage85']):.1%}",
                         f"{float(row['mean_set_size']):.2f}")
                if law == "idm":
                    mentions(ps[83], f"{float(row['short_recall']):.1%}", f"{float(row['short_covered']):.1%}")
    return output


def check_prediction(doc, data, study, directory):
    ps = doc.paragraphs
    prior = data["model"]["prior"]
    first = records(directory/"first_update.csv")
    online = records(directory/"online.csv")
    require(len(first) == 6 and [float(r["t"]) for r in online] == [i*.5 for i in range(11)], "Observation grid")
    masses = []
    for i,r in enumerate(first):
        same(r["headway"], prior["headways"][i], "First update grid")
        same(r["prior"], prior["weights"][i], "First update prior")
        same(r["observation"], (float(online[1]["speed"])-float(online[0]["speed"]))/.5, "First acceleration")
        likelihood = exp(-.5*((float(r["observation"])-float(r["estimate"]))/1.15)**2)
        same(likelihood, r["likelihood"], "Likelihood")
        masses.append(likelihood*prior["weights"][i])
    posterior = [v/sum(masses) for v in masses]
    for i, value in enumerate(posterior):
        same(first[i]["posterior"], value, "Bayes update")
    for i,weights in enumerate((prior["weights"],posterior)):
        average = sum(h*w for h,w in zip(prior["headways"],weights,strict=True))
        same(average,online[i]["mean"], "Weighted headway")
        mentions(ps[73],f"{average:.2f}s")
        for k,name in enumerate(("short","middle","long")):
            same(online[i][name],sum(weights[2*k:2*k+2]), f"{name} class probability")
    long = sum(posterior[-2:])
    mentions(ps[72], f"{long:.2%}", f"{posterior[-1]:.2%}", f"{posterior[-2]:.2%}",
             f"{float(first[-1]['likelihood']):.4f}")
    mentions(ps[76], *(f"{float(online[i]['long']):.1%}" for i in (6,10)))
    follow = records(study/"following.csv")
    displacement = records(directory/"trajectory_errors.csv")[-1]
    mae = {}
    for metric in ("speed","displacement"):
        for label,model in (("prior","thesis_prior"),("posterior","thesis")):
            row, = [r for r in follow if r["model"] == model and r["metric"] == metric]
            require((row["windows"],row["vehicles"]) == ("10019","1257"), "Following samples")
            value = float(row["mae"])
            same(value, data["following"][label][metric], metric)
            if metric == "displacement":
                same(value, displacement[label], "Displacement curve endpoint")
            mentions(ps[96], f"{value:.4f}")
            mae[metric+"_"+label] = value
        mentions(ps[132], f"{1-mae[metric+'_posterior']/mae[metric+'_prior']:.1%}")
    mentions(ps[89], "10019")
    mentions(ps[93], "1257", "1.1s")
    curve = records(directory/"median_spread.csv")
    for r in curve:
        avg = sum(float(r[k])*p for k,p in zip(("short","middle","long"),data["following"]["probabilities"],strict=True))
        same(avg, r["posterior"], "Category-weighted trajectory")
    mentions(ps[92], *(f"{float(curve[-1][k]):.2f}" for k in ("short","middle","long","posterior","measured")))
    return dict(first_long=long, following_mae=mae)


def check_cutins(doc, study, directory):
    fit = read(RUNS/"chapter2_response/us101/causal_fit.json")["fit"]
    mentions(doc.paragraphs[109], *(f"{fit[k]:.4f}" for k in ("bias","persistence","speed_weight")),
             f"{fit['gap_weight']:.5f}", f"{fit['delay']}s")
    events = records(directory/"events.csv")
    locked = records(study/"cutins.csv")
    output = {}
    for i,(source,name,n) in enumerate((("cutin","us101",198),("hee","hee",366)),1):
        rows = [r for r in events if r["source"] == source]
        reference, = [r for r in locked if r["source"] == name and r["model"] == "thesis"]
        require(len(rows) == n == int(reference["events"]) == int(doc.tables[3].cell(i,1).text), "Cut-in count")
        require(len({r["vehicle"] for r in rows}) == 172 if i == 1 else
                len({r["video"] for r in rows}) == 15, f"Distinct units in {name}")
        spread = defaultdict(list)
        for r in rows:
            h = float(r["gap_time"])
            group = int(h>1.)+int(h>1.65)
            require(group == int(r["group"]), "Gap bin")
            spread[group].append(float(r["spread"]))
        means = [mean(spread[j]) for j in range(3)]
        require(means[0] > means[1] > means[2], "Speed spread discussion")
        mentions(doc.paragraphs[121], f"{means[0]:.3f}", f"{means[2]:.3f}")
        output[name] = dict(events=n, mean_spread=means)
        for j,key in enumerate(("prior","posterior"),2):
            units = defaultdict(list)
            for k,r in enumerate(rows):
                units[r["vehicle"] if i == 1 else k].append(abs(float(r[key])-float(r["target"])))
            error = mean(mean(group) for group in units.values())
            require(doc.tables[3].cell(i,j).text == f"{error:.4f}", f"Table 2.4 {name} {key}")
            if key == "posterior":
                same(error, reference["mae"], f"Joint {name} MAE")
            output[name][key] = error
    end = records(directory/"cutin_track.csv")[-1]
    delta = float(end["measured"])-float(end["predicted"])
    mentions(doc.paragraphs[114], f"{'落后' if delta>0 else '超前'}约{abs(delta):.2f}")
    mentions(doc.paragraphs[131], f"{len(events)}次切入")
    return output


def audit(directory, study):
    data = read(directory/"results.json")
    inputs = {PureWindowsPath(p).name: h for p,h in data["inputs"].items()}
    require(set(inputs) == {"profile.json","holdout_summary.csv","holdout_bins.csv","ranking.csv",
                            "following.csv","cutins.csv"}, "Chapter 2 input manifest")
    for name, expected in inputs.items():
        require(digest(study/name) == expected, f"Experiment changed: {name}")
    for name in ("holdout_per_seed.csv", "development_summary.csv"):
        inputs[name] = digest(study/name)
    supporting = ["unified_headway/selection.json", "unified_headway/selection_trials.csv",
                  "chapter2_response/us101/causal_fit.json"]
    doc = Document(directory/"chapter.docx")
    captions = check_document(doc, data, directory)
    return dict(status="passed", source_sha256=SOURCE_HASH, study_sha256=inputs,
                supporting_sha256={f:digest(RUNS/f) for f in supporting},
                files_sha256={f:digest(directory/f) for f in ("chapter.docx","chapter.pdf","results.json",
                              "events.csv","first_update.csv","online.csv","trajectory_errors.csv",
                              "median_spread.csv","cutin_track.csv")},
                figures=14, tables=4, equations=16, references=20, reference_links=19,
                render=check_render(doc, directory, captions), model=check_selection(doc,data,study),
                calibration=check_holdout(doc.paragraphs,study),
                prediction=check_prediction(doc,data,study,directory), cutins=check_cutins(doc,study,directory),
                notes=["Reference [3] is anonymized in the supplied thesis. Author remains unspecified.",
                       "Citation numbers and links compared to source manuscript. No external citation audit.",
                       "The page count applies to the supplied WPS PDF. Check typography visually after rerendering."])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=RUNS/"thesis_chapter2_sync")
    parser.add_argument("--study", type=Path, default=RUNS/"thesis_joint")
    args = parser.parse_args()
    report = args.directory/"verification.json"
    try:
        result = audit(args.directory, args.study)
    except Exception as exc:
        report.write_text(json.dumps(dict(status="failed", error=str(exc)),ensure_ascii=False),encoding="utf8")
        raise
    report.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    print(f"Verified {report}")
