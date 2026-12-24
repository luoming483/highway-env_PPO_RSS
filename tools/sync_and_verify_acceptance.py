"""Publish the three acceptance packages and retire only verified obsolete outputs."""
import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

DESKTOP = Path(os.environ.get("THESIS_OUTPUT_ROOT") or Path.home() / "Desktop" / "key").absolute()
CHAPTERS = {2: "第二章", 3: "第三章", 4: "第四章"}
GUIDE_DOCS = {
    2: "chapter2_behavior_estimation.zh-CN.md",
    3: "chapter3_heterogeneous_game.zh-CN.md",
    4: "chapter4_rl_weight_adaptation.zh-CN.md",
}
FOLDERS = {"data": "02_数据", "figs": "03_图表", "tables": "04_统计三线表",
           "qa": "05_质检清单", "models": "06_训练模型"}
MANIFEST = Path(FOLDERS["qa"]) / "manifest.json"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def guard(root, path):
    """Reject links (including NTFS junctions) and paths outside the intended tree."""
    root, path = root.absolute(), path.absolute()
    if not path.is_relative_to(root) or ".." in path.parts:
        raise ValueError(path)
    for part in (path, *path.parents):
        if part.is_symlink() or part.is_junction():
            raise ValueError(f"Linked path: {part}")
        if part == root:
            break
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(path)
    return path


def package(root, chapter):
    name = CHAPTERS[chapter]
    return guard(root, root / name / f"{name}_代码数据与图表")


def target(dest, source):
    return guard(dest, dest / FOLDERS[source.parent.name] / source.name)


def put(path, content):
    """Atomic, content-addressed update. Never follow a destination link."""
    payload = content.read_bytes() if isinstance(content, Path) else content
    expected = hashlib.sha256(payload).hexdigest()
    if path.exists() and digest(path) == expected:
        return expected
    if path.suffix.lower() == ".pdf" and path.exists() and not generated_pdf(path):
        raise ValueError(f"Existing PDF preserved: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        stream.write(payload)
    try:
        if digest(tmp) != expected:
            raise IOError(tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    if digest(path) != expected:
        raise IOError(path)
    return expected


CODE = {
    2: """core/behavior core/cutin core/interaction adapters/ngsim tools/figure_font
          tools/journal tools/chapter2/fetch_us101 tools/chapter2/run_behavior_validation
          tools/chapter2/calibrate_cutins tools/chapter2/make_figures
          tests/test_chapter2_ngsim tests/test_chapter2_behavior""",
    3: """core/config core/types core/dynamics core/safety core/fsm core/game simulation/geometry
          simulation/planning/model simulation/planning/response simulation/planning/calibrated
          simulation/planning/planner simulation/planning/world simulation/planning/highway
          tools/chapter3/run_experiment tools/chapter3/make_figures tools/chapter3/verify
          tests/test_chapter3_planning tests/test_chapter3_highway_game""",
    4: """simulation/planning/multilane ppo/multilane_env ppo/stage2_policy tools/chapter4/common
          tools/chapter4/train_rl tools/chapter4/run_eval tools/chapter4/make_figures
          tools/chapter4/verify tests/test_chapter4_multilane_rl""",
}
DATA = {
    2: "behavior.json holdout.csv cut_ins.csv cutin.json cutin_train.csv cutin_development.csv "
       "cutin_replay.csv convergence.csv recovery.csv",
    3: "metrics.csv counterfactual.csv phase.csv benchmark.csv long_Fixed_Game_QP.csv "
       "long_Ours_HetGame_QP.csv short_Fixed_Game_QP.csv short_Ours_HetGame_QP.csv",
    4: "training.json development.csv metrics.csv grid.csv " +
       " ".join(f"{name}_{i}.csv" for name in ("curve", "panel", "dev") for i in range(3)),
}
TABLES = {
    2: "1_distribution 1_splits 3_sensitivity 4_holdout 4_paired 5_recovery",
    3: "1_response 2_phase 3_styles 4_regimes 4_summary 5_orders 5_paired 6_solver",
    4: "1_mdp_spec 2_seed_reproducibility 3_nominal_summary 4_shift_summary "
       "5_paired_wilcoxon 6_divergent_causal 7_regime_breakdown",
}
MODELS = (
    "9e430492a963d4b8698649f052c20603ca09a0b444ed9075df560c16cb91a908",
    "16e941dd87be119ea3b5cd2d10497ae29fba588743671cefc2f3f340424f77a0",
    "f254d0253acb2a9f9c92281c5fb9ec0ee77d3951e50cd66e511dd64f661090ce",
)


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def inventory(folder, expected):
    actual = {p.name for p in folder.iterdir()}
    require(actual == expected, (folder, actual ^ expected))
    for name in sorted(expected):
        path = guard(folder, folder / name)
        require(path.is_file() and path.stat().st_size, path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def trace_note(out, chapter):
    traces = set()
    counts = {"metrics.csv": 960} if chapter == 3 else {"metrics.csv": 2900, "grid.csv": 5400}
    for name, count in counts.items():
        with (out / "data" / name).open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        require(len(rows) == count, name)
        for row in rows:
            if chapter == 3:
                file = f"{row['seed']}_{row['method']}.csv"
            else:
                file = row["file"]
                require(file.endswith(".npz"), file)
            require(file not in traces and Path(file).name == file, file)
            traces.add(file)
    inventory(out / "traces", traces)
    mapping = ("以 metrics.csv 的 {seed}_{method}.csv 定位配对轨迹。" if chapter == 3 else
               "以 metrics.csv 和 grid.csv 的 file 列定位 NPZ，数组名为 trace 和 actions。")
    return f"# 轨迹库\n\n共 {len(traces):,} 条，保存在 `{out / 'traces'}`。{mapping}\n"


def raw_note():
    from tools.chapter2.fetch_us101 import acquire
    paths = acquire()
    require(len(paths) == 3, paths)
    return "# US-101 原始压缩包\n\n" + "".join(
        f"- `{p}` 的 SHA-256 为 `{digest(p)}`\n" for p in paths.values())


def payload(chapter):
    """Build an allowlist from repository sources, independent of any old manifest."""
    out = ROOT / "runs" / f"chapter{chapter}"
    qa = read_json(out / "qa/figure_qa.json")
    stems = {row["figure"] for row in qa}
    count = chapter + 3
    require(len(qa) == len(stems) == count and all(row["passed"] is True for row in qa), qa)
    for i in range(1, count + 1):
        require(any(s.startswith(f"fig{chapter}_{i}_") for s in stems), stems)
    groups = {
        "data": set(DATA[chapter].split()),
        "figs": {f"{s}.{ext}" for s in stems for ext in ("pdf", "svg", "png")},
        "tables": {"tables.html", *(f"table{chapter}_{t}.csv" for t in TABLES[chapter].split())},
        "qa": {"figure_qa.json"},
    }
    if chapter == 4:
        groups["qa"].add("verification.json")
        report = read_json(out / "qa/verification.json")
        for key, value in dict(traces=8300, interval_ms=2.5, reproduced_policies=9,
                               collisions=0, gap_violations=0, ttc_violations=0,
                               paired_tests=70, causal_tests=56, identical_prefixes=300).items():
            require(report[key] == value, key)
        groups["models"] = {f"ppo_{i}.zip" for i in range(3)}
        for i, expected in enumerate(MODELS):
            require(digest(out / "models" / f"ppo_{i}.zip") == expected, f"ppo_{i}")
    files = {}
    for group, names in groups.items():
        inventory(out / group, names)
        for name in sorted(names):
            files[Path(FOLDERS[group]) / name] = out / group / name
    for module in CODE[chapter].split():
        src = Path(module + ".py")
        require((ROOT / src).is_file(), src)
        files[Path("01_代码") / src] = ROOT / src
    if chapter == 2:
        files[Path("02_数据/原始数据集路径说明.md")] = raw_note().encode()
    else:
        files[Path("02_数据/轨迹库路径说明.md")] = trace_note(out, chapter).encode()
    doc = ROOT / "docs" / GUIDE_DOCS[chapter]
    require(doc.is_file(), doc)
    guide = doc.read_text(encoding="utf8") + "\n## 交付文件索引\n\n"
    guide += f"请在仓库 `{ROOT}` 中运行命令。交付代码按仓库相对路径摘录，共用依赖保留在仓库中。"
    guide += "文件哈希见 `05_质检清单/manifest.json`，清单自身除外。图的三个格式按同一文件名归组。\n"
    for folder in ("01_代码", *FOLDERS.values()):
        names = [p.relative_to(folder).as_posix() for p in files if p.parts[0] == folder]
        if folder == FOLDERS["figs"]:
            names = [f"{s} (PDF、SVG、PNG)" for s in sorted(stems)]
        if names:
            guide += f"\n### {folder}\n\n" + "".join(f"- `{n}`\n" for n in sorted(names))
    files[Path("00_验收与复现指南.md")] = guide.encode()
    return files

def tree(root, folder):
    """Inspect each entry before descending. Never traverse reparse points."""
    guard(root, folder)
    if folder.is_dir():
        for child in folder.iterdir():
            yield from tree(root, child)
    yield folder


def sync(root, chapter, files):
    dest = package(root, chapter)
    expected = set(files) | {MANIFEST}
    if dest.exists():
        for p in tree(root, dest):
            rel = p.relative_to(dest)
            if "__pycache__" in rel.parts:
                if p.is_dir():
                    p.rmdir()
                else:
                    require(p.suffix in {".pyc", ".pyo"}, p)
                    p.unlink()
            elif p.is_file():
                require(rel in expected, f"Unexpected file preserved: {p}")
    hashes = {rel.as_posix(): put(guard(root, dest / rel), source)
              for rel, source in files.items()}
    manifest = json.dumps(hashes, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    put(guard(root, dest / MANIFEST), manifest.encode())


def verify(root, chapter, files):
    dest = package(root, chapter)
    actual = {p.relative_to(dest) for p in tree(root, dest) if p.is_file()}
    require(actual == set(files) | {MANIFEST}, dest)
    hashes = read_json(dest / MANIFEST)
    require(set(hashes) == {p.as_posix() for p in files}, MANIFEST)
    for rel, source in files.items():
        expected = digest(source) if isinstance(source, Path) else hashlib.sha256(source).hexdigest()
        require(expected == hashes[rel.as_posix()] == digest(dest / rel), rel)
    print(f"{dest}  {len(files)} SHA-256 OK + manifest", flush=True)


PROTECTED = {".doc", ".docx", ".ppt", ".pptx", ".tex", ".pdf"}
GUIDE = "第三章_代码展示与操作流程指南.docx"
OLD_GUIDE = "第三章_代码展示与操作流程指南_旧版参考.docx"


def obsolete(root):
    second, third = root / CHAPTERS[2], root / CHAPTERS[3]
    loose = "dump_1113.txt dump_1123.txt dump_docx.py dump_ref.txt inspect_eq.py inspect_fmt.py verify_pct.py"
    for name in loose.split():
        path = guard(root, second / name)
        require(not path.exists() or path.is_file(), path)
        yield path
    yield second / "_check"
    yield second / "第二章仿真结果图"
    yield third / "效率与权重自适应最终交付_20261202"
    yield third / "代码演示与操作指南"
    yield root / "_".join(("方案一", "三章图表交付"))


def generated_pdf(path):
    if path.name == "第二章_1123.pdf" and path.parent.name == "_check":
        return digest(path) == "2d05b079fdd39b666bca36f0c5f074d5a0a1d92b4f8e26988cf6fa1744ecaf98"
    return (re.fullmatch(r"fig[234]_\d+_\w+\.pdf", path.name)
            and path.with_suffix(".png").is_file() and path.with_suffix(".svg").is_file()
            and b"/Creator (Matplotlib " in path.read_bytes())


def cleanup(root):
    """Preflight the entire allowlist. Move all manuscripts before removing generated files."""
    entries, moves = [], {}
    for folder in obsolete(root):
        guard(root, folder)
        if not folder.exists():
            continue
        for path in tree(root, folder):
            if path.is_dir() or path.suffix.lower() not in PROTECTED or generated_pdf(path):
                entries.append(path)
                continue
            parent = folder.parent if folder.parent != root else root / CHAPTERS[3]
            file_hash = digest(path)
            parent_hashes = {digest(p) for p in parent.glob("*") if p.is_file()}
            if file_hash in parent_hashes:
                entries.append(path)
                continue
            if folder.name == "代码演示与操作指南" and path == folder / GUIDE:
                dest = folder.parent / OLD_GUIDE
            else:
                dest = parent / "旧版参考附件" / path.name
            guard(root, dest)
            if dest.exists() or dest in moves:
                dest = parent / "旧版参考附件" / folder.name / path.relative_to(folder)
            guard(root, dest)
            require(not dest.exists() and dest not in moves, f"Conflicting document preserved: {path}")
            moves[dest] = path, file_hash
    for dest, (source, expected) in moves.items():
        dest.parent.mkdir(parents=True, exist_ok=True)
        require(not dest.exists(), dest)
        source.rename(dest)
        require(digest(dest) == expected, dest)
        print(f"Preserved {dest}")
    for path in entries:
        guard(root, path)
        if path.is_dir():
            path.rmdir()
        else:
            path.unlink()
    for path in obsolete(root):
        require(not path.exists(), path)


def protected_hashes(root):
    return {p: digest(p) for chapter in CHAPTERS.values()
            for p in guard(root, root / chapter).glob("*")
            if p.suffix.lower() in PROTECTED and p.is_file()}


def deliver(root):
    before = protected_hashes(root)
    packages = {n: payload(n) for n in CHAPTERS}
    for n, files in packages.items():
        sync(root, n, files)
    for n, files in packages.items():
        verify(root, n, files)
    cleanup(root)
    for p, expected in before.items():
        require(digest(p) == expected, p)
    print(f"Protected root documents unchanged: {len(before)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Rebuild figures and run the entire acceptance suite")
    args = parser.parse_args()
    if args.all:
        import subprocess
        for command in (
            "-m tools.chapter2.make_figures", "-m tools.chapter3.make_figures",
            "-m tools.chapter4.make_figures", "-m tools.chapter3.verify", "-m tools.chapter4.verify",
            "tools/sync_and_verify_acceptance.py", "-m unittest discover -v",
            "tools/run_core_validation.py --samples 1000 --json runs/validation/core_validation.json",
            "tools/run_highway_validation.py --json runs/validation/highway_validation.json",
        ):
            print("python", command, flush=True)
            subprocess.run([sys.executable, *command.split()], cwd=ROOT, check=True)
    else:
        deliver(DESKTOP)


if __name__ == "__main__":
    main()
