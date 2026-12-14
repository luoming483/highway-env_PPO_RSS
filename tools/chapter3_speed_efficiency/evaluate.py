"""Paired evaluation on nominal & shift test sets, corrected Wilcoxon/Holm tests, and thesis plots."""
import os

for _k in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[_k] = "1"

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata, wilcoxon

from environment import SpeedEfficiencyEnv, action_to_weights
from settings import CONFIG, OUT, prepare
from train import LoggedPPO, SquashedPolicy

plt.rcParams["font.sans-serif"] = ["SimSun", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

_WORKER_MODELS = None


def _init_eval_worker():
    global _WORKER_MODELS
    torch.set_num_threads(1)
    _WORKER_MODELS = {
        s: LoggedPPO.load(
            OUT / "data" / f"policy_seed{s}.zip",
            device="cpu",
            custom_objects={"policy_class": SquashedPolicy},
        )
        for s in CONFIG["train_seeds"]
    }


def _eval_single_case(task):
    suite_name, shift, sc, cseed, f_weights = task
    env = SpeedEfficiencyEnv(training=False, shift=shift)
    rows = []
    step_rows = []
    try:
        # 1. C0
        env.reset(options=dict(scenario=sc, case_seed=cseed))
        while True:
            _, _, done, _, _ = env.advance([0.0, 0.0, 0.0], fixed_weights=CONFIG["base_weights"])
            if done:
                break
        rows.append(dict(suite=suite_name, method="C0", train_seed=-1, **env.metrics()))

        # 2. F
        env.reset(options=dict(scenario=sc, case_seed=cseed))
        while True:
            _, _, done, _, _ = env.advance([0.0, 0.0, 0.0], fixed_weights=f_weights)
            if done:
                break
        rows.append(dict(suite=suite_name, method="F", train_seed=-1, **env.metrics()))

        # 3. Afreeze & L across all 3 trained models
        for tseed, model in _WORKER_MODELS.items():
            obs, _ = env.reset(options=dict(scenario=sc, case_seed=cseed))
            u0, _ = model.predict(obs, deterministic=True)
            w0_frozen = action_to_weights(u0)
            while True:
                _, _, done, _, _ = env.advance(u0, fixed_weights=w0_frozen)
                if done:
                    break
            rows.append(dict(suite=suite_name, method="Afreeze", train_seed=tseed, **env.metrics()))

            obs, _ = env.reset(options=dict(scenario=sc, case_seed=cseed))
            while True:
                u_t, _ = model.predict(obs, deterministic=True)
                obs, _, done, _, _ = env.step(u_t)
                if done:
                    break
            rows.append(dict(suite=suite_name, method="L", train_seed=tseed, **env.metrics()))
            for rec in env.cycle_records:
                step_rows.append(
                    dict(
                        suite=suite_name,
                        scenario=sc,
                        case_seed=cseed,
                        train_seed=tseed,
                        t=rec["t"],
                        phase=rec["phase"],
                        w_v=rec["w_v"],
                        w_a=rec["w_a"],
                        w_j=rec["w_j"],
                        u_v=rec["action[0]"],
                        u_a=rec["action[1]"],
                        u_j=rec["action[2]"],
                    )
                )
    finally:
        env.close()
    return rows, step_rows


def wilcoxon_paired_exact(diff: np.ndarray) -> dict:
    diff = np.asarray(diff, dtype=float)
    nz = diff[np.abs(diff) > 1e-15]
    mean_diff = float(np.mean(diff))
    median_diff = float(np.median(diff))
    if len(nz) == 0:
        return dict(mean_diff=mean_diff, median_diff=median_diff, p_raw=1.0, rank_dir=0, w_pos=0.0, w_neg=0.0)
    ranks = rankdata(np.abs(nz))
    w_pos = float(np.sum(ranks[nz > 0]))
    w_neg = float(np.sum(ranks[nz < 0]))
    res = wilcoxon(nz, zero_method="wilcox", alternative="two-sided")
    rank_dir = 1 if w_pos > w_neg else (-1 if w_neg > w_pos else 0)
    return dict(
        mean_diff=mean_diff,
        median_diff=median_diff,
        p_raw=float(res.pvalue),
        rank_dir=rank_dir,
        w_pos=w_pos,
        w_neg=w_neg,
    )


def holm_adjust(p_values: list[float]) -> list[float]:
    m = len(p_values)
    order = np.argsort(p_values)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank_idx, orig_idx in enumerate(order):
        val = min(1.0, p_values[orig_idx] * (m - rank_idx))
        running_max = max(running_max, val)
        adj[orig_idx] = running_max
    return adj.tolist()


def run_policy_suite(suite_name: str, seeds: list[int], shift: bool, f_weights: list[float]):
    cache = OUT / "data" / f"eval_{suite_name}_all.csv"
    phase_cache = OUT / "data" / f"eval_{suite_name}_steps_L.csv"
    if cache.exists() and phase_cache.exists():
        return pd.read_csv(cache), pd.read_csv(phase_cache)

    tasks = [(suite_name, shift, sc, cseed, f_weights) for sc in CONFIG["scenarios"] for cseed in seeds]
    rows = []
    step_rows = []
    with ProcessPoolExecutor(max_workers=8, initializer=_init_eval_worker) as pool:
        for r_part, s_part in pool.map(_eval_single_case, tasks):
            rows.extend(r_part)
            step_rows.extend(s_part)

    df = pd.DataFrame(rows)
    sdf = pd.DataFrame(step_rows)
    df.to_csv(cache, index=False, encoding="utf-8-sig")
    sdf.to_csv(phase_cache, index=False, encoding="utf-8-sig")
    return df, sdf


def run_24_test_family(paired_df: pd.DataFrame, unit_label: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw_tests = []
    sort_cols = ["case_seed"] + (["scenario"] if "scenario" in paired_df.columns else [])
    for suite_name in ["nominal", "shift"]:
        sub = paired_df[paired_df["suite"] == suite_name]
        l_df = sub[sub["method"] == "L"].sort_values(sort_cols)
        for ref in ["C0", "F", "Afreeze"]:
            r_df = sub[sub["method"] == ref].sort_values(sort_cols)
            for metric in ["e_v_rms", "jerk_rms", "min_ttc", "min_gap"]:
                diff = l_df[metric].to_numpy() - r_df[metric].to_numpy()
                ref_mean = float(r_df[metric].mean())
                l_mean = float(l_df[metric].mean())
                rel_pct = 100.0 * (l_mean - ref_mean) / max(abs(ref_mean), 1e-12)
                w = wilcoxon_paired_exact(diff)
                raw_tests.append(
                    dict(
                        unit=unit_label,
                        suite=suite_name,
                        comparison=f"L-{ref}",
                        metric=metric,
                        n=len(diff),
                        ref_mean=ref_mean,
                        L_mean=l_mean,
                        rel_change_pct=rel_pct,
                        **w,
                    )
                )
    tdf = pd.DataFrame(raw_tests)
    tdf["p_holm"] = holm_adjust(tdf["p_raw"].tolist())

    crit_rows = []
    alpha = CONFIG["criteria"]["alpha"]
    tol_pct = 100.0 * CONFIG["criteria"]["other_metric_max_increase"]
    for (suite_name, comp), grp in tdf.groupby(["suite", "comparison"], sort=False):
        m = {r["metric"]: r for _, r in grp.iterrows()}
        ev_better = bool(m["e_v_rms"]["p_holm"] < alpha and m["e_v_rms"]["rank_dir"] == -1 and m["e_v_rms"]["mean_diff"] < 0)
        jk_better = bool(m["jerk_rms"]["p_holm"] < alpha and m["jerk_rms"]["rank_dir"] == -1 and m["jerk_rms"]["mean_diff"] < 0)
        c1 = bool(ev_better or jk_better)
        c2 = bool(m["e_v_rms"]["rel_change_pct"] <= tol_pct and m["jerk_rms"]["rel_change_pct"] <= tol_pct)
        ttc_worse = bool(m["min_ttc"]["p_holm"] < alpha and m["min_ttc"]["rank_dir"] == -1)
        gap_worse = bool(m["min_gap"]["p_holm"] < alpha and m["min_gap"]["rank_dir"] == -1)
        c3 = bool((not ttc_worse) and (not gap_worse))
        crit_rows.append(
            dict(
                unit=unit_label,
                suite=suite_name,
                comparison=comp,
                ev_change_pct=round(m["e_v_rms"]["rel_change_pct"], 3),
                jerk_change_pct=round(m["jerk_rms"]["rel_change_pct"], 3),
                min_ttc_diff=round(m["min_ttc"]["mean_diff"], 4),
                min_gap_diff=round(m["min_gap"]["mean_diff"], 4),
                criterion1_improve=c1,
                criterion2_within_5pct=c2,
                criterion3_safety_noninferior=c3,
                supported=bool(c1 and c2 and c3),
            )
        )
    return tdf, pd.DataFrame(crit_rows)


def make_figure(paired_case_df: pd.DataFrame):
    cm_to_in = 1.0 / 2.54
    fig, axes = plt.subplots(2, 2, figsize=(14.6 * cm_to_in, 10.5 * cm_to_in), dpi=300)
    methods = ["C0", "F", "Afreeze", "L"]
    labels = ["基准 C0", "整定 F", "首步冻结", "自适应 L"]
    colors = ["#7B8A97", "#3D7EA6", "#D99B26", "#1B8A83"]

    panels = [
        ("nominal", "mean_speed", "常规测试：平均车速 / (m/s) ↑"),
        ("nominal", "jerk_rms", "常规测试：纵向冲击度 RMS / (m/s³) ↓"),
        ("shift", "mean_speed", "偏移测试：平均车速 / (m/s) ↑"),
        ("shift", "jerk_rms", "偏移测试：纵向冲击度 RMS / (m/s³) ↓"),
    ]
    for ax, (suite_name, metric, title) in zip(axes.flat, panels):
        sub = paired_case_df[paired_case_df["suite"] == suite_name]
        means = [sub[sub["method"] == m][metric].mean() for m in methods]
        stds = [sub[sub["method"] == m][metric].std(ddof=1) for m in methods]
        x = np.arange(len(methods))
        bars = ax.bar(x, means, yerr=stds, capsize=3, width=0.58, color=colors, edgecolor="#222222", linewidth=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_title(title, fontsize=9.0, pad=5)
        ax.tick_params(axis="y", labelsize=8.0)
        ax.grid(axis="y", linestyle="--", alpha=0.35, linewidth=0.5)
        if metric == "mean_speed":
            ymin = max(18.0, min(means) - max(stds) - 0.6)
            ymax = max(means) + max(stds) + 0.6
            ax.set_ylim(ymin, ymax)
        else:
            ax.set_ylim(0.0, max(means) + max(stds) + 0.12)
        for b, mv in zip(bars, means):
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                b.get_height() + 0.02 * (ax.get_ylim()[1] - ax.get_ylim()[0]),
                f"{mv:.2f}" if metric == "mean_speed" else f"{mv:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    fig.tight_layout()
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(OUT / "figs" / f"fig3_2_speed_efficiency.{ext}", dpi=600 if ext == "png" else None)
    plt.close(fig)


def main():
    prepare()
    fixed = json.loads((OUT / "config" / "fixed_baseline.json").read_text(encoding="utf-8"))
    f_weights = fixed["weights"]

    nom_df, nom_steps = run_policy_suite("nominal", CONFIG["evaluation_seeds"], shift=False, f_weights=f_weights)
    shf_df, shf_steps = run_policy_suite("shift", CONFIG["shift_seeds"], shift=True, f_weights=f_weights)

    all_df = pd.concat([nom_df, shf_df], ignore_index=True)
    all_df.to_csv(OUT / "data" / "evaluation_all_1600.csv", index=False, encoding="utf-8-sig")

    all_steps = pd.concat([nom_steps, shf_steps], ignore_index=True)
    phase_summary = (
        all_steps.groupby(["suite", "scenario", "phase"])[["w_v", "w_a", "w_j"]]
        .agg(["mean", "std"])
        .reset_index()
    )
    phase_summary.columns = ["_".join(c).strip("_") for c in phase_summary.columns]
    phase_summary.to_csv(OUT / "tables" / "weights_by_phase.csv", index=False, encoding="utf-8-sig")

    num_cols = ["mean_speed", "travel_time", "e_v_rms", "jerk_rms", "a_peak", "min_ttc", "min_gap", "collisions", "completed", "lc_start"]
    paired_case = (
        all_df.groupby(["suite", "scenario", "case_seed", "method"], as_index=False)[num_cols]
        .mean()
    )
    paired_case.to_csv(OUT / "data" / "evaluation_paired_cases.csv", index=False, encoding="utf-8-sig")

    paired_cluster = (
        paired_case.groupby(["suite", "case_seed", "method"], as_index=False)[num_cols]
        .mean()
    )
    paired_cluster.to_csv(OUT / "data" / "evaluation_paired_clusters.csv", index=False, encoding="utf-8-sig")

    summary_rows = []
    for (suite_name, method), grp in paired_case.groupby(["suite", "method"]):
        row = dict(suite=suite_name, method=method, n=len(grp))
        for col in ["mean_speed", "travel_time", "e_v_rms", "jerk_rms", "min_ttc", "min_gap", "completed", "collisions"]:
            row[f"{col}_mean"] = float(grp[col].mean())
            row[f"{col}_std"] = float(grp[col].std(ddof=1))
        summary_rows.append(row)
    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(OUT / "tables" / "summary_metrics.csv", index=False, encoding="utf-8-sig")

    per_seed = (
        all_df[all_df["method"] == "L"]
        .groupby(["suite", "train_seed"], as_index=False)[["mean_speed", "travel_time", "e_v_rms", "jerk_rms", "min_ttc", "min_gap", "completed", "collisions"]]
        .mean()
    )
    per_seed.to_csv(OUT / "tables" / "per_seed_L.csv", index=False, encoding="utf-8-sig")

    case_tests, case_crit = run_24_test_family(paired_case, "case_120_80")
    clus_tests, clus_crit = run_24_test_family(paired_cluster, "seed_cluster_30_20")

    case_tests.to_csv(OUT / "tables" / "tests_case_120_80.csv", index=False, encoding="utf-8-sig")
    case_crit.to_csv(OUT / "tables" / "criteria_case_120_80.csv", index=False, encoding="utf-8-sig")
    clus_tests.to_csv(OUT / "tables" / "tests_seed_cluster_30_20.csv", index=False, encoding="utf-8-sig")
    clus_crit.to_csv(OUT / "tables" / "criteria_seed_cluster_30_20.csv", index=False, encoding="utf-8-sig")

    make_figure(paired_case)

    print("=== Summary Metrics (n=120 nominal, n=80 shift) ===")
    print(sum_df[["suite", "method", "n", "mean_speed_mean", "travel_time_mean", "e_v_rms_mean", "jerk_rms_mean", "min_ttc_mean", "min_gap_mean", "collisions_mean"]].to_string(index=False))
    print("\n=== Criteria (Initial-Condition Paired 120/80) ===")
    print(case_crit.to_string(index=False))
    print("\n=== Criteria (Conservative Seed-Clustered 30/20) ===")
    print(clus_crit.to_string(index=False))
    print("\n=== Per-Seed Consistency (L) ===")
    print(per_seed.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
