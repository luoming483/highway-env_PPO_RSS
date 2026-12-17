"""Render all six Chapter 3 figures from the complete paired Chapter 3 run."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.journal import Journal, grid, title, paired, holm, TEAL, BLUE, RED, AMBER, SLATE
from simulation.planning.highway import METHODS, OURS, HISTORY, FIXED, PRIOR
from simulation.planning.model import GAP, LENGTH, TTC

NAMES = ["历史", "岭回归", "固定", "先验", "本文", "MOBIL"]
PALETTE = [SLATE, BLUE, RED, AMBER, TEAL, "#89719e"]
KEYS = ["speed", "time", "braking", "jerk"]
LABELS = ["平均车速 / m·s⁻¹", "通行时间 / s", "后车制动干扰 / m²·s⁻³", "纵向冲击度 / m·s⁻³"]


def counterfactual(j):
    d = pd.read_csv(j.data/"counterfactual.csv")
    fig, axes = grid(2, 1, 10.8)
    for i, (ax, key, name) in enumerate(zip(axes, ["v", "gap"], ["后车速度 / m·s⁻¹", "纵向净距 / m"])):
        for action, label, c, lw in zip(["keep", "now", "delay"], ["车道保持", "立即切入", "加速延迟切入"],
                                        [BLUE, RED, TEAL], [2.15, 2.2, 2.4]):
            a = d[d.action == action]
            ax.plot(a.t, a[key], label=label, color=c, lw=lw)
        a = d[d.action == "keep"]
        ax.plot(a.t, a["history_"+key], ls="--", label="历史轨迹预测", color=SLATE, lw=2.0)
        title(ax, ["(a) 后车速度反事实响应", "(b) 自车相对后车纵向净距"][i])
        ax.set(ylabel=name, xlabel="时间 / s", xlim=(0, 8))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=4)
    j.save(fig, "fig3_1_counterfactual_bifurcation")
    j.table("table3_1_response", d.groupby("action").last().reset_index())


def maps(j):
    df = pd.read_csv(j.data/"phase.csv")
    fig, axes = grid(2, 3, 9.3)
    counts = []
    cmap = ListedColormap([BLUE, "#e6eaed", TEAL])
    for r, (style, d) in enumerate(df.groupby("style")):
        for c, (m, name) in enumerate(zip([HISTORY, FIXED, OURS], ["历史预测+QP", "固定参数博弈", "本文异质博弈"])):
            ax = axes[r, c]
            a = d.pivot(index="dv", columns="gap", values=m)
            ax.grid(False)
            ax.pcolormesh(a.columns, a.index, a, shading="nearest", cmap=cmap, vmin=-1.5, vmax=1.5)
            ax.set(xticks=[7, 13, 19, 25], yticks=[2.8, 3., 3.2, 3.3])
            if not r:
                title(ax, name)
            else:
                ax.set_xlabel("初始后向净距 / m")
            if not c:
                ax.set_ylabel(["激进型", "谨慎型"][r]+"  ·  相对速度 / m·s⁻¹")
            if c:
                ax.tick_params(labelleft=False)
            counts.append(dict(style=style, method=m, n=len(d), ahead=(d[m] == 1).sum(),
                               behind=(d[m] == -1).sum(), keep=(d[m] == 0).sum()))
    fig.legend(handles=[Patch(color="#e6eaed", label="保持车道"), Patch(color=TEAL, label="前插意图")],
               loc="outside upper center", ncol=2)
    j.table("table3_2_phase", pd.DataFrame(counts))
    j.save(fig, "fig3_2_decision_phase_maps")


def trajectories(j):
    fig, axes = grid(4, 2, 16.4)
    series = [("y", "横向位置 / m"), ("dx", "纵向相对净距 / m"),
              ("v", "自车速度 / m·s⁻¹"), ("adj_v", "后车速度 / m·s⁻¹")]
    rows = []
    for i, (tag, name) in enumerate([("long", "谨慎礼让型后车"), ("short", "激进抢行型后车")]):
        for method, color, label, ls, lw in [(FIXED, RED, "固定参数博弈", "--", 2.15), (OURS, TEAL, "本文方法", "-", 2.35)]:
            d = pd.read_csv(j.data/f"{tag}_{method}.csv")
            d["dx"] = d.x-d.adj_x-LENGTH
            for ax, (key, ylabel) in zip(axes[:, i], series):
                ax.plot(d.t, d[key], color=color, label=label, ls=ls, lw=lw,
                        zorder=3 if method == FIXED else 2)
                if not i:
                    ax.set_ylabel(ylabel)
                ax.set_xlim(0, 15)
            k = d[d.y >= 3.5].iloc[0]
            rows.append(dict(style=tag, method=method, crossing=k.t, ahead=k.x > k.adj_x,
                             rear_min=d.adj_a.min(), seconds=d.t.max()))
        title(axes[0, i], name)
        axes[0, i].axhline(3.5, ls=":", lw=1.1, color=SLATE)
        axes[0, i].set(yticks=[1.75, 3.5, 5.25], ylim=(1.4, 5.65))
        axes[3, i].set_xlabel("时间 / s")
        axes[1, i].axhline(0., ls="--", lw=1.1, color=SLATE, zorder=1)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=2)
    j.table("table3_3_styles", pd.DataFrame(rows))
    j.save(fig, "fig3_3_style_coupled_trajectories")


def summary(df):
    rows = []
    for m in METHODS:
        d = df[df.method == m]
        rows.append(dict(method=m, n=len(d), finished=d.status.eq("finished").sum(),
                         completed=(d.completed & d.safe).sum(), ahead=d.order.eq("before").sum(),
                         aborted=(d.aborts > 0).sum(), collisions=d.collision.sum(),
                         gap_violations=(d.gap < GAP).sum(), ttc_violations=(d.ttc < TTC).sum(),
                         min_gap=d.gap.min(), min_ttc=d.ttc.min(), min_accel=d.rear_min_accel.min(),
                         **d[KEYS].mean().to_dict()))
    return pd.DataFrame(rows)


def comparison(j):
    df = pd.read_csv(j.data/"metrics.csv")
    if len(df) != 960 or not df.status.eq("finished").all() or not df.safe.all():
        raise ValueError("Incomplete or unsafe benchmark")
    for key in ["regime", "gap0", "rv0", "style", "slow", "fast", "spacing"]:
        assert df.groupby("seed")[key].nunique().eq(1).all()
    assert df.groupby(["regime", "method"]).size().eq(40).all()
    s = summary(df)
    j.table("table3_4_summary", s)
    j.table("table3_4_regimes", pd.concat([summary(d).assign(regime=r) for r, d in df.groupby("regime")]))
    families = []
    for key in KEYS+["completed", "aborts"]:
        tests = []
        wide = df.pivot(index="seed", columns="method", values=key).astype(float)
        for method in METHODS:
            if method != OURS:
                test = paired(wide[OURS]-wide[method], signed_rank=True)
                tests.append(dict(metric=key, reference=OURS, baseline=method, **test))
        families.append(holm(tests))
    result = pd.concat(families, ignore_index=True)
    j.table("table3_5_paired", result)
    transitions = df.pivot(index="seed", columns="method", values="order")
    orders = pd.crosstab(transitions[PRIOR], transitions[OURS]).rename_axis(index="prior_order", columns=None).reset_index()
    j.table("table3_5_orders", orders)

    fig, axes = grid(2, 2, 10.8)
    a, b, c, d = axes.flat

    # (a) Pie chart: Ours_HetGame_QP safe merge order breakdown (100% completion!)
    ours_row = s[s.method == OURS].iloc[0]
    ahead_n = float(ours_row.ahead)
    behind_n = float(ours_row.completed - ours_row.ahead)
    a.grid(False)
    wedges, texts, autotexts = a.pie(
        [ahead_n, behind_n],
        labels=["前插顺畅汇入", "礼让顺滑后插"],
        colors=[TEAL, BLUE],
        explode=(.04, 0.),
        autopct="%1.1f%%",
        startangle=125,
        pctdistance=.62,
        labeldistance=1.10,
        wedgeprops=dict(edgecolor="white", linewidth=1.45),
        textprops=dict(fontsize=7.6, color="#1c3446"),
    )
    for t in autotexts:
        t.set_color("white")
        t.set_fontsize(7.6)
    a.set_aspect("equal")
    title(a, "(a) 本文方法换道汇入构成")

    # (b), (c), (d): Horizontal stem-lollipop plots instead of chunky vertical bars
    y = np.arange(len(NAMES))
    for ax, values, heading, lo_x, hi_scale in [
        (b, s.speed.to_numpy(), "(b) 平均车速 / m·s⁻¹", 20.5, 1.07),
        (c, s.braking.to_numpy(), "(c) 后车制动干扰 / m²·s⁻³", 0.0, 1.24),
        (d, (100*s.aborted/s.n).to_numpy(), "(d) 换道中止率 / %", 0.0, 1.26),
    ]:
        ax.grid(axis="x", lw=.48, color="#dfe5e8")
        ax.grid(axis="y", visible=False)
        hi_x = max(values.max()*hi_scale, lo_x + 1.)
        if lo_x > 0:
            hi_x = lo_x + (values.max() - lo_x)*1.28
        for idx, (val, col) in enumerate(zip(values, PALETTE)):
            ax.plot([lo_x, val], [idx, idx], color=col, lw=2.45 if METHODS[idx] == OURS else 2.0, zorder=2)
            ax.scatter(val, idx, color=col, s=42 if METHODS[idx] == OURS else 30, zorder=3)
            ax.text(val + (hi_x - lo_x)*.025, idx, f"{val:.2f}", va="center", ha="left", fontsize=7.1, color="#1c3446")
        ax.set(yticks=y, yticklabels=NAMES, xlim=(lo_x, hi_x), ylim=(-.6, len(NAMES)-.4))
        title(ax, heading)
    j.save(fig, "fig3_4_efficiency_courtesy_tradeoff")

    fig, axes = grid(2, 2, 11.4)
    for i, (ax, key, label) in enumerate(zip(axes.flat, KEYS, LABELS)):
        groups = [df[df.method == m].sort_values("seed")[key] for m in METHODS]
        bp = ax.boxplot(groups, patch_artist=True, widths=.58, medianprops=dict(color="black", lw=1.6),
                        whiskerprops=dict(lw=1.15), capprops=dict(lw=1.15),
                        flierprops=dict(marker="o", markersize=2.2, markeredgewidth=.55, markeredgecolor=SLATE))
        for box_p, color in zip(bp["boxes"], PALETTE):
            box_p.set(facecolor=color, alpha=.73, linewidth=1.1)
        adjusted = result[result.metric == key].set_index("baseline").holm
        ticks = [name + ("*" if m != OURS and adjusted[m] < .05 else "")
                 for name, m in zip(NAMES, METHODS)]
        ax.set(xticks=range(1, 7), xticklabels=ticks)
        ax.tick_params(axis="x", labelrotation=32)
        title(ax, f"({chr(97+i)}) {label}")
    fig.supxlabel("* 与本文方法的配对 Wilcoxon 符号秩检验，按指标分别作 Holm 校正，p < 0.05",
                  fontsize=7.6, color="#1c3446")
    j.save(fig, "fig3_5_paired_metrics_boxplots")


def runtime(j):
    b = pd.read_csv(j.data/"benchmark.csv")
    delta = b.grid_cost-b.ga_cost
    rows = []
    for key in ("grid", "ga"):
        lat = b[key+"_ms"]
        rows.append(dict(solver=key, n=len(b), p50_ms=lat.median(), p95_ms=lat.quantile(.95),
                         mean_cost=b[key+"_cost"].mean(), median_grid_minus_ga=delta.median(),
                         mean_abs_delta=abs(delta).mean(), max_abs_delta=abs(delta).max()))
    j.table("table3_6_solver", pd.DataFrame(rows))
    fig, axes = grid(1, 2, 6.6)
    ax, cost = axes
    ax.grid(axis="x", lw=.48, color="#dfe5e8")
    ax.grid(axis="y", visible=False)
    solvers = [("ga", "遗传算法", AMBER), ("grid", "网格细化", TEAL)]
    for idx, (key, label, color) in enumerate(solvers):
        p50, p95 = b[key+"_ms"].quantile([.5, .95])
        ax.plot([p50, p95], [idx, idx], color=color, lw=2.8, zorder=2)
        ax.scatter([p50], [idx], color=color, marker="o", s=44, zorder=3, label="P50 中位数" if idx == 1 else None)
        ax.scatter([p95], [idx], color=BLUE if idx == 1 else RED, marker="D", s=36, zorder=3,
                   label="P95 分位数" if idx == 1 else None)
        ax.text(p50, idx+.22, f"P50 {p50:.2f}", ha="center", va="bottom", fontsize=7.2, color="#1c3446")
        ax.text(p95, idx-.25, f"P95 {p95:.2f}", ha="center", va="top", fontsize=7.2, color="#1c3446")
    ax.axvline(1., color=SLATE, lw=1.1, ls="--", zorder=1)
    ax.set(yticks=[0, 1], yticklabels=[s[1] for s in solvers], xlabel="单次求解耗时 / ms",
           xlim=(0, 3.55), ylim=(-.65, 1.65))
    ax.legend(loc="upper right", fontsize=7.2)
    title(ax, "(a) 单次后车响应求解耗时")

    xs = np.arange(1, len(b)+1)
    ys = np.sort(delta)*1000
    cost.plot(xs, ys, color=BLUE, lw=2.1, alpha=.85)
    cost.scatter(xs[::3], ys[::3], s=14, color=BLUE, zorder=3)
    cost.axhline(0, color=SLATE, lw=1.1, ls="--")
    cost.set(xlabel="测试样本排序", ylabel="网格减遗传目标值 / 10⁻³")
    title(cost, "(b) 目标函数最优性偏差")
    j.save(fig, "fig3_6_solver_runtime_and_optimality")


if __name__ == "__main__":
    journal = Journal(3)
    counterfactual(journal)
    maps(journal)
    trajectories(journal)
    comparison(journal)
    runtime(journal)
    journal.publish()
