"""Generate full 8-figure journal-grade Chapter 3 visual suite (SimSun + Times New Roman) and clean deliverables."""
import argparse
import json
import shutil
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools" / "chapter2_experiment"))
from figure_font import register

from settings import CONFIG, OUT

DEFAULT_DEST = OUT / "delivery"

COLORS = {
    "C0": "#697987",       # 固定基准
    "F": "#2672A7",        # 极限提速
    "Afreeze": "#CC8B2C",  # 初态静态
    "L": "#1B8A83",        # 本文方法
}
METHOD_LABELS = {
    "C0": "固定基准",
    "F": "极限提速",
    "Afreeze": "初态静态",
    "L": "本文方法",
}
SCENARIO_LABELS = {
    "S1": "S1 低速大间距",
    "S2": "S2 高速大间距",
    "S3": "S3 低速小间距",
    "S4": "S4 高速小间距",
}


def setup_mpl():
    font_name = register()
    mpl.rcParams.update({
        "font.family": [font_name],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.unicode_minus": True,
        "font.size": 9.0,
        "axes.labelsize": 8.6,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 8.0,
        "axes.linewidth": 0.8,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
    })
    return font_name


def save_all_formats(fig, out_dir: Path, stem: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ["pdf", "svg", "png"]:
        p = out_dir / f"{stem}.{ext}"
        fig.savefig(p, dpi=600 if ext == "png" else None, bbox_inches="tight", pad_inches=0.05)
    svg_path = out_dir / f"{stem}.svg"
    svg_text = svg_path.read_text(encoding="utf-8").replace(
        "'Thesis Times SimSun'", "'Times New Roman', 'SimSun'"
    )
    svg_path.write_text(svg_text, encoding="utf-8")


def p_to_stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "n.s."


def draw_sig_bracket(ax, x1: float, x2: float, y: float, h: float, text: str, color="#136B65"):
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=0.75, color=color)
    ax.text(0.5 * (x1 + x2), y + h + 0.12 * h, text, ha="center", va="bottom", fontsize=7.5, color=color)


# ==============================================================================
# 图 3.1：方法整体闭环框架图
# ==============================================================================
def plot_fig3_1_framework(figs_dir: Path):
    cm = 1.0 / 2.54
    fig, ax = plt.subplots(figsize=(14.6 * cm, 8.2 * cm))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 58)
    ax.axis("off")

    grp_top = FancyBboxPatch(
        (31.0, 33.5), 67.5, 19.0,
        boxstyle="round,pad=0.35,rounding_size=1.2",
        facecolor="#F1F9F8", edgecolor="#1B8A83", linewidth=1.1, linestyle="-"
    )
    ax.add_patch(grp_top)
    ax.text(64.75, 55.2, "本章新增：强化学习规划权重在线自适应层（周期 1.0 s，在线冻结参数）",
            ha="center", va="center", fontsize=8.6, color="#136B65")

    grp_bot = FancyBboxPatch(
        (1.5, 4.5), 97.0, 18.5,
        boxstyle="round,pad=0.35,rounding_size=1.2",
        facecolor="#F6F7F9", edgecolor="#697987", linewidth=1.0, linestyle="--"
    )
    ax.add_patch(grp_bot)
    ax.text(50.0, 1.7, "第二章既有：主从博弈换道决策、二次规划轨迹生成与双层硬安全校验层",
            ha="center", va="center", fontsize=8.6, color="#4E5D6C")

    def add_box(x, y, w, h, title, subtitle, ec="#333333", fc="#FFFFFF", lw=0.9, title_color="#111111"):
        box = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.25,rounding_size=1.0",
            facecolor=fc, edgecolor=ec, linewidth=lw
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h * 0.67, title, ha="center", va="center", fontsize=8.4, color=title_color)
        ax.text(x + w / 2, y + h * 0.28, subtitle, ha="center", va="center", fontsize=7.1, color="#555555", linespacing=1.25)

    add_box(1.2, 35.8, 26.8, 14.2, "交互状态感知", "车速差 / 三车净距与相对速\n最小 TTC / 连续横移进度", ec="#4E5D6C")
    add_box(33.5, 35.8, 28.2, 14.2, "轻量级策略网络", "双隐藏层 64×64 MLP\nTanh 激活前向推理", ec="#1B8A83", lw=1.1, title_color="#136B65")
    add_box(67.8, 35.8, 28.8, 14.2, "对称指数映射与限幅", r"$w_i = w_{i,0}\cdot 2^{u_i}$" + "\n输出有界权重 " + r"$[w_v, w_a, w_j]$", ec="#1B8A83", lw=1.1, title_color="#136B65")

    add_box(67.8, 6.8, 28.8, 14.0, "主从博弈与二次规划", "后车最优响应预测\n纵向轨迹二次规划求解", ec="#4E5D6C")
    add_box(34.2, 6.8, 27.6, 14.0, "双层硬安全校验", "动态安全车距与碰撞时间\n硬约束保底与回退制动", ec="#4E5D6C")
    add_box(3.2, 6.8, 25.2, 14.0, "车辆动力学闭环执行", "0.2 s 状态采样更新\n横向跟踪与纵向加减速", ec="#4E5D6C")

    def add_arrow(p1, p2, color="#222222", ls="-", lw=0.95):
        arr = FancyArrowPatch(
            p1, p2, arrowstyle="-|>,head_length=4.2,head_width=2.5",
            color=color, linestyle=ls, linewidth=lw, shrinkA=1.5, shrinkB=1.5
        )
        ax.add_patch(arr)

    add_arrow((28.0, 42.9), (33.5, 42.9), color="#1B8A83", lw=1.05)
    add_arrow((61.7, 42.9), (67.8, 42.9), color="#1B8A83", lw=1.05)
    add_arrow((82.2, 35.8), (82.2, 20.8), color="#1B8A83", lw=1.05)
    ax.text(83.8, 28.3, "动态权重\n" + r"$[w_v, w_a, w_j]$", ha="left", va="center", fontsize=7.5, color="#136B65")

    add_arrow((67.8, 13.8), (61.8, 13.8), color="#333333")
    add_arrow((34.2, 13.8), (28.4, 13.8), color="#333333")
    add_arrow((14.25, 20.8), (14.25, 35.8), color="#333333")
    ax.text(12.8, 28.3, "下一周期\n状态反馈", ha="right", va="center", fontsize=7.5, color="#444444")

    train_box = FancyBboxPatch(
        (24.5, 25.8), 46.0, 5.0,
        boxstyle="round,pad=0.25,rounding_size=0.8",
        facecolor="#FFFDF7", edgecolor="#CC8B2C", linewidth=0.85, linestyle=":"
    )
    ax.add_patch(train_box)
    ax.text(47.5, 28.3, "离线训练：车速效率 + 平顺 + 安全积分奖励", ha="center", va="center", fontsize=7.3, color="#996515")
    add_arrow((47.5, 31.0), (47.5, 35.8), color="#CC8B2C", ls=":", lw=0.9)

    save_all_formats(fig, figs_dir, "fig3_1_framework")
    plt.close(fig)


# ==============================================================================
# 图 3.2（新增直观大图）：俯视二维车道换道空间轨迹与同刻车身位置对比图
# ==============================================================================
def _draw_car_rect(ax, x: float, y: float, heading: float, fc: str, ec: str, alpha: float = 0.85, lw: float = 0.8, z: int = 4):
    # Visual aspect adjustment: longitudinal x spans ~245 m, lateral y spans 7 m, so scale visual heading slightly
    L_car, W_car = 5.4, 1.35  # slightly exaggerated length (5.4m vs 4.8m) for crisp visibility at 240m scale
    vis_ang = np.arctan(np.tan(heading) * 6.0) * 0.35
    c, s = np.cos(vis_ang), np.sin(vis_ang)
    corners = np.array([
        [-L_car / 2, -W_car / 2],
        [L_car / 2, -W_car / 2],
        [L_car / 2, W_car / 2],
        [-L_car / 2, W_car / 2],
    ])
    rot = np.column_stack([corners[:, 0] * c - corners[:, 1] * s + x, corners[:, 0] * s + corners[:, 1] * c + y])
    poly = Polygon(rot, closed=True, facecolor=fc, edgecolor=ec, alpha=alpha, linewidth=lw, zorder=z)
    ax.add_patch(poly)


def plot_fig3_2_birdseye_trajectory(figs_dir: Path):
    """Top-down 2-lane road spatial trajectory & synchronized timestamp footprint comparison."""
    cm = 1.0 / 2.54
    fig = plt.figure(figsize=(14.6 * cm, 9.8 * cm))
    gs = fig.add_gridspec(2, 1, hspace=0.38, left=0.095, right=0.985, top=0.86, bottom=0.20)
    ax_top = fig.add_subplot(gs[0, 0])
    ax_bot = fig.add_subplot(gs[1, 0])
    cax = fig.add_axes([0.14, 0.075, 0.78, 0.026])

    df = pd.read_csv(OUT / "data" / "detailed_scene_S2.csv")
    c0_df = df[df["method"] == "C0"].reset_index(drop=True)
    # Use median model L_2 (travel=8.774s, identical 0.0s merge as L_0/L_1) for crisp physical vehicle snapshots
    l_df = df[df["method"] == "L_2"].reset_index(drop=True)

    cmap = LinearSegmentedColormap.from_list("speed_cmap", ["#7BA6C9", "#288BA8", "#1B8A83", "#0B5D56"])
    norm = Normalize(vmin=20.0, vmax=24.6)

    snap_times = [0.0, 2.0, 4.4, 6.6, 8.8]

    panels = [
        (ax_top, c0_df, "固定基准"),
        (ax_bot, l_df, "本文方法"),
    ]

    for idx_p, (ax, sub, title) in enumerate(panels):
        # Road surface & lane markings
        ax.axhspan(0.0, 7.0, color="#F6F8FA", zorder=0)
        ax.axhline(0.0, color="#444444", linewidth=1.0, zorder=1)
        ax.axhline(7.0, color="#444444", linewidth=1.0, zorder=1)
        ax.axhline(3.5, color="#8C99A6", linestyle=(0, (6, 5)), linewidth=0.9, zorder=1)

        ax.text(-42.5, 1.75, "原车道", ha="left", va="center", fontsize=7.4, color="#555555")
        ax.text(-42.5, 5.25, "目标快车道", ha="left", va="center", fontsize=7.4, color="#136B65")

        # Speed-colored continuous trajectory ribbon for ego
        pts = np.column_stack([sub["ev_x"].to_numpy(), sub["ev_y"].to_numpy()]).reshape(-1, 1, 2)
        segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
        lc = LineCollection(segs, cmap=cmap, norm=norm, linewidths=2.5, zorder=3)
        lc.set_array(sub["ev_v"].to_numpy()[:-1])
        ax.add_collection(lc)

        # Draw surrounding car (slow front car CV in lane 1 & rear car RV in lane 2) at key timestamps
        for k_idx, ts in enumerate(snap_times):
            row = sub[np.isclose(sub["t"], ts)].iloc[0]
            alpha_step = 0.25 + 0.15 * k_idx
            # Slow front car CV (lane 1, y=1.75)
            if k_idx in (0, 1, 4):
                _draw_car_rect(ax, row["cv_x"], row["cv_y"], 0.0, fc="#9AA7B2", ec="#4E5D6C", alpha=alpha_step * 0.85, lw=0.65, z=3)
            # Target rear car RV (lane 2, y=5.25)
            if k_idx in (0, 2, 4):
                _draw_car_rect(ax, row["rv_x"], row["rv_y"], 0.0, fc="#E5A93C", ec="#8C5D0B", alpha=alpha_step * 0.85, lw=0.65, z=3)

            # Ego vehicle footprint + timestamp tag
            is_last = (k_idx == len(snap_times) - 1)
            ego_fc = "#1B8A83" if idx_p == 1 else "#697987"
            _draw_car_rect(ax, row["ev_x"], row["ev_y"], row["ev_heading"], fc=ego_fc, ec="#111111", alpha=0.95 if is_last else 0.42 + 0.12 * k_idx, lw=0.9 if is_last else 0.65, z=5)
            y_lbl = -0.22 if row["ev_y"] < 3.5 else 7.20
            va_lbl = "top" if row["ev_y"] < 3.5 else "bottom"
            ax.text(row["ev_x"], y_lbl, f"{ts:.1f} s", ha="center", va=va_lbl, fontsize=6.7, color="#111111")

        ax.set_xlim(-55.0, 212.0)
        ax.set_ylim(-1.45, 8.45)
        ax.set_yticks([1.75, 5.25])
        ax.set_yticklabels(["1.75", "5.25"], fontsize=7.8)
        ax.set_ylabel("横向位置 / m", fontsize=8.2)
        if idx_p == 1:
            ax.set_xlabel(r"道路纵向行驶位置 $s$ / m", fontsize=8.4)
        ax.set_title(title, fontsize=8.4, color="#111111", pad=5)

    # Shared top legend for vehicle roles
    leg_handles = [
        mpatches.Patch(facecolor="#1B8A83", edgecolor="#111111", label="本文方法自车快照"),
        mpatches.Patch(facecolor="#697987", edgecolor="#111111", label="固定基准自车快照"),
        mpatches.Patch(facecolor="#9AA7B2", edgecolor="#4E5D6C", label="原车道慢速前车"),
        mpatches.Patch(facecolor="#E5A93C", edgecolor="#8C5D0B", label="目标车道后车"),
    ]
    fig.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.54, 0.99), ncol=4, frameon=False, fontsize=7.8, columnspacing=1.1)

    # Horizontal colorbar for ego speed along trajectory
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cb.set_label(r"自车轨迹瞬时车速 $v$ / (m·s$^{-1}$)", fontsize=8.0)
    cb.ax.tick_params(labelsize=7.6)

    save_all_formats(fig, figs_dir, "fig3_2_birdseye_trajectory")
    plt.close(fig)


# ==============================================================================
# 图 3.3（新增直观大图）：四类交互场景（S1–S4）全样本平均车速爬升曲线对比图
# ==============================================================================
def plot_fig3_3_scenario_speed_profiles(figs_dir: Path, paired_case: pd.DataFrame):
    cm = 1.0 / 2.54
    fig, axes = plt.subplots(2, 2, figsize=(14.6 * cm, 9.8 * cm))
    plt.subplots_adjust(left=0.095, right=0.985, bottom=0.085, top=0.855, wspace=0.25, hspace=0.35)

    sp = pd.read_csv(OUT / "data" / "nominal_120_speed_profiles.csv")

    sc_titles = {
        "S1": "低速后车+大间距",
        "S2": "高速后车+大间距",
        "S3": "低速后车+小间距",
        "S4": "高速后车+小间距",
    }

    for ax, sc in zip(axes.flat, ["S1", "S2", "S3", "S4"]):
        sub = sp[(sp["scenario"] == sc) & (sp["t"] <= 9.6)]
        c0_g = sub[sub["method"] == "C0"].groupby("t")["v"]
        af_g = sub[sub["method"] == "Afreeze"].groupby("t")["v"]
        l_g = sub[sub["method"] == "L"].groupby("t")["v"]

        t_arr = np.array(sorted(sub["t"].unique()))
        c0_m = c0_g.mean().to_numpy()
        af_m = af_g.mean().to_numpy()
        l_m = l_g.mean().to_numpy()

        ax.axhline(25.0, color="#666666", linestyle=":", linewidth=0.85, zorder=1)

        # Shaded speed gain area between 本文方法 and 固定基准!
        ax.fill_between(t_arr, c0_m, l_m, where=(l_m >= c0_m), color="#1B8A83", alpha=0.18, zorder=2)

        ax.plot(t_arr, c0_m, color=COLORS["C0"], linestyle="--", linewidth=1.25, zorder=3)
        ax.plot(t_arr, af_m, color=COLORS["Afreeze"], linestyle="-.", linewidth=1.15, zorder=3)
        ax.plot(t_arr, l_m, color=COLORS["L"], linestyle="-", linewidth=1.6, zorder=4)

        ax.set_ylim(19.4, 25.6)
        ax.set_xlim(0.0, 9.6)
        if sc in ("S3", "S4"):
            ax.set_xlabel(r"行驶时间 $t$ / s", fontsize=8.4)
        ax.set_ylabel(r"平均行驶车速 $v$ / (m·s$^{-1}$)", fontsize=8.4)
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.28)
        ax.set_title(sc_titles[sc], fontsize=8.4, color="#111111", pad=5)

    handles = [
        mlines.Line2D([], [], color=COLORS["C0"], linestyle="--", linewidth=1.3, label="固定基准"),
        mlines.Line2D([], [], color=COLORS["Afreeze"], linestyle="-.", linewidth=1.2, label="初态静态"),
        mlines.Line2D([], [], color=COLORS["L"], linestyle="-", linewidth=1.6, label="本文方法"),
        mpatches.Patch(facecolor="#1B8A83", alpha=0.22, edgecolor="none", label="提速增益区"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.54, 0.975), ncol=4, frameon=False, fontsize=8.0, columnspacing=1.2)

    save_all_formats(fig, figs_dir, "fig3_3_scenario_speed_profiles")
    plt.close(fig)


# ==============================================================================
# 图 3.4（新增直观大图）：双典型场景下“车速—加速度—冲击度（顿挫感）”三层动态响应对比图
# ==============================================================================
def plot_fig3_4_kinematic_smoothness(figs_dir: Path):
    cm = 1.0 / 2.54
    fig, axes = plt.subplots(3, 2, figsize=(14.6 * cm, 11.4 * cm), sharex="col")
    plt.subplots_adjust(left=0.105, right=0.985, bottom=0.07, top=0.865, wspace=0.24, hspace=0.25)

    s2_df = pd.read_csv(OUT / "data" / "detailed_scene_S2.csv")
    s4_df = pd.read_csv(OUT / "data" / "detailed_scene_S4_yield.csv")

    col_configs = [
        (0, s2_df, "工况一：存在可并道窗口", (0.0, 3.0), 9.3),
        (1, s4_df, "工况二：高速后车近距封堵", (5.5, 8.5), 10.4),
    ]

    for col_idx, df_sc, col_title, lc_span, xmax in col_configs:
        c0_tr = df_sc[df_sc["method"] == "C0"]
        f_tr = df_sc[df_sc["method"] == "F"]
        l_tr = df_sc[df_sc["method"].isin(["L_0", "L_1", "L_2"])]
        l_mean = l_tr.groupby("t", as_index=False)[["ev_v", "ev_a", "ev_j"]].mean()

        row_defs = [
            (0, "ev_v", r"车速 $v$ / (m·s$^{-1}$)", (19.3, 25.7) if col_idx == 0 else (15.8, 25.7)),
            (1, "ev_a", r"加速度 $a$ / (m·s$^{-2}$)", (-0.35, 1.75) if col_idx == 0 else (-2.6, 2.3)),
            (2, "ev_j", r"冲击度 $j$ / (m·s$^{-3}$)", (-4.4, 4.4)),
        ]

        for row_idx, field, ylabel, ylims in row_defs:
            ax = axes[row_idx, col_idx]
            ax.axvspan(lc_span[0], lc_span[1], color="#E9F6F5", alpha=0.55, zorder=0)

            if row_idx == 0:
                ax.axhline(25.0, color="#666666", linestyle=":", linewidth=0.8)
                ax.set_title(col_title, fontsize=8.4, color="#111111", pad=5)
            else:
                ax.axhline(0.0, color="#777777", linestyle=":", linewidth=0.75)

            if row_idx == 2:
                # Highlight [-1.0, +1.0] smooth comfort band on jerk panel!
                ax.axhspan(-1.0, 1.0, color="#FFFDF2", alpha=0.7, zorder=0)
                ax.axhline(1.0, color="#CC8B2C", linestyle="--", linewidth=0.6, alpha=0.6)
                ax.axhline(-1.0, color="#CC8B2C", linestyle="--", linewidth=0.6, alpha=0.6)
                ax.set_xlabel(r"行驶时间 $t$ / s", fontsize=8.4)

            ax.plot(c0_tr["t"], c0_tr[field], color=COLORS["C0"], linestyle="--", linewidth=1.15, zorder=3)
            ax.plot(f_tr["t"], f_tr[field], color=COLORS["F"], linestyle="-.", linewidth=1.15, zorder=3)
            ax.plot(l_mean["t"], l_mean[field], color=COLORS["L"], linestyle="-", linewidth=1.5, zorder=4)

            ax.set_xlim(0.0, xmax)
            ax.set_ylim(*ylims)
            if col_idx == 0:
                ax.set_ylabel(ylabel, fontsize=8.3)
            ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.28)

    handles = [
        mlines.Line2D([], [], color=COLORS["C0"], linestyle="--", linewidth=1.25, label="固定基准"),
        mlines.Line2D([], [], color=COLORS["F"], linestyle="-.", linewidth=1.25, label="极限提速"),
        mlines.Line2D([], [], color=COLORS["L"], linestyle="-", linewidth=1.55, label="本文方法"),
        mpatches.Patch(facecolor="#E9F6F5", edgecolor="none", label="换道横向执行区间"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.54, 0.975), ncol=4, frameon=False, fontsize=7.9, columnspacing=1.1)

    save_all_formats(fig, figs_dir, "fig3_4_kinematic_smoothness")
    plt.close(fig)


# ==============================================================================
# 图 3.5：换道三阶段代价权重在线演化机理图
# ==============================================================================
def plot_fig3_5_weight_evolution(figs_dir: Path):
    cm = 1.0 / 2.54
    fig, axes = plt.subplots(1, 3, figsize=(14.6 * cm, 6.4 * cm))
    plt.subplots_adjust(left=0.085, right=0.985, bottom=0.14, top=0.80, wspace=0.42)

    nom_steps = pd.read_csv(OUT / "data" / "eval_nominal_steps_L.csv")
    shf_steps = pd.read_csv(OUT / "data" / "eval_shift_steps_L.csv")

    grp_free = nom_steps[nom_steps["scenario"].isin(["S1", "S2", "S3"])].copy()
    grp_busy = shf_steps[shf_steps["scenario"] == "S4"].copy()
    for d in (grp_free, grp_busy):
        d["rw_v"] = d["w_v"] / 1.0
        d["rw_a"] = d["w_a"] / 0.15
        d["rw_j"] = d["w_j"] / 0.20

    phases = [0.0, 0.5, 1.0]
    px = np.arange(3)
    p_labels = ["换道准备", "横向变道", "入道巡航"]
    w_specs = [
        ("rw_v", r"速度权重倍率 $w_v / w_{v,0}$", "速度权重阶段调节"),
        ("rw_a", r"加速度权重倍率 $w_a / w_{a,0}$", "加速度权重阶段调节"),
        ("rw_j", r"冲击度权重倍率 $w_j / w_{j,0}$", "冲击度权重阶段调节"),
    ]

    for col_idx, (col_name, ylabel, title) in enumerate(w_specs):
        ax = axes[col_idx]
        ax.axhline(1.0, color=COLORS["C0"], linestyle=":", linewidth=0.9)
        for grp, color, marker in [(grp_free, COLORS["L"], "o"), (grp_busy, "#C85A32", "s")]:
            means = [float(grp[grp["phase"] == p][col_name].mean()) for p in phases]
            q25 = [float(np.percentile(grp[grp["phase"] == p][col_name], 25)) for p in phases]
            q75 = [float(np.percentile(grp[grp["phase"] == p][col_name], 75)) for p in phases]
            ax.plot(px, means, marker=marker, markersize=5.0, linewidth=1.3, color=color, zorder=4)
            ax.fill_between(px, q25, q75, color=color, alpha=0.16, zorder=2)

        ax.set_xticks(px)
        ax.set_xticklabels(p_labels, fontsize=7.8)
        ax.set_ylim(0.42, 2.15)
        ax.set_yticks([0.5, 1.0, 1.5, 2.0])
        ax.set_ylabel(ylabel, fontsize=8.3)
        ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.28)
        ax.set_title(title, fontsize=8.4, color="#111111", pad=5)

    top_handles = [
        mlines.Line2D([], [], color=COLORS["C0"], linestyle=":", linewidth=1.0, label="固定基准"),
        mlines.Line2D([], [], color=COLORS["L"], marker="o", markersize=5.0, linewidth=1.3, label="畅通可并道工况"),
        mlines.Line2D([], [], color="#C85A32", marker="s", markersize=5.0, linewidth=1.3, label="高速后车逼近工况"),
    ]
    fig.legend(handles=top_handles, loc="upper center", bbox_to_anchor=(0.54, 0.975), ncol=3, frameon=False, fontsize=8.0, columnspacing=1.5)

    save_all_formats(fig, figs_dir, "fig3_5_weight_evolution")
    plt.close(fig)


# ==============================================================================
# 图 3.6：固定权重帕累托边界突破与四场景协同推进矢量图
# ==============================================================================
def plot_fig3_6_pareto_frontier(figs_dir: Path, paired_case: pd.DataFrame):
    cm = 1.0 / 2.54
    fig, axes = plt.subplots(1, 2, figsize=(14.6 * cm, 7.1 * cm))
    plt.subplots_adjust(left=0.09, right=0.985, bottom=0.16, top=0.87, wspace=0.29)

    ax0 = axes[0]
    grid_df = pd.read_csv(OUT / "tables" / "dev_static_grid.csv")
    val_dfs = []
    for s in [0, 1, 2]:
        vdf = pd.read_csv(OUT / "data" / f"validation_seed{s}.csv")
        val_dfs.append(vdf[vdf["checkpoint_phase"] == "final_after_update"])
    val_l = pd.concat(val_dfs, ignore_index=True)
    l_dev_speed = float(val_l["mean_speed"].mean())
    l_dev_jerk = float(val_l["jerk_rms"].mean())

    c0_row = grid_df[grid_df["index"] == 13].iloc[0]
    f_row = grid_df[grid_df["index"] == 18].iloc[0]

    ax0.axvspan(0.135, 0.255, ymin=0.62, ymax=1.0, color="#E9F6F5", alpha=0.45, zorder=0)
    ax0.text(0.145, 23.22, "↖ 理想方向\n（高效且平顺）", fontsize=7.3, color="#136B65", va="top", ha="left")

    ax0.scatter(grid_df["jerk_rms"], grid_df["mean_speed"], s=25, facecolor="#D0D7DE", edgecolor="#57606A", linewidth=0.65, label="27 组固定权重网格", zorder=2)
    pts = grid_df[["jerk_rms", "mean_speed"]].sort_values("jerk_rms").to_numpy()
    pareto, best_v = [], -1e9
    for jv, vv in pts:
        if vv > best_v:
            pareto.append((jv, vv))
            best_v = vv
    pareto = np.array(pareto)
    ax0.plot(pareto[:, 0], pareto[:, 1], linestyle="--", linewidth=0.9, color="#697987", label="固定权重帕累托边界", zorder=2)

    ax0.scatter([c0_row["jerk_rms"]], [c0_row["mean_speed"]], s=52, marker="s", color=COLORS["C0"], edgecolor="#111111", linewidth=0.8, zorder=4, label="固定基准")
    ax0.scatter([f_row["jerk_rms"]], [f_row["mean_speed"]], s=56, marker="^", color=COLORS["F"], edgecolor="#111111", linewidth=0.8, zorder=4, label="极限提速")
    ax0.scatter([l_dev_jerk], [l_dev_speed], s=118, marker="*", color=COLORS["L"], edgecolor="#111111", linewidth=0.85, zorder=5, label="本文方法")

    ax0.annotate(
        f"本文方法\n({l_dev_speed:.2f} m/s, {l_dev_jerk:.3f})",
        xy=(l_dev_jerk, l_dev_speed), xytext=(0.345, 23.08),
        fontsize=7.1, color="#136B65", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.16", facecolor="#FFFFFF", edgecolor="#1B8A83", lw=0.65, alpha=0.94),
        arrowprops=dict(arrowstyle="->", color="#1B8A83", lw=0.75, shrinkA=2, shrinkB=5), zorder=6,
    )
    ax0.annotate(
        "极限提速\n(冲击偏大)",
        xy=(f_row["jerk_rms"], f_row["mean_speed"]), xytext=(0.432, 22.12),
        fontsize=7.1, color=COLORS["F"], ha="center", va="center",
        arrowprops=dict(arrowstyle="->", color=COLORS["F"], lw=0.75, shrinkA=2, shrinkB=5), zorder=6,
    )
    ax0.annotate(
        "固定基准",
        xy=(c0_row["jerk_rms"], c0_row["mean_speed"]), xytext=(0.242, 21.38),
        fontsize=7.2, color="#333333", ha="center", va="center",
        arrowprops=dict(arrowstyle="->", color="#555555", lw=0.75, shrinkA=2, shrinkB=4), zorder=6,
    )

    ax0.set_xlim(0.135, 0.475)
    ax0.set_ylim(19.35, 23.45)
    ax0.set_xlabel(r"纵向冲击度 $j_{\mathrm{RMS}}$ / (m·s$^{-3}$)  [越左越平顺 ←]", fontsize=8.4)
    ax0.set_ylabel(r"平均行驶车速 $\bar{v}$ / (m·s$^{-1}$)  [越上越高效 ↑]", fontsize=8.4)
    ax0.grid(True, linestyle="--", linewidth=0.5, alpha=0.28)
    ax0.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="none", framealpha=0.88, fontsize=7.2)
    ax0.text(0.0, 1.03, "(a) 固定权重帕累托边界与在线自适应对比", transform=ax0.transAxes, fontsize=8.4, ha="left", va="bottom")

    ax1 = axes[1]
    nom = paired_case[paired_case["suite"] == "nominal"]
    sc_markers = {"S1": "o", "S2": "s", "S3": "^", "S4": "D"}
    callout_xy = {"S1": (0.69, 23.16), "S2": (0.69, 22.72), "S3": (0.69, 22.28), "S4": (0.66, 21.75)}

    for sc in ["S1", "S2", "S3", "S4"]:
        c0_s = nom[(nom["scenario"] == sc) & (nom["method"] == "C0")]
        l_s = nom[(nom["scenario"] == sc) & (nom["method"] == "L")]
        j0, v0 = float(c0_s["jerk_rms"].mean()), float(c0_s["mean_speed"].mean())
        j1, v1 = float(l_s["jerk_rms"].mean()), float(l_s["jerk_rms"].mean() * 0 + l_s["mean_speed"].mean())

        ax1.scatter([j0], [v0], s=42, marker=sc_markers[sc], facecolor="#FFFFFF", edgecolor=COLORS["C0"], linewidth=1.2, zorder=3)
        ax1.scatter([j1], [v1], s=52, marker=sc_markers[sc], facecolor=COLORS["L"], edgecolor="#111111", linewidth=0.75, zorder=4)
        ax1.add_patch(FancyArrowPatch((j0, v0), (j1, v1), arrowstyle="-|>,head_length=4.0,head_width=2.3", color="#1B8A83", linewidth=1.1, shrinkA=4, shrinkB=4, zorder=3))
        dv, dj_pct = v1 - v0, 100.0 * (j1 - j0) / j0
        tx, ty = callout_xy[sc]
        ax1.annotate(
            f"{SCENARIO_LABELS[sc]}：+{dv:.2f} m/s，冲击 {dj_pct:.0f}%",
            xy=(j1, v1), xytext=(tx, ty), fontsize=6.9, color="#111111", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFFFFF", edgecolor="#C8D1D9", lw=0.6, alpha=0.94),
            arrowprops=dict(arrowstyle="->", color="#7B8A97", lw=0.65, shrinkA=2, shrinkB=5), zorder=5,
        )

    h_b = [
        mlines.Line2D([], [], color=COLORS["C0"], marker="o", linestyle="None", markerfacecolor="#FFFFFF", markeredgewidth=1.2, markersize=5.2, label="固定基准起点"),
        mlines.Line2D([], [], color=COLORS["L"], marker="o", linestyle="None", markerfacecolor=COLORS["L"], markeredgecolor="#111111", markersize=5.5, label="本文方法终点"),
        mlines.Line2D([], [], color="#1B8A83", linewidth=1.1, label="优化推进方向（↖ 提速降冲击）"),
    ]
    ax1.set_xlim(0.16, 1.04)
    ax1.set_ylim(20.15, 23.48)
    ax1.set_xlabel(r"纵向冲击度 $j_{\mathrm{RMS}}$ / (m·s$^{-3}$)  [越左越平顺 ←]", fontsize=8.4)
    ax1.set_ylabel(r"平均行驶车速 $\bar{v}$ / (m·s$^{-1}$)  [越上越高效 ↑]", fontsize=8.4)
    ax1.grid(True, linestyle="--", linewidth=0.5, alpha=0.28)
    ax1.legend(handles=h_b, loc="lower left", bbox_to_anchor=(0.01, 0.01), frameon=False, fontsize=7.1)
    ax1.text(0.0, 1.03, "(b) 四类交互工况下的提速与平顺协同增益", transform=ax1.transAxes, fontsize=8.4, ha="left", va="bottom")

    save_all_formats(fig, figs_dir, "fig3_6_pareto_frontier")
    plt.close(fig)


# ==============================================================================
# 图 3.7：常规与严苛偏移双工况多维性能统计分布对比图
# ==============================================================================
def plot_fig3_7_statistical_boxplots(figs_dir: Path, paired_case: pd.DataFrame, clus_tests: pd.DataFrame):
    cm = 1.0 / 2.54
    fig, axes = plt.subplots(2, 3, figsize=(14.6 * cm, 11.2 * cm))
    plt.subplots_adjust(left=0.095, right=0.985, bottom=0.075, top=0.825, wspace=0.33, hspace=0.44)

    methods = ["C0", "F", "Afreeze", "L"]
    x_pos = np.arange(len(methods))
    x_labels = [METHOD_LABELS[m] for m in methods]
    rng = np.random.default_rng(2026)

    specs = [
        ("mean_speed", r"平均行驶车速 $\bar{v}$ / (m·s$^{-1}$) ↑", "{:.2f}", None),
        ("jerk_rms", r"纵向冲击度 $j_{\mathrm{RMS}}$ / (m·s$^{-3}$) ↓", "{:.3f}", None),
        ("min_gap", r"最小安全净距 $g_{\min}$ / m ↑", "{:.1f}", 5.0),
    ]
    suites = [("nominal", "常规交通工况（N = 120）"), ("shift", "严苛偏移工况（N = 80）")]

    for row_idx, (suite_key, suite_title) in enumerate(suites):
        sub_suite = paired_case[paired_case["suite"] == suite_key]
        for col_idx, (metric, ylabel, fmt, ref_line) in enumerate(specs):
            ax = axes[row_idx, col_idx]
            panel_letter = chr(ord("a") + row_idx * 3 + col_idx)
            vals_list = [sub_suite[sub_suite["method"] == m][metric].to_numpy() for m in methods]
            means = [float(np.mean(v)) for v in vals_list]

            for idx, (m, vals) in enumerate(zip(methods, vals_list)):
                jitter = rng.uniform(-0.15, 0.15, size=len(vals))
                ax.scatter(np.full(len(vals), idx) + jitter, vals, s=5.0, color=COLORS[m], alpha=0.20, edgecolors="none", zorder=1)

            bp = ax.boxplot(
                vals_list, positions=x_pos, widths=0.44, patch_artist=True, showfliers=False, zorder=2,
                medianprops=dict(color="#111111", linewidth=1.0),
                whiskerprops=dict(color="#333333", linewidth=0.75),
                capprops=dict(color="#333333", linewidth=0.75),
                boxprops=dict(linewidth=0.75, edgecolor="#222222"),
            )
            for patch, m in zip(bp["boxes"], methods):
                patch.set_facecolor(COLORS[m])
                patch.set_alpha(0.76)

            ax.scatter(x_pos, means, marker="D", s=17, facecolor="#FFFFFF", edgecolor="#111111", linewidth=0.85, zorder=4)

            all_concat = np.concatenate(vals_list)
            y_min_raw, y_max_raw = float(np.percentile(all_concat, 1)), float(np.percentile(all_concat, 99))
            if ref_line is not None:
                y_min_raw = min(y_min_raw, 0.0)
            span = max(y_max_raw - y_min_raw, 1e-3)
            y_low = max(0.0, y_min_raw - 0.08 * span) if metric in ("jerk_rms", "min_gap") else y_min_raw - 0.08 * span
            y_high = y_max_raw + 0.42 * span
            ax.set_ylim(y_low, y_high)

            if ref_line is not None:
                ax.axhline(ref_line, color="#B83A2D", linestyle="--", linewidth=0.8, alpha=0.85, zorder=3)
                ax.text(-0.42, ref_line - 3.6, "5 m 安全底线", ha="left", va="center", fontsize=6.9, color="#B83A2D")

            for idx, mv in enumerate(means):
                ax.text(
                    idx, y_low + 0.77 * (y_high - y_low), fmt.format(mv),
                    ha="center", va="center", fontsize=7.2,
                    color="#136B65" if idx == 3 else "#222222",
                    bbox=dict(boxstyle="round,pad=0.12", facecolor="#FFFFFF", edgecolor="none", alpha=0.85), zorder=5,
                )

            test_metric = "e_v_rms" if metric == "mean_speed" else metric
            p_c0 = float(clus_tests[(clus_tests["suite"] == suite_key) & (clus_tests["comparison"] == "L-C0") & (clus_tests["metric"] == test_metric)]["p_holm"].iloc[0])
            p_f = float(clus_tests[(clus_tests["suite"] == suite_key) & (clus_tests["comparison"] == "L-F") & (clus_tests["metric"] == test_metric)]["p_holm"].iloc[0])
            if metric == "jerk_rms":
                draw_sig_bracket(ax, 1, 3, y_low + 0.85 * (y_high - y_low), 0.028 * (y_high - y_low), f"较极限提速 {p_to_stars(p_f)}")
            else:
                draw_sig_bracket(ax, 0, 3, y_low + 0.85 * (y_high - y_low), 0.028 * (y_high - y_low), f"较固定基准 {p_to_stars(p_c0)}")

            ax.set_xticks(x_pos)
            ax.set_xticklabels(x_labels, fontsize=7.6, rotation=16)
            ax.set_ylabel(ylabel, fontsize=8.2)
            ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.28)
            ax.set_axisbelow(True)
            ax.text(0.0, 1.04, f"({panel_letter}) {suite_title}", transform=ax.transAxes, ha="left", va="bottom", fontsize=8.2, color="#111111")

    handles = [
        mpatches.Patch(facecolor=COLORS["C0"], edgecolor="#222222", alpha=0.78, label="固定基准（原常数权重）"),
        mpatches.Patch(facecolor=COLORS["F"], edgecolor="#222222", alpha=0.78, label="极限提速（网格整定）"),
        mpatches.Patch(facecolor=COLORS["Afreeze"], edgecolor="#222222", alpha=0.78, label="初态静态（仅首步选参）"),
        mpatches.Patch(facecolor=COLORS["L"], edgecolor="#222222", alpha=0.78, label="本文方法（在线自适应）"),
        mlines.Line2D([], [], color="none", marker="D", markerfacecolor="#FFFFFF", markeredgecolor="#111111", markersize=4.8, label="样本均值（上方数字）"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.53, 0.995), ncol=3, frameon=False, fontsize=8.0, columnspacing=1.2, handletextpad=0.5)

    save_all_formats(fig, figs_dir, "fig3_7_statistical_boxplots")
    plt.close(fig)


# ==============================================================================
# 图 3.8：PPO 训练过程收敛曲线（奖励收敛、损失收敛、平均车速）
# ==============================================================================
def plot_fig3_8_training_convergence(figs_dir: Path):
    cm = 1.0 / 2.54
    fig, axes = plt.subplots(1, 3, figsize=(14.6 * cm, 5.8 * cm))
    plt.subplots_adjust(left=0.085, right=0.985, bottom=0.18, top=0.78, wspace=0.42)

    bins = np.arange(0, 65536 + 2048, 2048)
    centers = bins[1:]
    steps_k = centers / 1e4

    ret_mat, loss_mat, spd_mat = [], [], []
    for s in [0, 1, 2]:
        tdf = pd.read_csv(OUT / "data" / f"train_curve_seed{s}.csv")
        tdf["it"] = pd.cut(tdf["step"], bins=bins, labels=centers, include_lowest=True)
        ret_s = tdf[tdf["collisions"] == 0].groupby("it", observed=False)["episode_return"].mean()
        ret_smooth = ret_s.rolling(3, center=True, min_periods=1).mean().to_numpy()
        ret_mat.append(ret_smooth)

        spd_s = tdf.groupby("it", observed=False)["mean_speed"].mean()
        spd_smooth = spd_s.rolling(3, center=True, min_periods=1).mean().to_numpy()
        spd_mat.append(spd_smooth)

        ldf = pd.read_csv(OUT / "data" / f"ppo_losses_seed{s}.csv")
        loss_med = ldf["train/loss"].rolling(3, center=True, min_periods=1).median()
        loss_smooth = loss_med.rolling(3, center=True, min_periods=1).mean().to_numpy()
        loss_mat.append(loss_smooth)

    ret_mat = np.array(ret_mat)
    loss_mat = np.array(loss_mat)
    spd_mat = np.array(spd_mat)

    specs = [
        ("奖励收敛", "回合累积奖励", ret_mat, False),
        ("损失收敛", "训练总损失", loss_mat, True),
        ("平均车速", r"平均行驶车速 $v$ / (m·s$^{-1}$)", spd_mat, False),
    ]

    for ax, (title, ylabel, mat, clip_zero) in zip(axes, specs):
        mean_v = mat.mean(axis=0)
        std_v = mat.std(axis=0)
        low_v = np.maximum(0.0, mean_v - std_v) if clip_zero else (mean_v - std_v)
        high_v = mean_v + std_v

        ax.fill_between(steps_k, low_v, high_v, color=COLORS["L"], alpha=0.20, edgecolor="none", zorder=2)
        ax.plot(steps_k, mean_v, color=COLORS["L"], linestyle="-", linewidth=1.5, zorder=4)

        ax.set_xlim(0.0, 6.6)
        ax.set_xticks([0, 2, 4, 6])
        if clip_zero:
            ax.set_ylim(bottom=0.0)
        ax.set_xlabel(r"训练步数 / $\times 10^{4}$", fontsize=8.3)
        ax.set_ylabel(ylabel, fontsize=8.3)
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.28)
        ax.set_title(title, fontsize=8.4, color="#111111", pad=5)

    handles = [
        mlines.Line2D([], [], color=COLORS["L"], linestyle="-", linewidth=1.5, label="三随机种子均值"),
        mpatches.Patch(facecolor=COLORS["L"], alpha=0.22, edgecolor="none", label="标准差区间"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.54, 0.975), ncol=2, frameon=False, fontsize=8.0, columnspacing=1.6)

    save_all_formats(fig, figs_dir, "fig3_8_training_convergence")
    plt.close(fig)


def export_all(dest_dir: Path):
    data = OUT / "data"
    required = [
        OUT / "tables" / "dev_static_grid.csv",
        OUT / "tables" / "tests_seed_cluster_30_20.csv",
        data / "evaluation_paired_cases.csv",
        data / "detailed_scene_S2.csv",
        data / "detailed_scene_S4_yield.csv",
        data / "nominal_120_speed_profiles.csv",
        data / "eval_nominal_steps_L.csv",
        data / "eval_shift_steps_L.csv",
    ]
    required.extend(
        data / f"{prefix}_seed{seed}.csv"
        for prefix in ("validation", "train_curve", "ppo_losses")
        for seed in range(3)
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing Chapter 3 inputs: " + ", ".join(missing))

    figs_dir = dest_dir / "figs"
    out_figs = OUT / "figs"
    for folder in (out_figs, dest_dir / "data", dest_dir / "src"):
        folder.mkdir(parents=True, exist_ok=True)
    if figs_dir.exists():
        for old_f in figs_dir.glob("fig3_*.*"):
            old_f.unlink()
    figs_dir.mkdir(parents=True, exist_ok=True)

    paired_case = pd.read_csv(OUT / "data" / "evaluation_paired_cases.csv")
    clus_tests = pd.read_csv(OUT / "tables" / "tests_seed_cluster_30_20.csv")

    plot_fig3_1_framework(figs_dir)
    plot_fig3_2_birdseye_trajectory(figs_dir)
    plot_fig3_3_scenario_speed_profiles(figs_dir, paired_case)
    plot_fig3_4_kinematic_smoothness(figs_dir)
    plot_fig3_5_weight_evolution(figs_dir)
    plot_fig3_6_pareto_frontier(figs_dir, paired_case)
    plot_fig3_7_statistical_boxplots(figs_dir, paired_case, clus_tests)
    plot_fig3_8_training_convergence(figs_dir)

    # Sync clean 8 figures to OUT/figs as well
    if figs_dir.resolve() != out_figs.resolve():
        for old_f in out_figs.glob("fig3_*.*"):
            old_f.unlink()
        for f in figs_dir.glob("fig3_*.*"):
            shutil.copy2(f, out_figs / f.name)

    # Sync updated data & scripts to dest_dir
    for f in (OUT / "data").glob("*.csv"):
        if f.parent.resolve() != (dest_dir / "data").resolve():
            shutil.copy2(f, dest_dir / "data" / f.name)
    for f in HERE.glob("*.py"):
        shutil.copy2(f, dest_dir / "src" / f.name)

    print("ALL_8_FIGURES_GENERATED_AT:", str(figs_dir), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    args = parser.parse_args()
    setup_mpl()
    export_all(args.dest)
