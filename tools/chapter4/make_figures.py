"""Chapter 4 journal plates and matched statistics from the completed local runs."""
import json
import re

from tools.chapter4.common import (DATA, OUT, METHODS, SEEDS, BRANCHES, REGIMES,
                           C0, F, FROZEN, OURS, np)
import pandas as pd
from scipy.stats import rankdata
from tools.journal import (Journal, grid, title, plt, TEAL, AMBER, BLUE, SLATE, RED, holm)
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, ScalarFormatter
from ppo.multilane_env import FEATURES, weights
from simulation.planning.multilane import LANES, replay, GAP, TTC

SHORT = ["默认", "静态", "规则", "冻结", "本文", "MOBIL"]
LABELS = ["默认权重", "开发集静态最优", "规则变权", "初态冻结", "本文方法", "MOBIL"]
COLORS = [SLATE, "#755597", AMBER, BLUE, RED, TEAL]
FUTURES = ["畅通释放", "瓶颈缓行", "激进车流博弈窗口"]
SUITES = ("nominal", "shift")
NAMES = ["标称测试集", "高密扰动测试集"]
METRICS = ["completion", "collisions", "gap_violations", "ttc_violations", "min_gap", "min_ttc",
           "mean_speed", "travel_time", "jerk_rms", "accel_rms", "lane_changes", "aborts", "fallbacks", "reward"]
TESTS = ["mean_speed", "travel_time", "jerk_rms", "accel_rms", "lane_changes", "aborts", "reward"]


def signed_rank(d):
    """Exact sign permutations, doubling midranks to handle tied magnitudes."""
    x = d[d != 0]
    w = (2*rankdata(abs(x))).astype(int)
    tail = min(int(w[x < 0].sum()), int(w[x > 0].sum()))
    bits = len(w)+1
    poly = 1
    for k in w:
        poly += poly << (bits*int(k))
    mask = (1 << bits)-1
    count = sum((poly >> (bits*i)) & mask for i in range(tail+1))
    return min(1., 2*count/(1 << len(w)))


def comparison(wide, method, metric):
    delta = (wide[OURS]-wide[method]).to_numpy()
    draws = np.random.default_rng(20261215).choice(delta, (10000, len(delta))).mean(axis=1)
    lo, hi = np.quantile(draws, [.025, .975])
    return dict(reference=OURS, baseline=method, metric=metric, n=len(delta),
                nonzero=np.count_nonzero(delta), positive=np.count_nonzero(delta > 0),
                mean=delta.mean(), median=np.median(delta), low=lo, high=hi, p=signed_rank(delta))


def clean_desc(text):
    return re.sub(r"[（(][^）)]*[）)]", "", text).replace("  ", " ").strip()


def mdp():
    rows = [(f"obs_{k+1}", clean_desc(item)) for k, item in enumerate(FEATURES)]
    static_act = ", ".join(f"{v:g}" for v in json.loads((DATA/"training.json").read_text())["static_action"])
    rows += [("observation", "float32，截断至 [-2, 2]，无前后车时距离取 2，相对速度取 0"),
             ("action", "每秒输出三项对数倍率 u_v, u_a, u_j ∈ [-1, 1]，按总和 1.5 归一化映射为正代价权重"),
             ("QP", "四段凸二次规划，首段包含 0.5 s 物理冲击度项，换道附加代价 0.004"),
             ("clock", "物理步 0.05 s，规划 0.5 s，限时 48 s，路长 960 m，期望速度 28 m/s"),
             ("speed", "每半秒积分速度偏差并叠加 0.35 倍速度增量潜势，终点精确截断"),
             ("comfort", "按步长积分 -0.65 j² - 0.045 a²，冲击度 j = Δa / 0.5"),
             ("buffer", "调权步长乘软安全缓冲罚项，净距软阈值 8 m，碰撞时间软阈值 3.2 s"),
             ("variation", "相邻调权步动作平滑项 -0.005 ||Δu||²，初始前动作取零"),
             ("PPO", "3 次独立训练，各 65536 步，64×64 Tanh 网络，压缩高斯策略，初始对数标准差 -0.6"),
             ("optimizer", "4 并行环境 × 1024 步，批量 256，10 轮更新，学习率由 0.0003 线性降至 0.00003，熵系数 0.002"),
             ("advantage", "γ=0.96，λ=0.55，价值损失系数 0.05，采用跨环境观测二次项交叉拟合优势基线"),
             ("sampling", "每个环境独立打乱四种走廊工况与三种因果分支，实现分层均衡采样"),
             ("diagnostic", "仅开发集事后诊断区分受阻跟驰窗口与畅通提速窗口"),
             ("F", f"开发集安全且完成候选中平均回报最高的静态对数动作 {static_act}"),
             ("Rule_Sched", "由速度缺口、本道前距、相对速度与邻道空隙线性组合截断生成启发式变权动作"),
             ("FSM", "准备 1 s，超时 6 s，冷却 2 s，最小改善 0.008，中止回正时长 2.25 s"),
             ("safety", "硬安全阈值净距 5 m 与 TTC 2 s，可信质量 85%，礼让制动否决阈值 -2.8 m/s²"),
             ("summary", "方法汇总为场景均值，同时记录每回合最小安全裕量均值与全集最严苛下界")]
    return pd.DataFrame(rows, columns=["field", "definition"])


def tables(j, raw, data):
    j.table("table4_1_mdp_spec", mdp())
    individual, tests = [], []
    for suite in SUITES:
        frame = data[data.suite == suite]
        sub = raw[raw.suite == suite]
        seeds = sub[sub.method == OURS].groupby("learner")[METRICS].mean()
        for k, row in seeds.iterrows():
            individual.append(dict(suite=suite, learner=str(k), **row))
        individual.append(dict(suite=suite, learner="mean ± std",
                               **{c: f"{seeds[c].mean():.7g} ± {seeds[c].std():.6g}" for c in METRICS}))
        for metric in TESTS:
            wide = frame.pivot(index=["regime", "key"], columns="method", values=metric)
            tests.append(holm([dict(suite=suite, **comparison(wide, m, metric)) for m in METHODS if m != OURS]))
    j.table("table4_2_seed_reproducibility", pd.DataFrame(individual))
    for i, suite in enumerate(SUITES, 3):
        frame = data[data.suite == suite]
        groups = frame.groupby("method")
        summary = groups[METRICS].mean().loc[list(METHODS)]
        summary.insert(0, "n", groups.size())
        actual = raw[raw.suite == suite].groupby("method")
        for col in ("min_gap", "min_ttc"):
            summary["worst_"+col] = actual[col].min()
        j.table(f"table4_{i}_{suite}_summary", summary.reset_index())
    stats = pd.concat(tests, ignore_index=True)
    j.table("table4_5_paired_wilcoxon", stats)
    causal = []
    div = data[data.suite == "divergent"]
    for branch in (*BRANCHES, "all"):
        part = div if branch == "all" else div[div.regime == branch]
        for metric in TESTS:
            wide = part.groupby(["key", "method"])[metric].mean().unstack()
            causal.append(holm([dict(branch=branch, episodes=len(part)//6, ours=wide[OURS].mean(),
                                     comparator=wide[m].mean(), **comparison(wide, m, metric))
                                for m in (FROZEN, F)]))
    causal = pd.concat(causal, ignore_index=True)
    j.table("table4_6_divergent_causal", causal)
    groups = data[data.suite != "divergent"].groupby(["suite", "regime", "method"])
    breakdown = groups[METRICS].mean()
    breakdown.insert(0, "n", groups.size())
    j.table("table4_7_regime_breakdown", breakdown.reset_index())
    return stats, causal


def architecture(j):
    fig, ax = grid(1, 1, 9.5)
    ax.set(xlim=(0, 100), ylim=(0, 100))
    ax.axis("off")

    def block(x, y, w, h, color, line1, line2):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=.25,rounding_size=1.5",
                                    facecolor=color+"0D", edgecolor=color, lw=1.35))
        ax.text(x+w/2, y+h*.66, line1, color=color, ha="center", va="center", fontsize=9.2)
        ax.text(x+w/2, y+h*.3, line2, color="#263F51", ha="center", va="center", fontsize=8.1)

    def arrow(x, y, a, b, c=SLATE):
        ax.annotate("", (a, b), (x, y), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.45))

    block(8, 77, 38, 20, TEAL, "第二章  在线贝叶斯行为估计", "跟驰轨迹 → 时距后验分布")
    block(54, 77, 38, 20, BLUE, "第四章  轻量级 PPO", "18 维观测 → 三项代价权重")
    for x, label, color in [(27, "85% 可信集", TEAL), (73, "仅调节速度、加速度与冲击度权重", BLUE)]:
        arrow(x, 77, x, 65, color)
        ax.text(x+2 if x == 27 else x-2, 71, label, color=color, fontsize=7.6,
                ha="left" if x == 27 else "right", va="center")
    block(12, 48, 76, 17, "#334D62", "第三章  异质主从博弈与四段凸 QP", "跟随者响应预测    保持、向左与向右候选方案择优")
    arrow(50, 48, 50, 40)
    block(12, 23, 76, 17, RED, "硬安全与状态机独立于 RL 权重", "旋转车体净距与碰撞时间约束    礼让制动否决    确认、锁定、中止与冷却")
    arrow(50, 23, 50, 16)
    block(12, 1, 76, 15, TEAL, "三车道异质交通闭环仿真", "960 m 走廊    物理步长 0.05 s    规划周期 0.5 s    调权周期 1 s")
    for a, b in [(3, 12), (97, 88)]:
        ax.plot([b, a, a], [8, 8, 87], color=SLATE, lw=1.35)
        arrow(a, 87, 8 if a == 3 else 92, 87)
        ax.text(a+(-1.6 if a == 3 else 1.6), 48, "观测反馈", rotation=90, color=SLATE, ha="center", va="center")
    j.save(fig, "fig4_1_closed_loop_architecture")


def series(raw, suite, regime, key, method):
    """Use the common time support of all final learners, with no chosen learner."""
    group = raw[(raw.suite == suite) & (raw.regime == regime) & (raw.key == key) & (raw.method == method)]
    lines = []
    for name in group.file:
        with np.load(OUT/"traces"/name) as run:
            tr, actions = run["trace"], run["actions"]
        ego, box, _ = replay(tr)
        effective = weights(actions[np.arange(len(tr))//2])
        values = [box.y, ego.v, *(np.repeat(z[:, None], 11, axis=1) for z in
                                  (tr[:, 4], *effective.T, np.diff(tr[:, 4], prepend=0.)/.5))]
        samples = np.stack([x[:, :-1].ravel() for x in values])
        times = np.minimum(tr[:, 1, None], np.arange(11)*.05)
        durations = np.diff(times, axis=1).ravel()
        samples[6] = np.sqrt(np.cumsum(durations*samples[6]**2)/np.cumsum(durations))
        lines.append(samples)
    n = min(line.shape[1] for line in lines)
    return np.arange(n)*.05, np.mean([line[:, :n] for line in lines], axis=0)


def legend(fig, handles, columns=3):
    fig.legend(handles=handles, loc="outside upper center", ncols=columns, borderaxespad=.45)


def trajectories(j, raw):
    fig, axes = grid(6, 1, 22.8)
    fig.get_layout_engine().set(hspace=.025)
    for i, (method, ls, lw) in enumerate(zip((C0, FROZEN, OURS), ("--", ":", "-"), (2.05, 2.05, 2.45))):
        t, x = series(raw, "nominal", "S1", 5100, method)
        if method == FROZEN:
            frozen = x
        z = METHODS.index(method)
        for ax, y in zip(axes[:3], x[:3]):
            ax.plot(t, y, color=COLORS[z], ls=ls, label=LABELS[z], lw=lw)
    legend(fig, axes[0].lines)
    n = min(len(t), frozen.shape[1])
    for jrow, metric in ((3, 1), (4, 2)):
        axes[jrow].axhline(0., color=SLATE, lw=.9)
        axes[jrow].plot(t[:n], x[metric, :n]-frozen[metric, :n], color=RED, lw=2.1)
    for lane in LANES:
        axes[0].axhline(lane, color=SLATE, lw=.7, alpha=.35)
    axes[0].set(yticks=LANES, ylim=(1., 9.5))
    for y, label, color in zip(x[3:6], ("速度", "加速度", "冲击度"), (BLUE, AMBER, TEAL)):
        axes[5].step(t, y, where="post", label=label, color=color, lw=2.15)
    axes[5].legend(ncols=3, loc="upper right", fontsize=7.1)
    axes[5].set(ylim=(0., 1.88), xlabel="时间 / s")
    axes[5].text(5., 1.53, "超车", ha="center")
    axes[5].text(17., 1.53, "瓶颈", ha="center")
    from simulation.planning.multilane import make_case
    phase = make_case("S1", 5100).phase
    for ax, label in zip(axes, ["(a) 横向位置 / m", "(b) 自车速度 / m·s⁻¹",
                                "(c) 纵向加速度 / m·s⁻²", "(d) 本文方法较初态冻结的车速差 / m·s⁻¹",
                                "(e) 本文方法较初态冻结的加速度差 / m·s⁻²", "(f) 归一化代价权重"]):
        title(ax, label)
        ax.axvspan(10.+phase, 24.+phase, fc=AMBER, alpha=.09)
        ax.set_xlim(0, 44)
    j.save(fig, "fig4_2_multilane_corridor_trajectories")


def divergent(j, raw):
    fig, axes = grid(3, 2, 16.8)
    a, c, effort, accel, b, d = axes.ravel()
    handles = []
    for branch, label, color in zip(BRANCHES, FUTURES, (TEAL, RED, BLUE)):
        t, x = series(raw, "divergent", branch, 7100, OURS)
        ft, fx = series(raw, "divergent", branch, 7100, FROZEN)
        handles.append(a.plot(t, x[3], color=color, label=label, lw=2.25)[0])
        effort.plot(t, x[4], color=color, lw=2.2)
        b.plot(t, x[5], color=color, lw=2.2)
        accel.plot(t, x[2], color=color, lw=1.95)
        accel.plot(ft, fx[2], color=color, ls="--", alpha=.62, lw=1.55)
        c.plot(t, x[1], color=color, lw=2.3)
        c.plot(ft, fx[1], color=color, ls="--", alpha=.65, lw=1.65)
        n = min(len(t), len(ft))
        d.plot(t[:n], np.cumsum((x[1, :n]-fx[1, :n])*.05), color=color, lw=2.3)
    for ax, k in ((a, 3), (effort, 4), (b, 5)):
        ax.axhline(fx[k, 0], color=SLATE, ls="--", lw=1.35)
    legend(fig, handles+[Line2D([], [], color=SLATE, ls="--", lw=1.65, label="初态冻结")], 4)
    d.axhline(0, color=SLATE, lw=.9)
    for ax, label in zip(axes.ravel(), ["(a) 速度权重", "(b) 自车速度 / m·s⁻¹",
                                        "(c) 加速度权重", "(d) 纵向加速度 / m·s⁻²",
                                        "(e) 冲击度权重", "(f) 本文方法较初态冻结累计领先距离 / m"]):
        title(ax, label)
        ax.axvspan(0, 8, color=SLATE, alpha=.09)
        ax.axvline(8, color=SLATE, ls="--", lw=1.2)
        ax.set(xlim=(0, 48), xlabel="时间 / s")
        ax.margins(y=.24)
    a.text(.20, .96, "8.0 s 交通演化分叉点", transform=a.transAxes, va="top", fontsize=7.4)
    c.text(.086, .94, "共同历史", transform=c.transAxes, ha="center", va="top", fontsize=6.6)
    j.save(fig, "fig4_3_divergent_future_causal_test")


def convergence(j):
    fig, axes = grid(2, 2, 12.2)
    histories = []
    for key in SEEDS:
        curve, panel, dev = (pd.read_csv(DATA/f"{name}_{key}.csv") for name in ("curve", "panel", "dev"))
        histories.append([curve.set_index("steps").reward, panel.groupby("steps").reward.mean(),
                          dev.groupby("steps").reward.mean(), dev.groupby("steps").mean_speed.mean()])
    labels = ["(a) 分层均衡训练回报", "(b) 固定训练场景回报",
              "(c) 开发集平均回报", "(d) 开发集平均通行车速 / m·s⁻¹"]
    for i, (ax, label) in enumerate(zip(axes.ravel(), labels)):
        title(ax, label)
        for k, color in enumerate((TEAL, BLUE, RED)):
            s_val = histories[k][i]
            ax.plot(s_val.index/1000, s_val, color=color, marker="os^"[k], ms=3.5,
                    lw=2.1, label=f"独立训练 {k+1}")
        ax.set(xlabel="训练步数 / 千步", xlim=(-1, 67), xticks=[0, 16, 32, 48, 64])
        ax.yaxis.set_major_locator(MaxNLocator(5))
    legend(fig, axes[0, 0].lines)
    j.save(fig, "fig4_4_ppo_training_convergence")


def pareto(j, data):
    fig, axes = grid(1, 2, 8.7)
    points = pd.read_csv(DATA/"grid.csv")
    for i, (ax, suite) in enumerate(zip(axes, SUITES)):
        title(ax, f"({'ab'[i]}) "+NAMES[i])
        pts = points[points.suite == suite].groupby("grid")[["jerk_rms", "mean_speed"]].mean()
        pts = pts.sort_values(["jerk_rms", "mean_speed"], ascending=[True, False])
        efficient = pts[pts.mean_speed > pts.mean_speed.cummax().shift(fill_value=-np.inf)]
        dots = ax.scatter(pts.jerk_rms, pts.mean_speed, s=18, c="#acbbc5", label="27 个静态候选")
        edge, = ax.plot(efficient.jerk_rms, efficient.mean_speed, lw=1.95, color=TEAL, ls="--", label="事后网格包络")
        means = data[data.suite == suite].groupby("method")[["jerk_rms", "mean_speed"]].mean()
        handles = [dots, edge]
        for k, marker in enumerate(("s", "D", "^", "o", "*")):
            x, y = means.loc[METHODS[k]]
            handles.append(ax.scatter(x, y, marker=marker, s=105 if k == 4 else 44,
                                      color=COLORS[k], edgecolors="white", lw=.65, label=LABELS[k], zorder=4+k))
        ax.set(xlabel="纵向冲击度均方根 / m·s⁻³", ylabel="平均车速 / m·s⁻¹")
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.margins(.09, .09)
    legend(fig, handles, 4)
    j.save(fig, "fig4_5_efficiency_comfort_pareto")


def boxes(ax, frame, metric, labels=SHORT):
    values = [frame[frame.method == m][metric].to_numpy() for m in METHODS]
    bp = ax.boxplot(values, tick_labels=labels, widths=.56, patch_artist=True,
                    medianprops=dict(color="#132D41", lw=1.55), flierprops=dict(marker=".", ms=2.5),
                    whiskerprops=dict(color=SLATE, lw=1.15), capprops=dict(color=SLATE, lw=1.15))
    for color, patch in zip(COLORS, bp["boxes"]):
        patch.set(facecolor=color+"55", edgecolor=color, linewidth=1.15)
    ax.tick_params(axis="x", labelsize=7.)
    ax.set_xlim(.4, 6.68)


def paired_boxes(j, data, stats):
    fig, axes = grid(2, 2, 12.)
    for i, ax in enumerate(axes.ravel()):
        suite = SUITES[i//2]
        metric = ("mean_speed", "jerk_rms")[i%2]
        label = ("标称集", "高密扰动集")[i//2]+("平均车速 / m·s⁻¹", "纵向冲击度 / m·s⁻³")[i%2]
        title(ax, f"({'abcd'[i]}) "+label)
        boxes(ax, data[data.suite == suite], metric)
        rows = stats[(stats.suite == suite) & (stats.metric == metric)]
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi+.13*(hi-lo))
        for row in rows.itertuples():
            if row.holm < .05:
                ax.text(METHODS.index(row.baseline)+1, hi, "*", ha="center", va="bottom", color=RED, fontsize=11)
    fig.supxlabel("* 与本文方法的双侧配对 Wilcoxon 检验经 Holm 校正后 p < 0.05", fontsize=8.)
    j.save(fig, "fig4_6_paired_statistical_boxplots")


def safety(j, data, causal, raw):
    fig, axes = grid(2, 2, 13.5)
    a, b, c, d = axes.ravel()
    pool = data[data.suite != "divergent"]
    for ax, metric, threshold in ((a, "min_gap", GAP), (b, "min_ttc", TTC)):
        boxes(ax, pool, metric)
        ax.axhline(threshold, ls="--", color=RED, lw=1.35)
        ax.text(.04, .03, f"硬阈值 {threshold:.1f}", transform=ax.transAxes, fontsize=7.3, color=RED)
        ax.set_ylim(bottom=0)
    b.set_yscale("log")
    b.set_ylim(1., max(80., pool.min_ttc.max()*1.1))
    b.set_yticks([1, 2, 5, 10, 20, 50])
    b.yaxis.set_major_formatter(ScalarFormatter())
    b.minorticks_off()
    title(a, "(a) 最小车体净距 / m")
    title(b, "(b) 最小碰撞时间 TTC / s")
    title(c, "(c) 本文方法走廊超车换道构成")
    title(d, "(d) 同初态三分支双向自适应收益")

    # (c) Pie chart of multi-lane overtaking frequency across nominal + shift corridors
    ours_runs = raw[(raw.suite != "divergent") & (raw.method == OURS)]
    multi_share = float((ours_runs.lane_changes >= 2).mean()*100)
    single_share = float((ours_runs.lane_changes == 1).mean()*100)
    c.grid(False)
    wedges, texts, autotexts = c.pie(
        [multi_share, single_share],
        labels=["连续跨道超车 ≥2 次", "单次换道超车"],
        colors=[TEAL, BLUE],
        explode=(.04, 0.),
        autopct="%1.1f%%",
        startangle=130,
        pctdistance=.62,
        labeldistance=1.10,
        wedgeprops=dict(edgecolor="white", linewidth=1.45),
        textprops=dict(fontsize=7.5, color="#1c3446"),
    )
    for t in autotexts:
        t.set_color("white")
        t.set_fontsize(7.5)
    c.set_aspect("equal")

    # (d) Horizontal stem-lollipop comparison (replaces bar chart!)
    d.grid(axis="x", lw=.48, color="#dfe5e8")
    d.grid(axis="y", visible=False)
    y = np.arange(3)
    specs = [(FROZEN, "mean_speed", 1, "较初态冻结提速", BLUE, -.16, "o"),
             (F, "accel_rms", -1, "较静态最优降加速均方根", AMBER, .16, "D")]
    for base_m, metric, sign, label, color, offset, mk in specs:
        sub = causal[(causal.baseline == base_m) & (causal.metric == metric)].set_index("branch").loc[list(BRANCHES)]
        gains = (sign*100*sub["mean"]/sub.comparator).to_numpy()
        for idx, g_val in enumerate(gains):
            d.plot([0., g_val], [idx+offset, idx+offset], color=color, lw=2.45, zorder=2)
        d.scatter(gains, y+offset, color=color, marker=mk, s=42, zorder=3, label=label)
    d.set_yticks(y, ["畅通释放", "瓶颈缓行", "激进窗口"])
    d.set_xlabel("相对改善率 / %")
    d.axvline(0, lw=.9, color=SLATE)
    d.set_xlim(0, 24.5)
    d.set_ylim(-.55, 2.75)
    d.legend(loc="upper right", ncols=1, fontsize=7.1)
    j.save(fig, "fig4_7_safety_margins_and_multilane_quality")


def main():
    j = Journal(4)
    raw = pd.read_csv(DATA/"metrics.csv")
    data = raw.groupby(["suite", "regime", "key", "method"], as_index=False)[METRICS].mean()
    stats, causal = tables(j, raw, data)
    architecture(j)
    trajectories(j, raw)
    divergent(j, raw)
    convergence(j)
    pareto(j, data)
    paired_boxes(j, data, stats)
    safety(j, data, causal, raw)
    j.publish()


if __name__ == "__main__":
    main()
