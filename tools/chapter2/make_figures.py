"""Rebuild Chapter 2 from pinned US-101 archives and temporal holdout predictions."""
from pathlib import Path
import sys
import json
from math import log, sin
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from adapters.ngsim import COLUMNS, after_boundary, cut_ins, extract
from core.behavior import Belief, Following, idm, infer, credible_belief
from tools.chapter2.fetch_us101 import acquire
from tools.chapter2.run_behavior_validation import predict
from tools.journal import Journal, grid, title, paired, holm, COLORS, BLUE, SLATE, RED, TEAL, AMBER

SOURCE = ROOT/"runs/chapter2/data"
BASE = json.loads((SOURCE/"behavior.json").read_text(encoding="utf8"))
PRIOR = Belief(**{k: tuple(v) for k, v in BASE["prior"].items()})


def pie_panel(ax, values, labels, colors, explode=None):
    ax.grid(False)
    wedges, texts, autotexts = ax.pie(
        values,
        labels=labels,
        colors=colors,
        explode=explode,
        autopct="%1.1f%%",
        startangle=130,
        pctdistance=.63,
        labeldistance=1.10,
        wedgeprops=dict(edgecolor="white", linewidth=1.45),
        textprops=dict(fontsize=7.6, color="#1c3446"),
    )
    for t in autotexts:
        t.set_color("white")
        t.set_fontsize(7.5)
    ax.set_aspect("equal")
    return wedges, texts, autotexts


def distributions(j):
    end, following, events, counts = -1, [], [], []
    for period, path in acquire().items():
        raw = pd.read_csv(path, usecols=COLUMNS)
        data = after_boundary(raw, end)
        end = int(raw.Global_Time.max())
        windows = list(extract(data))
        counts.append(dict(period=period, vehicles=len({w.vehicle for w in windows}), windows=len(windows)))
        for w in windows:
            s = w.current
            following.append((s.speed, s.gap, s.gap/s.speed if s.speed > 0 else np.nan))
        events.extend((w.current.speed-w.target_speed)/1.6 for w in cut_ins(data))
    j.table("table2_1_splits", pd.DataFrame(counts))
    df = pd.DataFrame(following, columns=["speed", "net_gap", "net_time"])
    df["deceleration"] = pd.Series(events)
    j.table("table2_1_distribution", df.describe(percentiles=[.05, .5, .95, .99]).T.reset_index())

    fig, axes = grid(2, 2, 11.2)
    a, b, c, d = axes.flat

    # (a) Empirical net time-headway density + cumulative distribution
    th = df["net_time"].dropna()
    lo_t, hi_t = float(th.quantile(.002)), float(min(5.2, th.quantile(.99)))
    th_clip = th[(th >= lo_t) & (th <= hi_t)]
    bins_t = np.linspace(lo_t, hi_t, 36)
    hist_t, edges_t = np.histogram(th_clip, bins=bins_t, density=True)
    centers_t = .5*(edges_t[:-1] + edges_t[1:])
    scale_t = 82./max(hist_t.max(), 1e-6)
    a.fill_between(centers_t, 0, hist_t*scale_t, color=TEAL, alpha=.20, label="相对密度包络")
    a.plot(centers_t, hist_t*scale_t, color=TEAL, lw=1.7, alpha=.75)
    xs_t = np.sort(th)
    a.plot(xs_t, 100*np.arange(1, len(xs_t)+1)/len(xs_t), color=BLUE, lw=2.3, label="累计频率")
    for h_anchor in PRIOR.headways:
        a.axvline(h_anchor, color=SLATE, ls="--", lw=1.0, alpha=.7)
    a.set(xlim=(lo_t, hi_t), ylim=(0, 104), xlabel="实测跟驰净时距 / s", ylabel="累计频率 / %")
    a.legend(loc="lower right", fontsize=7.2)
    title(a, "(a) 实测跟驰净时距分布")

    # (b) Empirical cut-in deceleration density + cumulative distribution
    dec = df["deceleration"].dropna()
    lo_d, hi_d = float(dec.quantile(.005)), float(dec.quantile(.995))
    dec_clip = dec[(dec >= lo_d) & (dec <= hi_d)]
    bins_d = np.linspace(lo_d, hi_d, 26)
    hist_d, edges_d = np.histogram(dec_clip, bins=bins_d, density=True)
    centers_d = .5*(edges_d[:-1] + edges_d[1:])
    scale_d = 82./max(hist_d.max(), 1e-6)
    b.fill_between(centers_d, 0, hist_d*scale_d, color=AMBER, alpha=.22, label="相对密度包络")
    b.plot(centers_d, hist_d*scale_d, color=AMBER, lw=1.7, alpha=.8)
    xs_d = np.sort(dec)
    b.plot(xs_d, 100*np.arange(1, len(xs_d)+1)/len(xs_d), color=RED, lw=2.3, label="累计频率")
    b.axvline(0., color=SLATE, ls="--", lw=1.0, alpha=.75)
    b.set(xlim=(lo_d, hi_d), ylim=(0, 104), xlabel="切入后车减速度 / m·s⁻²", ylabel="累计频率 / %")
    b.legend(loc="lower right", fontsize=7.2)
    title(b, "(b) 实测切入减速度分布")

    # (c) Pie chart: calibrated driving-style prior composition on US-101
    style_shares = [w*100 for w in PRIOR.weights]
    pie_panel(c, style_shares, ["激进型 0.7 s", "常规型 1.3 s", "谨慎型 2.0 s"],
              [RED, BLUE, TEAL], explode=(.03, 0., 0.))
    title(c, "(c) 跟驰驾驶风格先验占比")

    # (d) Pie chart: real US-101 cut-in rear-vehicle response categories
    cat_shares = [
        float((dec > .3).mean()*100),
        float(((dec >= -.2) & (dec <= .3)).mean()*100),
        float((dec < -.2).mean()*100),
    ]
    pie_panel(d, cat_shares, ["减速礼让", "平稳微调", "维持或加速"],
              [TEAL, BLUE, AMBER], explode=(.03, 0., 0.))
    title(d, "(d) 真实切入后车响应占比")

    fig.suptitle(f"US-101 实测轨迹统计与行为构成  ·  跟驰车辆 {sum(x['vehicles'] for x in counts):,} 辆", fontsize=9.6)
    j.save(fig, "fig2_1_ngsim_distributions")


def convergence(j):
    fig, axes = grid(3, 2, 14.6)
    rows = []
    names = ["激进型驾驶员", "常规型驾驶员", "谨慎型驾驶员", "自由流弱激励"]
    short_names = ["激进型", "常规型", "谨慎型", "弱激励"]
    for i, (h, name, sname) in enumerate(zip([.7, 1.3, 2., 1.3], names, short_names)):
        history = []
        for k in range(25):
            b = infer(history[-10:], PRIOR, BASE["sigma"])
            rows.append(dict(style=sname, t=k*.5, mean=b.mean, entropy=-sum(p*log(p) for p in b.weights)/log(3),
                             short=b.weights[0], medium=b.weights[1], long=b.weights[2]))
            state = Following(21., 30., 110.) if i == 3 else Following(21., 21.+1.4*sin(k*.7), 32.+6*sin(k*.5))
            history.append((state, idm(state, h)))
        d = pd.DataFrame(rows[-25:])
        ax = axes.flat[i]
        for key, label, c in zip(("short", "medium", "long"), ("0.7 s 假设", "1.3 s 假设", "2.0 s 假设"), (RED, BLUE, TEAL)):
            ax.plot(d.t, d[key], label=label, color=c, lw=2.2)
        title(ax, f"({chr(97+i)}) {name}")
        ax.set(ylim=(-.04, 1.05), ylabel="后验概率", xlabel="观测时间 / s")
        for panel, key in zip(axes[-1], ("mean", "entropy")):
            panel.plot(d.t, d[key], color=COLORS[i], label=sname, ls="--" if i == 3 else "-", lw=2.2)
    axes[0, 0].legend(loc="center right")
    for ax, label in zip(axes[-1], ["(e) 后验时距均值 / s", "(f) 归一化后验信息熵"]):
        ax.set_xlabel("观测时间 / s")
        title(ax, label)
    axes[-1, 1].legend(loc="center right", ncol=2)
    pd.DataFrame(rows).to_csv(j.data/"convergence.csv", index=False)
    j.save(fig, "fig2_2_online_bayesian_convergence")


def synthetic():
    """Unseen continuous T, varying IDM free speed and a moving lead. Euler at 50 ms."""
    rng = np.random.default_rng(2620)
    for _ in range(600):
        h, free = rng.uniform(.65, 2.25), rng.uniform(28., 34.)
        v, gap, phase = rng.uniform(19, 26), rng.uniform(20, 46), rng.uniform(0, 6)
        history = []
        for i in range(192):
            lead = 23.+2.*sin(phase+.04*min(i, 160))
            s = Following(v, lead, gap)
            if i == 160:
                current = s
            if i < 160 and i%10 == 0:
                start = s
            desired = 2+max(0., v*h+v*(v-lead)/(2*np.sqrt(3.)))
            a = max(-5., 1.5*(1-(v/free)**4-(desired/gap)**2))
            gap += (lead-v)*.05-.5*a*.05**2
            v += a*.05
            if i < 160 and i%10 == 9:
                history.append((start, (v-start.speed)/.5, rng.normal()))
        yield h, current, v, history


def recovery(j):
    samples = list(synthetic())
    result, rec = [], []
    for noise in (.25, .5, .75, 1., 1.5):
        for duration in (1, 2, 3, 5, 8):
            stats = []
            for h, state, target, hist in samples:
                b = infer([(s, a+noise*z) for s, a, z in hist[-2*duration:]], PRIOR, BASE["sigma"])
                label = min(b.headways, key=lambda t: abs(t-h))
                brier = sum((p-int(t == label))**2 for t, p in b.items())
                covered = label in credible_belief(b).headways
                stats.append((abs(h-b.mean), brier, covered))
                if duration == 3 and noise == .75:
                    pred = sum(p*predict(state, t) for t, p in b.items())
                    rec.append(dict(truth=h, estimate=b.mean, confidence=max(b.weights),
                                    error=abs(pred-target), covered=covered,
                                    headway_err=abs(h-b.mean), prior_err=abs(h-PRIOR.mean)))
            mae, score, rate = np.mean(stats, axis=0)
            result.append(dict(noise=noise, window=duration, mae=mae, brier=score, coverage=rate))
    df = pd.DataFrame(result)
    j.table("table2_3_sensitivity", df)
    fig, axes = grid(1, 2, 6.4)
    for ax, key, name in zip(axes, ["mae", "brier"], ["(a) 时距估计绝对误差 / s", "(b) 多类别概率 Brier 评分"]):
        for noise, d in df.groupby("noise"):
            ax.plot(d.window, d[key], marker="o", ms=4.2, lw=2.15, label=f"{noise:g}")
        ax.set(xticks=[1, 2, 3, 5, 8], xlabel="观测窗口长度 / s")
        title(ax, name)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=5,
               title="加速度测量噪声标准差 / m·s⁻²")
    j.save(fig, "fig2_3_window_noise_sensitivity")

    d = pd.DataFrame(rec)
    d.to_csv(j.data/"recovery.csv", index=False)
    tiers = ["≤0.60", "0.60–0.80", "0.80–0.95", ">0.95"]
    group = pd.cut(d.confidence, [0, .6, .8, .95, 1.], labels=tiers)
    stats = d.groupby(group, observed=True).agg(n=("truth", "size"), mae=("error", "mean"),
                                                coverage=("covered", "mean")).reset_index()
    j.table("table2_5_recovery", stats)

    fig, axes = grid(2, 2, 11.2)
    a, b, c, e = axes.flat

    # (a) Continuous latent headway scatter + binned median & interquartile band
    a.scatter(d.truth, d.estimate, s=8, alpha=.28, color=BLUE, edgecolors="none")
    bins = np.linspace(.65, 2.25, 9)
    q_mid, q_lo, q_hi, centers = [], [], [], []
    for left, right in zip(bins[:-1], bins[1:]):
        sub = d[(d.truth >= left) & (d.truth < right)].estimate
        if len(sub):
            centers.append(.5*(left+right))
            q_lo.append(sub.quantile(.25))
            q_mid.append(sub.median())
            q_hi.append(sub.quantile(.75))
    a.fill_between(centers, q_lo, q_hi, color=TEAL, alpha=.22, label="四分位区间")
    a.plot(centers, q_mid, color=TEAL, lw=2.35, label="分箱中位数")
    a.plot([.65, 2.25], [.65, 2.25], "--", color=SLATE, lw=1.35, label="理想等值线")
    a.set(xlabel="真实潜在时距 / s", ylabel="在线估计时距 / s", xlim=(.62, 2.28), ylim=(.62, 2.15))
    a.legend(loc="upper left", fontsize=7.0)
    title(a, "(a) 连续潜在时距在线恢复")

    # (b) Pie chart of online estimation posterior confidence tiers
    pie_panel(b, stats.n.to_numpy(), ["低置信 ≤0.60", "中等 0.60–0.80", "较高 0.80–0.95", "高置信 >0.95"],
              [SLATE, AMBER, BLUE, TEAL], explode=(0., 0., 0., .04))
    title(b, "(b) 后验置信度分层样本占比")

    # (c) Dual-curve confidence vs velocity MAE & credible-set coverage (replaces bar chart!)
    x = np.arange(len(tiers))
    l1, = c.plot(x, stats.mae, "o-", color=TEAL, lw=2.3, ms=5.2, label="车速预测 MAE")
    c.set(xticks=x, xticklabels=tiers, xlabel="最大后验概率区间", ylabel="车速预测 MAE / m·s⁻¹",
          ylim=(.18, .49))
    twin = c.twinx()
    twin.spines["right"].set_visible(True)
    twin.spines["right"].set_linewidth(.78)
    l2, = twin.plot(x, stats.coverage*100, "s--", color=AMBER, lw=2.1, ms=4.8, label="可信集覆盖率")
    twin.set(ylabel="经验覆盖率 / %", ylim=(65, 102))
    c.legend(handles=[l1, l2], loc="upper right", fontsize=7.1)
    title(c, "(c) 分层预测误差与覆盖率变化")

    # (d) Empirical CDF of headway estimation error: online posterior vs static prior
    for arr, label, col, ls, lw in [
        (d.prior_err.to_numpy(), "静态先验均值", SLATE, "--", 2.0),
        (np.abs(d.truth.to_numpy()-1.3), "固定标准时距", AMBER, ":", 2.0),
        (d.headway_err.to_numpy(), "本文方法", TEAL, "-", 2.4),
    ]:
        xs = np.sort(arr)
        e.plot(xs, 100*np.arange(1, len(xs)+1)/len(xs), color=col, ls=ls, lw=lw, label=label)
    e.set(xlim=(0, .95), ylim=(0, 103), xlabel="时距估计绝对误差 / s", ylabel="累计样本比例 / %")
    e.legend(loc="lower right", fontsize=7.2)
    title(e, "(d) 连续时距恢复误差累计分布")

    j.save(fig, "fig2_5_cross_model_recovery")


def holdout(j):
    fig, axes = grid(2, 2, 11.2)
    a, b, c, e = axes.flat
    stats, tests = [], []

    # Follow holdout
    df_f = pd.read_csv(SOURCE/"holdout.csv")
    f_keys = ["cv", "fixed", "prior", "posterior"]
    f_names = ["匀速外推", "固定时距", "静态先验", "本文方法"]
    f_err = df_f[f_keys].sub(df_f.observed, axis=0)
    f_veh = f_err.abs().groupby(df_f.vehicle).mean()
    f_mae, f_rmse = f_veh.mean(), np.sqrt(f_err.pow(2).mean())
    for key in f_keys:
        stats.append(dict(task="跟驰", model=key, n=len(f_veh), windows=len(df_f), mae=f_mae[key], rmse=f_rmse[key]))

    # (a) Vehicle-level follow MAE empirical CDF curves (replaces bar chart!)
    for key, label, col, ls, lw in zip(
        f_keys, f_names, [SLATE, AMBER, BLUE, TEAL], [":", "-.", "--", "-"], [1.95, 1.95, 2.05, 2.45]
    ):
        xs = np.sort(f_veh[key].to_numpy())
        a.plot(xs, 100*np.arange(1, len(xs)+1)/len(xs), color=col, ls=ls, lw=lw, label=label)
    a.set(xlim=(0, 2.1), ylim=(0, 103), xlabel="单车平均车速预测误差 / m·s⁻¹", ylabel="累计车辆比例 / %")
    a.legend(loc="lower right", fontsize=7.2)
    title(a, f"(a) 留出集跟驰误差累计分布  ·  {len(f_veh):,} 辆")

    # (b) Pie chart: share of held-out US-101 vehicles where each method achieves lowest MAE
    winners = f_veh.idxmin(axis=1).value_counts()
    win_shares = [float(winners.get(k, 0)) for k in ["posterior", "cv", "prior", "fixed"]]
    pie_panel(b, win_shares, ["本文方法", "匀速外推", "静态先验", "固定时距"],
              [TEAL, SLATE, BLUE, AMBER], explode=(.045, 0., 0., 0.))
    title(b, "(b) 留出集最优跟驰预测车辆占比")

    # Cut-in holdout
    df_c = pd.read_csv(SOURCE/"cutin_replay.csv")
    c_keys = ["cv", "ridge", "prior", "continuous"]
    c_err = df_c[c_keys].sub(df_c.observed, axis=0)
    c_veh = c_err.abs().groupby(df_c.vehicle).mean()
    c_mae, c_rmse = c_veh.mean(), np.sqrt(c_err.pow(2).mean())
    for key in c_keys:
        stats.append(dict(task="切入", model=key, n=len(c_veh), windows=len(df_c), mae=c_mae[key], rmse=c_rmse[key]))

    # (c) Connected dumbbell MAE-RMSE comparison across cut-in models (replaces bar chart!)
    show_keys = ["fixed_game", "cv", "ridge", "prior", "continuous"]
    show_names = ["离散博弈", "匀速外推", "岭回归", "静态先验", "本文方法"]
    c_all_err = df_c[show_keys].sub(df_c.observed, axis=0)
    c_all_mae = c_all_err.abs().groupby(df_c.vehicle).mean().mean()
    c_all_rmse = np.sqrt(c_all_err.pow(2).mean())
    y = np.arange(len(show_keys))
    for idx, k in enumerate(show_keys):
        col = TEAL if k == "continuous" else SLATE
        c.plot([c_all_mae[k], c_all_rmse[k]], [idx, idx], color=col, lw=2.35 if k == "continuous" else 1.85, zorder=2)
    c.scatter(c_all_mae.to_numpy(), y, color=TEAL, s=34, zorder=3, label="车均 MAE")
    c.scatter(c_all_rmse.to_numpy(), y, color=BLUE, marker="D", s=28, zorder=3, label="窗口 RMSE")
    c.set(yticks=y, yticklabels=show_names, xlabel="切入速度预测误差 / m·s⁻¹", xlim=(.45, 1.48), ylim=(-.55, 4.55))
    c.legend(loc="upper right", fontsize=7.2)
    title(c, f"(c) 留出集切入误差对比  ·  {len(c_veh):,} 辆")

    # (d) Combined paired 95% CI forest plot for both follow & cut-in tasks
    forest_labels, row_idx = [], 0
    for task, veh, keys, names, col in [
        ("跟驰", f_veh, f_keys, ["匀速", "固定", "先验", "本文"], TEAL),
        ("切入", c_veh, c_keys, ["匀速", "岭回归", "先验", "本文"], BLUE),
    ]:
        for k, key in enumerate(keys[:-1]):
            t = paired(veh[keys[-1]]-veh[key])
            tests.append(dict(task=task, reference=keys[-1], baseline=key, **t))
            e.plot([t["low"], t["high"]], [row_idx, row_idx], color=col, lw=2.35)
            e.plot(t["mean"], row_idx, "o", color=col, ms=4.8)
            forest_labels.append(f"{task}较{names[k]}")
            row_idx += 1
    e.axvline(0, ls="--", color=RED, lw=1.1)
    e.set(yticks=range(len(forest_labels)), yticklabels=forest_labels,
          ylim=(-.6, len(forest_labels)-.4), xlabel="本文方法减基线配对 MAE 差 / m·s⁻¹")
    title(e, "(d) 配对误差差值与 95% 置信区间")

    j.table("table2_4_holdout", pd.DataFrame(stats))
    j.table("table2_4_paired", holm(tests))
    j.save(fig, "fig2_4_ngsim_holdout_validation")


if __name__ == "__main__":
    journal = Journal(2)
    distributions(journal)
    convergence(journal)
    recovery(journal)
    holdout(journal)
    journal.publish()
