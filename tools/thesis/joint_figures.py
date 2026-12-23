"""Reproduce the paired response, PPO training and vehicle tracking figures."""
from pathlib import Path

import numpy as np
import pandas as pd

from core.behavior import group_headways
from simulation.planning import highway as hw
from simulation.planning.calibrated import calibration
from simulation.planning.world import FIELDS
from tools.chapter3.run_experiment import cases
from tools.thesis.chapter2_plots import plt, STYLE, RED, BLUE, panels, save
from tools.thesis.joint import OUT

IMAGES = Path(__file__).resolve().parents[2]/"docs/thesis_joint/figures"


def lane_change():
    # Illustrative, selected after evaluation. No aggregate is inferred from it.
    case = next(c for c in cases(40, 2410000) if c[1] == 2430011)
    records = pd.read_csv(OUT/"game_holdout_trials.csv")
    fig, a, b = panels(2.65, top=.81, bottom=.29, gap=.39)
    for i, (method, color, label) in enumerate(((hw.THESIS_PRIOR, RED, "固定先验"),
                                              (hw.THESIS, BLUE, "在线更新"))):
        logs, events = [], []
        result, rows = hw.run(hw.warmup(*case[2:]), case[-1], method, calibration(),
                              plan_log=logs, events=events)
        truth = records[(records.seed == case[1]) & (records.method == method)].iloc[0]
        probs = group_headways(logs[0][1]).weights
        np.testing.assert_allclose(probs, [truth.p_short, truth.p_mid, truth.p_long])
        np.testing.assert_allclose([result["time"],result["aborts"]], [truth.time,truth.aborts])
        df = pd.DataFrame(rows, columns=FIELDS)
        df.to_csv(OUT/f"illustration_{method}.csv", index=False)
        pd.DataFrame(events).to_csv(OUT/f"events_{method}.csv", index=False)
        bars = a.bar(np.arange(3)+(i-.5)*.39, np.array(probs)*100, .37, label=label,
                     edgecolor=color, color=color if i else "white", hatch=None if i else "////")
        a.bar_label(bars, fmt="%.1f", fontsize=8.4, padding=2)
        b.plot(df.t, df.y, color=color, ls="--" if not i else "-", lw=1.45, label=label)
    a.set(xticks=range(3), xticklabels=("短时距","中时距","长时距"), ylabel="风格概率 / %", ylim=(0,70))
    b.set(xlim=(0,10), ylim=(1.45,5.65), yticks=[1.75,3.50,5.25],
          xlabel="时间 / s", ylabel="自车横向位置 / m")
    b.axhline(3.5, color="0.45", ls=":", lw=.8)
    b.text(.3,3.67,"车道分界线", color="0.35", fontsize=8.5)
    fig.legend(*b.get_legend_handles_labels(), ncol=2, loc="upper center", bbox_to_anchor=(.52,1.))
    save(fig, IMAGES, "3_1", ("首次决策时的风格概率", "自车换道过程"))


def training():
    from tools.thesis.transfer import policy_root
    root = policy_root()/"data"
    data = pd.concat([pd.read_csv(root/f"dev_{i}.csv").assign(learner=i) for i in range(3)])
    index = ["learner", "steps", "regime", "key"]
    if data.duplicated(index).any() or not data.groupby(index[:2]).size().eq(32).all():
        raise ValueError("Development evaluation must contain 32 scenes per checkpoint")
    curves = data.groupby(index[:2])[["reward","jerk_rms"]].mean()
    fig, a, b = panels(2.54, top=.82, bottom=.30, left=.10, right=.968, gap=.40)
    styles = [(BLUE,"-","o"), (RED,"--","s"), ("#475649",":","^")]
    for i,(color,ls,mark) in enumerate(styles):
        df = curves.loc[i]
        np.testing.assert_array_equal(df.index, np.arange(9)*8192)
        for ax, key in ((a,"reward"), (b,"jerk_rms")):
            ax.plot(df.index/10000, df[key], color=color, ls=ls, marker=mark, ms=3,
                    linewidth=1.2, mfc="white", label=f"第{i+1}次训练")
            ax.set(xticks=np.arange(0,7,2), xlabel="训练步数 / 万步")
    a.set(ylabel="平均累计奖励")
    b.set(ylabel="加加速度均方根 / (m/s³)")
    fig.legend(*a.get_legend_handles_labels(), ncol=3, loc="upper center", bbox_to_anchor=(.52,1.))
    save(fig, IMAGES, "4_1", ("累计奖励", "加速度变化"))


def carla():
    # Use the first prespecified scenario, nominal conditions, first learner.
    root = OUT/"carla/holdout"
    frame = pd.read_csv(root/"trials.csv")
    item = frame.loc[frame.folder=="2910000_nominal_online_0"].iloc[0]
    trace = pd.read_csv(next((root/item.folder).glob("*_control.csv")))
    np.testing.assert_allclose(np.sqrt(np.mean((trace.ref_y-trace.y)**2)), item.rms_y)
    fig, a, b = panels(2.65, top=.81, bottom=.29, gap=.36)
    for ax, key, title in ((a,"y","横向位置 / m"), (b,"speed","纵向车速 / (m/s)")):
        ax.plot(trace.t,trace["ref_"+key],lw=1.45,color=RED,label="控制参考值")
        ax.plot(trace.t,trace[key],color=BLUE,ls="--",lw=1.05,marker="o",mfc="white",
                ms=3,markevery=15,label="CARLA 实际值")
        ax.set(xlim=(0,trace.t.max()+.1),xticks=np.arange(0,trace.t.max(),3),
               xlabel="时间 / s",ylabel=title)
    a.set(ylim=(1.45,5.65),yticks=[1.75,3.50,5.25])
    fig.legend(*b.get_legend_handles_labels(), ncol=2, loc="upper center", bbox_to_anchor=(.52,1.))
    save(fig, IMAGES, "5_1", ("横向位置跟踪", "纵向车速跟踪"))


if __name__ == "__main__":
    IMAGES.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        lane_change()
        training()
        carla()
