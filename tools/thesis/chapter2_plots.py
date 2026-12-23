"""Chapter 2 figure panels for the joint estimator. The source drives all plotted values."""
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import numpy as np


BLUE, RED, GREEN, VIOLET, INK = "#21598b", "#b34521", "#157568", "#735c90", "#172633"
LAWS = (("idm", "IDM", BLUE, "o"), ("linear", "线性跟驰", RED, "s"))
STYLES = (("short", "短时距型", RED), ("middle", "中时距型", GREEN), ("long", "长时距型", VIOLET))
STYLE = {"font.family": ["Times New Roman", "SimSun"], "axes.linewidth": .7, "font.size": 9.5,
         "xtick.direction": "in", "ytick.direction": "in", "xtick.major.pad": 4, "ytick.major.pad": 4,
         "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK,
         "xtick.color": INK, "ytick.color": INK, "axes.labelpad": 2.5,
         "legend.frameon": False, "legend.fontsize": 9.1, "svg.fonttype": "path"}


def panels(height, top=.83, left=.095, right=.977, bottom=.28, gap=.34):
    fig, axes = plt.subplots(1, 2, figsize=(6.,height))
    fig.subplots_adjust(top=top, left=left, right=right, bottom=bottom, wspace=gap)
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y", linewidth=.5, color="#d9e0e6")
        ax.spines[["top", "right"]].set_visible(False)
    return fig, axes[0], axes[1]


def save(fig, out, index, captions):
    for ax, text, letter in zip(fig.axes, captions, "ab", strict=True):
        box = ax.get_position()
        fig.text((box.x0+box.x1)/2, .048, f"（{letter}）{text}", ha="center", va="center", fontsize=9.8)
    fig.savefig(out/f"fig{index}.png", dpi=520)
    fig.savefig(out/f"fig{index}.svg")
    plt.close(fig)


def line(ax, x, y, label, color, mark, ls="-"):
    ax.plot(x, y, label=label, color=color, marker=mark, ms=3.7, lw=1.44,
            mfc="white", mew=.93, ls=ls)


def legend(ax, n=2, y=1.):
    ax.legend(loc="lower center", bbox_to_anchor=(.5,y), ncol=n, handlelength=1.55,
              handletextpad=.38, columnspacing=.9, borderaxespad=0)


def marked_bars(ax, x, values, index, color, name, digits=1, above=.04):
    rects = ax.bar(x+(2*index-1)*.196, values, .35, facecolor="white" if index else color,
                   edgecolor=color, hatch="///" if index else None, linewidth=.8, label=name)
    for rect, v in zip(rects,values,strict=True):
        ax.text(rect.get_x()+rect.get_width()/2, v+above, f"{v:.{digits}f}",
                ha="center", va="bottom", fontsize=9)


@mpl.rc_context(STYLE)
def plot_example(first, online, out):
    fig, a, b = panels(2.20, bottom=.32, top=.79, gap=.405, left=.11)
    x = np.arange(len(first))
    for ax in (a,b):
        ax.set(xticks=x, xticklabels=[f"{v:.2f}" for v in first.headway],
               xlim=(-.6,5.6), xlabel="期望跟车时距 / s")
        ax.tick_params(axis="x",labelsize=8.6)
    line(a,x,first.estimate,"计算值",BLUE,"o")
    a.axhline(first.observation.iloc[0], color=RED, ls="--", lw=1.25, label="实测值")
    a.set_ylabel("加速度 / (m/s²)")
    a.margins(y=.1)
    for j,(column,color,name) in enumerate((("prior",GREEN,"先验"),("posterior",BLUE,"后验"))):
        b.bar(x+(.19 if j else -.19), first[column]*100, .34, label=name, edgecolor=color,
              lw=.85, facecolor="white" if j == 0 else color, hatch="///" if j == 0 else None)
    b.set_ylabel("概率 / %")
    for ax in (a,b):
        legend(ax)
    save(fig, out, 7, ("模型加速度与实测值","观测前后的时距概率"))

    fig, a, b = panels(2.68, left=.096, right=.971, top=.836, gap=.335)
    for ax in (a,b):
        ax.set(xticks=range(6), xlim=(-.25,5.25), xlabel="观测时长 / s")
    line(a,online.t,online.speed,"后车速度",BLUE,"o")
    a.set_ylabel("后车速度 / (m/s)")
    bottom = np.zeros(len(online))
    for col, name, color in STYLES:
        b.bar(online.t, online[col]*100, .36, bottom=bottom, facecolor=color, label=name,
              edgecolor="white", linewidth=.25)
        bottom += online[col].to_numpy()*100
    b.set(ylim=(0,100), yticks=range(0,101,20), ylabel="风格概率 / %")
    fig.legend(*b.get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.5,1.015),
               ncol=3,handlelength=1.6,handletextpad=.5)
    save(fig, out, 8, ("后车速度的变化","三类跟驰风格的概率"))


@mpl.rc_context(STYLE)
def plot_calibration(summary, bins, out):
    fig, a, b = panels(2.65, top=.82, bottom=.28, left=.094, gap=.37)
    a.plot([40,100],[40,100],ls=":",lw=1.15,color=INK)
    for key, title, color, mark in LAWS:
        rows = bins[bins.law == key].sort_values("confidence")
        line(a,rows.confidence*100,rows.accuracy*100,title,color,mark,"-" if key=="idm" else "--")
    a.set(xlim=(37,103),ylim=(37,103),xlabel="平均预测概率 / %",ylabel="实际正确率 / %",
          xticks=[40,60,80,100],yticks=[40,60,80,100])
    for j,(key,title,color) in enumerate([("accuracy","首选正确率",BLUE),("coverage85","覆盖率",RED)]):
        marked_bars(b,np.arange(2),summary[key].to_numpy()*100,j,color,title,above=2.)
    b.set(xticks=[0,1],xticklabels=["IDM","线性跟驰"], ylim=(0,114),yticks=[0,25,50,75,100],
          ylabel="样本比例 / %",xlim=(-.59,1.59))
    legend(a)
    legend(b)
    save(fig, out, 9, ("首选类别的概率与正确率","单类辨识与多类覆盖"))


def seconds(ax):
    ax.set(xticks=np.arange(0,1.61,.4), xlim=(-.05,1.666),xlabel="预测时长 / s")
    ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))


@mpl.rc_context(STYLE)
def plot_following(show, comparison, errors, out):
    fig, a, b = panels(2.60, top=.905, bottom=.278, right=.984, left=.098, gap=.346)
    seconds(a)
    b.set(xticks=[1.2,1.4,1.6], xlim=(1.17,1.903),xlabel="预测时长 / s")
    b.spines["bottom"].set_bounds(1.17,1.603)
    vals = []
    lines = [(*x,ls) for x,ls in zip(STYLES,["--","-.",":"],strict=True)]
    lines += [("measured","实测",INK,"-"),("posterior","后验加权",BLUE,"-")]
    for key,title,color,style in lines:
        for ax,frame in ((a,show),(b,show.iloc[-3:])):
            line(ax,frame.t,frame[key],title,color,"o" if key=="measured" else None,style)
            ax.set_ylabel("纵向位移 / m")
        vals.append((show[key].iloc[-1],title,color))
    bottom,top = b.get_ylim()
    pad = (top-bottom)*.055
    b.set_ylim(bottom-pad,top+pad)
    positions = np.linspace(max(bottom,top-.76*(top-bottom)),top,len(vals))
    for (v,title,color),y in zip(sorted(vals),positions,strict=True):
        b.plot([1.606,1.653,1.667],[v,y,y],color=color,lw=.91)
        b.text(1.676,y,title,color=color,fontsize=9.2,va="center",ha="left")
    a.axvspan(1.2,1.6,color="#e2e8ee",alpha=.5)
    save(fig, out, 10, ("后车纵向预测轨迹","阴影时段局部放大"))

    fig, a, b = panels(2.61, top=.838, left=.09, bottom=.273, gap=.365)
    for ax,frame in ((a,comparison),(b,errors)):
        seconds(ax)
        if ax == a:
            line(a,frame.t,frame.measured,"实测",INK,"o")
        line(ax,frame.t,frame.prior,"先验加权",RED,"^","--")
        line(ax,frame.t,frame.posterior,"后验加权",BLUE,"s")
    a.set_ylabel("纵向位移 / m")
    b.set_ylabel("平均绝对误差 / m")
    fig.legend(*a.get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.5,1.02),ncol=3)
    save(fig, out, 11, ("跟驰片段的实测与预测位移","全部后车的位移误差"))


@mpl.rc_context(STYLE)
def plot_cutin(track, bins, delay, out):
    fig, a, b = panels(2.49, top=.835, left=.09, bottom=.29, gap=.38)
    for ax in (a,b):
        seconds(ax)
        ax.axvspan(0.,delay,color="#e2e8ee",alpha=.6)
    line(a,track.t[::2],track.measured[::2],"实测位移",INK,"o")
    line(a,track.t[::2],track.predicted[::2],"预测位移",BLUE,"s","--")
    line(b,track.t[::2],track.delta[::2],"实测值减预测值",GREEN,"o")
    a.set_ylabel("纵向位移 / m")
    b.set_ylabel("位移偏差 / m")
    legend(a)
    legend(b,1)
    save(fig, out, 12, ("切入后后车的纵向位移","各时刻的位移偏差"))

    fig, a, b = panels(2.055, top=.948, left=.108, bottom=.338, gap=.415)
    for ax,source in ((a,"cutin"),(b,"hee")):
        part = bins[bins.source==source].sort_values("group")
        if part.group.tolist() != [0,1,2]:
            raise ValueError("Incomplete cut-in gap groups")
        ax.set(xticks=range(3),xticklabels=["≤1.00","1.00～1.65",">1.65"],
               xlabel="切入时实际净时距 / s",ylabel="平均极差 / (m/s)")
        ax.tick_params(axis="x",labelsize=8.9)
        ax.bar(range(3),part["mean"],width=.52,color=[BLUE,GREEN,VIOLET])
        ymax=part["mean"].max()
        ax.set_ylim(0,ymax*1.30)
        for k,val in enumerate(part["mean"]):
            ax.text(k,val+ymax*.04, f"{val:.3f}",va="bottom",ha="center",fontsize=9.3)
    save(fig,out,13,("US-101","HEE"))
