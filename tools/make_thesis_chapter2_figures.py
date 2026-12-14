"""Generate reproducible, thesis-ready data and figures for Chapter 2."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from core import (
    FsmConfig,
    GameConfig,
    LaneChangeFsm,
    LaneSnapshot,
    Maneuver,
    SceneSnapshot,
    StackelbergLaneChange,
    VehicleState,
)
from core.dynamics import propagate, ttc
from core.safety import rear_safe_distance
from simulation.scenarios import validation_scenarios


BLUE = "#2F6B9A"
GREEN = "#3B8C6E"
ORANGE = "#D9822B"
RED = "#C84C4C"
PURPLE = "#756BB1"
GRAY = "#667085"
LIGHT = "#F5F7FA"
INK = "#1F2937"


def configure_fonts() -> None:
    candidates = [
        Path(r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\simsun.ttc"),
        Path(r"C:\Windows\Fonts\simhei.ttf"),
    ]
    font_path = next((path for path in candidates if path.exists()), None)
    if font_path:
        mpl.font_manager.fontManager.addfont(str(font_path))
        mpl.rcParams["font.family"] = mpl.font_manager.FontProperties(
            fname=str(font_path)
        ).get_name()
    mpl.rcParams.update(
        {
            "font.size": 12,
            "axes.titlesize": 16,
            "axes.labelsize": 13,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 10.5,
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_figure(fig: plt.Figure, figure_dir: Path, stem: str) -> None:
    figure_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "svg", "pdf"):
        fig.savefig(
            figure_dir / f"{stem}.{suffix}",
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def add_box(axis, xy, size, title, text, color) -> None:
    x, y = xy
    width, height = size
    axis.add_patch(
        FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.03,rounding_size=0.05",
            facecolor=color + "16",
            edgecolor=color,
            linewidth=1.8,
        )
    )
    axis.text(x + 0.08 * width, y + 0.72 * height, title, weight="bold", fontsize=13.5, color=INK)
    axis.text(x + 0.08 * width, y + 0.36 * height, text, fontsize=11.3, color=INK, linespacing=1.4)


def add_arrow(axis, start, end, color=GRAY, rad=0.0) -> None:
    axis.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=16,
            linewidth=1.7,
            color=color,
            connectionstyle=f"arc3,rad={rad}",
            shrinkA=3,
            shrinkB=3,
        )
    )


def write_reference_tables(data_dir: Path, game_cfg: GameConfig, fsm_cfg: FsmConfig) -> None:
    parameter_rows = []
    for group, config in (("博弈模型", game_cfg), ("执行状态机", fsm_cfg)):
        for key, value in asdict(config).items():
            parameter_rows.append({"参数组": group, "参数名": key, "取值": value})
    write_csv(data_dir / "02_模型参数表.csv", parameter_rows)
    write_csv(
        data_dir / "01_符号与变量表.csv",
        [
            {"符号": "s_i, v_i, a_i", "含义": "车辆 i 的纵向位置、速度和加速度", "单位": "m, m/s, m/s²"},
            {"符号": "m", "含义": "自车横向机动：左换道、保持、右换道", "单位": "—"},
            {"符号": "a_E", "含义": "自车候选纵向加速度", "单位": "m/s²"},
            {"符号": "a_R*", "含义": "目标车道后车的最优纵向响应", "单位": "m/s²"},
            {"符号": "g_f, g_r", "含义": "前向、后向车辆净间距", "单位": "m"},
            {"符号": "d_RSS", "含义": "RSS 风格纵向安全距离", "单位": "m"},
            {"符号": "T_p, Δt", "含义": "预测时域与离散步长", "单位": "s"},
            {"符号": "J_R, J_E", "含义": "后车效用代价与自车综合代价", "单位": "—"},
        ],
    )


def method_flow(figure_dir: Path) -> None:
    fig, axis = plt.subplots(figsize=(14.5, 7.4))
    axis.set_xlim(0, 14.5)
    axis.set_ylim(0, 7.4)
    axis.axis("off")
    axis.set_title("基于有限时域预测的主从博弈换道决策链路", fontsize=20, weight="bold", pad=16)
    boxes = [
        ((0.4, 4.55), "场景快照", "自车状态\n各车道最近前后车", BLUE),
        ((3.25, 4.55), "候选动作", "左换道 / 保持 / 右换道\n离散纵向加速度", BLUE),
        ((6.1, 4.55), "后车最优响应", "对每个换道候选\n求目标后车纵向响应", ORANGE),
        ((8.95, 4.55), "4 s 时域预测", "恒加速度传播\n间距、速度、TTC", PURPLE),
        ((11.8, 4.55), "安全与代价", "RSS 距离硬约束\n安全 / 效率 / 舒适代价", RED),
        ((8.95, 1.35), "均衡动作选择", "安全候选中总代价最小\n输出置信度与收益", GREEN),
        ((6.1, 1.35), "换道状态机", "准备—执行—冷却\n持续危险则中止", GREEN),
        ((3.25, 1.35), "规划接口", "换道方向 + 目标加速度\n交给路径 / 速度规划器", BLUE),
    ]
    for xy, title, body, color in boxes:
        add_box(axis, xy, (2.25, 1.55), title, body, color)
    for start, end in [
        ((2.65, 5.32), (3.25, 5.32)), ((5.5, 5.32), (6.1, 5.32)),
        ((8.35, 5.32), (8.95, 5.32)), ((11.2, 5.32), (11.8, 5.32)),
        ((12.92, 4.55), (10.08, 2.9)), ((8.95, 2.12), (8.35, 2.12)),
        ((6.1, 2.12), (5.5, 2.12)),
    ]:
        add_arrow(axis, start, end)
    axis.add_patch(Rectangle((0.55, 0.25), 13.4, 0.62, facecolor=LIGHT, edgecolor="#CBD5E1"))
    axis.text(
        7.25,
        0.56,
        "模型边界：博弈内部预测纵向运动；二维五次多项式横向路径属于执行规划层，不参与当前博弈代价。",
        ha="center", va="center", fontsize=12, color=RED, weight="bold",
    )
    save_figure(fig, figure_dir, "01_主从博弈换道逻辑链路")


def interaction_scene(figure_dir: Path) -> None:
    fig, axis = plt.subplots(figsize=(13.5, 6.8))
    axis.set_xlim(0, 120)
    axis.set_ylim(-0.5, 8.6)
    axis.axis("off")
    for lane in range(3):
        axis.add_patch(Rectangle((0, lane * 2.5), 120, 2.5, color="#56616C"))
    for y in (2.5, 5.0):
        axis.plot([0, 120], [y, y], color="white", linewidth=1.8, linestyle=(0, (8, 8)))
    axis.plot([0, 120], [0, 0], color="white", linewidth=2.2)
    axis.plot([0, 120], [7.5, 7.5], color="white", linewidth=2.2)

    def car(x, y, color, label):
        axis.add_patch(FancyBboxPatch((x, y), 10, 1.15, boxstyle="round,pad=0.02,rounding_size=0.25", facecolor=color, edgecolor="white", linewidth=1.6))
        axis.text(x + 5, y + 0.58, label, ha="center", va="center", color="white", weight="bold")

    car(48, 3.15, BLUE, "自车 E")
    car(78, 3.15, GRAY, "当前前车 C")
    car(23, 5.65, ORANGE, "目标后车 R")
    car(92, 5.65, GRAY, "目标前车 F")
    axis.annotate("行驶方向", xy=(116, 8.12), xytext=(94, 8.12), arrowprops=dict(arrowstyle="-|>", lw=2), fontsize=12)
    axis.annotate("候选换道行为", xy=(69, 5.55), xytext=(56, 4.45), arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=2.5), color=GREEN, fontsize=12, weight="bold")
    axis.annotate("后向净间距 $g_r$", xy=(47, 6.2), xytext=(34, 7.05), arrowprops=dict(arrowstyle="<->", lw=1.5, color="white"), color="white", fontsize=11)
    axis.annotate("前向净间距 $g_f$", xy=(77, 3.7), xytext=(64, 2.05), arrowprops=dict(arrowstyle="<->", lw=1.5, color="white"), color="white", fontsize=11)
    axis.text(3, 6.25, "目标车道", color="white", fontsize=13, weight="bold")
    axis.text(3, 3.75, "当前车道", color="white", fontsize=13, weight="bold")
    axis.text(3, 1.25, "右侧车道", color="white", fontsize=13, weight="bold")
    axis.set_title("换道交互场景、车辆角色与关键间距", fontsize=19, weight="bold", pad=14)
    save_figure(fig, figure_dir, "02_换道交互场景与变量")


def prediction_data(solver: StackelbergLaneChange, data_dir: Path, figure_dir: Path) -> None:
    cfg = solver.config
    ego = VehicleState(100.0, 25.0, vehicle_id="ego")
    scene = SceneSnapshot(
        ego=ego,
        left=LaneSnapshot(True, rear=VehicleState(60.0, 28.0, vehicle_id="rear")),
        current=LaneSnapshot(True, front=VehicleState(125.0, 18.0, vehicle_id="front")),
        right=LaneSnapshot.unavailable(),
    )
    candidates = solver.solve(scene).candidates[Maneuver.LEFT]
    steps = max(1, round(cfg.horizon / cfg.dt))
    rows: list[dict] = []
    for candidate in candidates:
        ego_s, ego_v = ego.s, ego.speed
        rear_s, rear_v = scene.left.rear.s, scene.left.rear.speed
        for step in range(steps + 1):
            rows.append(
                {
                    "ego_accel": candidate.ego_accel,
                    "follower_accel": candidate.follower_accel,
                    "time": step * cfg.dt,
                    "ego_s": ego_s,
                    "ego_speed": ego_v,
                    "rear_s": rear_s,
                    "rear_speed": rear_v,
                    "rear_gap": ego_s - rear_s - 4.8,
                }
            )
            if step < steps:
                ego_s, ego_v = propagate(ego_s, ego_v, candidate.ego_accel, cfg.dt, cfg.speed_limit)
                rear_s, rear_v = propagate(rear_s, rear_v, candidate.follower_accel, cfg.dt, cfg.speed_limit)
    write_csv(data_dir / "03_候选纵向轨迹预测.csv", rows)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
    colors = plt.cm.viridis(np.linspace(0.08, 0.92, len(candidates)))
    for candidate, color in zip(candidates, colors):
        selected = [row for row in rows if row["ego_accel"] == candidate.ego_accel]
        label = f"$a_E$={candidate.ego_accel:g}, $a_R^*$={candidate.follower_accel:g}"
        axes[0].plot([r["time"] for r in selected], [r["ego_s"] - ego.s for r in selected], color=color, linewidth=2, label=label)
        axes[1].plot([r["time"] for r in selected], [r["ego_speed"] for r in selected], color=color, linewidth=2)
        axes[2].plot([r["time"] for r in selected], [r["rear_gap"] for r in selected], color=color, linewidth=2)
    axes[0].set_ylabel("自车纵向位移（m）")
    axes[1].set_ylabel("自车速度（m/s）")
    axes[2].set_ylabel("自车—后车净间距（m）")
    for axis in axes:
        axis.set_xlabel("预测时间（s）")
        axis.grid(alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("不同自车候选加速度及对应后车最优响应的有限时域预测", fontsize=18, weight="bold", y=1.02)
    fig.text(0.5, -0.02, "预测采用分段恒加速度纵向模型；图中不包含横向五次多项式轨迹。", ha="center", color=RED, fontsize=11.5)
    fig.tight_layout()
    save_figure(fig, figure_dir, "03_候选纵向轨迹与后车响应")


def decision_boundary(solver: StackelbergLaneChange, data_dir: Path, figure_dir: Path) -> None:
    gaps = np.linspace(8.0, 80.0, 73)
    speeds = np.linspace(15.0, 38.0, 47)
    decision_grid = np.zeros((len(speeds), len(gaps)), dtype=int)
    response_grid = np.zeros_like(decision_grid)
    response_index = {-4.0: 0, -2.0: 1, 0.0: 2, 1.0: 3}
    rows: list[dict] = []
    ego = VehicleState(100.0, 25.0, vehicle_id="ego")
    current = LaneSnapshot(True, front=VehicleState(125.0, 18.0, vehicle_id="front"))
    for row_index, rear_speed in enumerate(speeds):
        for column_index, rear_gap in enumerate(gaps):
            scene = SceneSnapshot(ego, LaneSnapshot(True, rear=VehicleState(100.0 - rear_gap, rear_speed)), current, LaneSnapshot.unavailable())
            result = solver.solve(scene)
            left, keep = result.scores[Maneuver.LEFT], result.scores[Maneuver.KEEP]
            decision_grid[row_index, column_index] = int(result.maneuver == Maneuver.LEFT)
            response_grid[row_index, column_index] = response_index[left.follower_accel]
            rows.append(
                {
                    "rear_speed": float(rear_speed), "rear_gap": float(rear_gap),
                    "decision": result.maneuver.name, "target_accel": result.target_accel,
                    "follower_best_accel": left.follower_accel, "left_safe": left.safe,
                    "left_total_cost": left.total_cost, "keep_total_cost": keep.total_cost,
                    "confidence": result.confidence, "improvement": result.improvement,
                    "left_min_rear_gap": left.min_rear_gap, "left_min_ttc": left.min_ttc,
                }
            )
    write_csv(data_dir / "04_后车速度间距参数扫描.csv", rows)
    extent = [gaps[0], gaps[-1], speeds[0], speeds[-1]]
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8))
    image = axes[0].imshow(decision_grid, origin="lower", aspect="auto", extent=extent, interpolation="nearest", cmap=ListedColormap(["#D56565", "#45A26C"]), norm=BoundaryNorm([-0.5, 0.5, 1.5], 2))
    bar = fig.colorbar(image, ax=axes[0], ticks=[0, 1], shrink=0.92)
    bar.ax.set_yticklabels(["保持车道", "允许左换道"])
    axes[0].set_title("均衡换道决策")
    image2 = axes[1].imshow(response_grid, origin="lower", aspect="auto", extent=extent, interpolation="nearest", cmap=ListedColormap(["#9D3131", "#E08A34", "#C6CCD4", "#4A83B6"]), norm=BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], 4))
    bar2 = fig.colorbar(image2, ax=axes[1], ticks=[0, 1, 2, 3], shrink=0.92)
    bar2.ax.set_yticklabels(["−4 m/s²", "−2 m/s²", "0", "+1 m/s²"])
    axes[1].set_title("目标车道后车最优响应")
    for axis in axes:
        axis.set_xlabel("目标车道后向间距（m）")
        axis.set_ylabel("目标车道后车速度（m/s）")
    fig.suptitle("目标车道后车初始状态对主从博弈均衡的影响", fontsize=18, weight="bold")
    fig.tight_layout()
    save_figure(fig, figure_dir, "04_博弈决策边界与后车响应")


def safety_margin(solver: StackelbergLaneChange, data_dir: Path, figure_dir: Path) -> None:
    cfg = solver.config
    cases = {"协作后车": VehicleState(55.0, 23.0), "快速逼近后车": VehicleState(82.0, 34.0)}
    rows: list[dict] = []
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), sharex=True)
    for case_index, (case_name, rear) in enumerate(cases.items()):
        ego = VehicleState(100.0, 25.0)
        scene = SceneSnapshot(ego, LaneSnapshot(True, rear=rear), LaneSnapshot(True, front=VehicleState(125.0, 18.0)), LaneSnapshot.unavailable())
        candidate = solver.solve(scene).scores[Maneuver.LEFT]
        ego_s, ego_v, rear_s, rear_v = ego.s, ego.speed, rear.s, rear.speed
        case_rows = []
        for step in range(max(1, round(cfg.horizon / cfg.dt)) + 1):
            gap = ego_s - rear_s - 0.5 * (ego.length + rear.length)
            required = rear_safe_distance(ego_v, rear_v, cfg)
            row = {
                "case": case_name, "time": step * cfg.dt, "ego_accel": candidate.ego_accel,
                "follower_accel": candidate.follower_accel, "actual_gap": gap,
                "required_gap": required, "normalized_margin": (gap - required) / max(required, 1e-9),
                "ttc": ttc(gap, rear_v - ego_v), "candidate_safe": candidate.safe,
            }
            rows.append(row)
            case_rows.append(row)
            if step < round(cfg.horizon / cfg.dt):
                ego_s, ego_v = propagate(ego_s, ego_v, candidate.ego_accel, cfg.dt, cfg.speed_limit)
                rear_s, rear_v = propagate(rear_s, rear_v, candidate.follower_accel, cfg.dt, cfg.speed_limit)
        axis = axes[case_index]
        axis.plot([r["time"] for r in case_rows], [r["actual_gap"] for r in case_rows], color=BLUE, linewidth=2.2, label="预测净间距")
        axis.plot([r["time"] for r in case_rows], [r["required_gap"] for r in case_rows], color=RED, linewidth=2.2, linestyle="--", label="RSS 所需间距")
        axis.set_title(f"{case_name}：左换道候选{'可行' if candidate.safe else '不可行'}")
        axis.set_xlabel("预测时间（s）")
        axis.set_ylabel("目标车道后向间距（m）")
        axis.grid(alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(frameon=False)
    write_csv(data_dir / "05_RSS后向安全裕量.csv", rows)
    fig.suptitle("目标车道后向预测间距与 RSS 安全距离", fontsize=18, weight="bold")
    fig.tight_layout()
    save_figure(fig, figure_dir, "05_RSS安全裕量时域变化")


def candidate_costs(solver: StackelbergLaneChange, data_dir: Path, figure_dir: Path) -> None:
    scenario = next(item for item in validation_scenarios() if item.name == "blocked_free_left")
    result, cfg = solver.solve(scenario.scene), solver.config
    rows: list[dict] = []
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.3), sharey=True)
    for axis, maneuver in zip(axes, (Maneuver.KEEP, Maneuver.LEFT)):
        candidates = result.candidates[maneuver]
        accelerations = np.asarray([candidate.ego_accel for candidate in candidates])
        safety = np.asarray([cfg.weight_safety * c.safety_cost for c in candidates])
        efficiency = np.asarray([cfg.weight_efficiency * c.efficiency_cost for c in candidates])
        comfort = np.asarray([cfg.weight_comfort * c.comfort_cost for c in candidates])
        lane = np.full(len(candidates), cfg.weight_lane_change if maneuver != Maneuver.KEEP else 0.0)
        axis.bar(accelerations, safety, width=0.55, label="安全风险代价", color=RED)
        axis.bar(accelerations, efficiency, width=0.55, bottom=safety, label="效率代价", color=BLUE)
        axis.bar(accelerations, comfort, width=0.55, bottom=safety + efficiency, label="舒适代价", color=ORANGE)
        axis.bar(accelerations, lane, width=0.55, bottom=safety + efficiency + comfort, label="换道代价", color=PURPLE)
        axis.set_xticks(accelerations, [f"{value:g}" for value in accelerations])
        for index, candidate in enumerate(candidates):
            soft_total = safety[index] + efficiency[index] + comfort[index] + lane[index]
            if not candidate.safe:
                axis.text(candidate.ego_accel, soft_total + 0.04, "× 不可行", ha="center", color=RED, fontsize=9, rotation=90)
            rows.append(
                {
                    "maneuver": maneuver.name, "ego_accel": candidate.ego_accel,
                    "follower_accel": candidate.follower_accel, "safe": candidate.safe,
                    "weighted_safety_cost": safety[index], "weighted_efficiency_cost": efficiency[index],
                    "weighted_comfort_cost": comfort[index], "lane_change_cost": lane[index],
                    "soft_total": soft_total, "solver_total": candidate.total_cost,
                    "min_front_gap": candidate.min_front_gap, "min_rear_gap": candidate.min_rear_gap,
                    "min_ttc": candidate.min_ttc,
                }
            )
        axis.set_title("保持车道" if maneuver == Maneuver.KEEP else "左换道")
        axis.set_xlabel("自车候选加速度（m/s²）")
        axis.grid(axis="y", alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("加权软代价")
    axes[1].legend(frameon=False, loc="upper right")
    fig.suptitle("代表性受阻场景下候选动作代价分解与可行性", fontsize=18, weight="bold")
    fig.tight_layout()
    write_csv(data_dir / "06_候选动作代价分解.csv", rows)
    save_figure(fig, figure_dir, "06_候选动作代价分解")


def fsm_figure(figure_dir: Path) -> None:
    fig, axis = plt.subplots(figsize=(13.5, 5.8))
    axis.set_xlim(0, 13.5)
    axis.set_ylim(0, 5.8)
    axis.axis("off")
    states = [
        ((0.5, 2.15), "车道保持", "等待安全且收益充分\n的换道意图", BLUE),
        ((3.75, 2.15), "准备确认", "方向连续一致\n持续 0.5 s", ORANGE),
        ((7.0, 2.15), "换道执行", "方向锁定\n持续检查目标车道", GREEN),
        ((10.25, 2.15), "冷却阶段", "完成或中止后\n等待 2.0 s", PURPLE),
    ]
    for xy, title, body, color in states:
        add_box(axis, xy, (2.35, 1.45), title, body, color)
    add_arrow(axis, (2.85, 2.88), (3.75, 2.88))
    add_arrow(axis, (6.1, 2.88), (7.0, 2.88))
    add_arrow(axis, (9.35, 2.88), (10.25, 2.88))
    add_arrow(axis, (11.45, 2.15), (1.68, 1.05), GRAY)
    add_arrow(axis, (4.1, 3.6), (2.6, 3.6), RED, rad=0.42)
    axis.text(3.3, 3.82, "置信度与收益达标", ha="center", fontsize=10.5)
    axis.text(6.55, 3.82, "确认时间到达", ha="center", fontsize=10.5)
    axis.text(9.8, 3.82, "完成 / 持续危险 / 超时", ha="center", fontsize=10.5)
    axis.text(6.5, 0.62, "冷却结束", ha="center", fontsize=10.5)
    axis.text(3.3, 4.65, "意图改变或目标车道不安全：返回车道保持", ha="center", color=RED, fontsize=11)
    axis.set_title("换道决策的有限状态机执行与防抖机制", fontsize=18, weight="bold", pad=14)
    save_figure(fig, figure_dir, "07_换道安全执行状态机")


def scenario_table(solver: StackelbergLaneChange, data_dir: Path, figure_dir: Path) -> None:
    rows = []
    for scenario in validation_scenarios():
        decision = solver.solve(scenario.scene)
        rows.append(
            {
                "scenario": scenario.name, "description": scenario.description,
                "expected": scenario.expected.name, "actual": decision.maneuver.name,
                "target_accel": decision.target_accel, "safe": decision.safe,
                "confidence": decision.confidence, "improvement": decision.improvement,
                "passed": decision.maneuver == scenario.expected,
            }
        )
    write_csv(data_dir / "08_确定性场景回归.csv", rows)
    labels = {
        "clear_road": "畅通道路", "blocked_free_left": "本车道受阻、左侧空闲",
        "fast_rear_left": "左侧快速后车", "cooperative_rear_left": "左侧协作后车",
        "adjacent_unavailable": "相邻车道不存在", "boxed_in_emergency": "前后受限、紧急制动",
    }
    cell_text = [[labels[r["scenario"]], r["expected"], r["actual"], f"{r['target_accel']:.1f}", f"{r['confidence']:.3f}", "通过" if r["passed"] else "失败"] for r in rows]
    fig, axis = plt.subplots(figsize=(13.5, 4.6))
    axis.axis("off")
    table = axis.table(cellText=cell_text, colLabels=["场景", "期望决策", "实际决策", "目标加速度\n(m/s²)", "置信度", "结果"], cellLoc="center", colLoc="center", loc="center", colWidths=[0.27, 0.13, 0.13, 0.16, 0.13, 0.12])
    table.auto_set_font_size(False)
    table.set_fontsize(11.5)
    table.scale(1, 1.8)
    for column in range(6):
        table[(0, column)].set_facecolor(BLUE)
        table[(0, column)].set_text_props(color="white", weight="bold")
    for row_index in range(1, len(rows) + 1):
        if row_index % 2 == 0:
            for column in range(6):
                table[(row_index, column)].set_facecolor(LIGHT)
    axis.set_title("确定性场景回归结果", fontsize=18, weight="bold", pad=12)
    save_figure(fig, figure_dir, "08_确定性场景回归结果")


def ablation_study(solver: StackelbergLaneChange, data_dir: Path, figure_dir: Path) -> None:
    variants = [
        ("完整模型", solver),
        ("后车保持匀速", StackelbergLaneChange(replace(solver.config, follower_accelerations=(0.0,)))),
        ("75% RSS 阈值", StackelbergLaneChange(replace(solver.config, hard_safety_ratio=0.75))),
    ]
    gaps = np.linspace(8.0, 80.0, 37)
    speeds = np.linspace(15.0, 38.0, 24)
    ego = VehicleState(100.0, 25.0)
    current = LaneSnapshot(True, front=VehicleState(125.0, 18.0))
    extent = [gaps[0], gaps[-1], speeds[0], speeds[-1]]
    rows: list[dict] = []
    grids = []
    for name, variant in variants:
        grid = np.zeros((len(speeds), len(gaps)), dtype=int)
        for row_index, rear_speed in enumerate(speeds):
            for column_index, rear_gap in enumerate(gaps):
                scene = SceneSnapshot(ego, LaneSnapshot(True, rear=VehicleState(100.0 - rear_gap, rear_speed)), current, LaneSnapshot.unavailable())
                result = variant.solve(scene)
                full_result = solver.solve(scene)
                full_reference = next(
                    (candidate for candidate in full_result.candidates[result.maneuver] if candidate.ego_accel == result.target_accel),
                    full_result.scores[result.maneuver],
                )
                selected_left = result.maneuver == Maneuver.LEFT
                grid[row_index, column_index] = int(selected_left)
                rows.append(
                    {
                        "variant": name, "rear_speed": float(rear_speed), "rear_gap": float(rear_gap),
                        "decision": result.maneuver.name, "target_accel": result.target_accel,
                        "selected_left": selected_left, "safe_under_own_model": result.safe,
                        "safe_under_full_rss_model": full_reference.safe,
                    }
                )
        grids.append(grid)
    write_csv(data_dir / "09_模型消融参数扫描.csv", rows)

    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.3), sharex=True, sharey=True)
    cmap = ListedColormap(["#D56565", "#45A26C"])
    for axis, (name, _), grid in zip(axes, variants, grids):
        axis.imshow(grid, origin="lower", aspect="auto", extent=extent, interpolation="nearest", cmap=cmap, norm=BoundaryNorm([-0.5, 0.5, 1.5], 2))
        variant_rows = [row for row in rows if row["variant"] == name]
        left_ratio = np.mean([row["selected_left"] for row in variant_rows])
        unsafe_ratio = np.mean([row["selected_left"] and not row["safe_under_full_rss_model"] for row in variant_rows])
        axis.set_title(f"{name}\n左换道区域 {left_ratio:.1%}｜全 RSS 下不安全 {unsafe_ratio:.1%}")
        axis.set_xlabel("目标车道后向间距（m）")
        axis.grid(False)
    axes[0].set_ylabel("目标车道后车速度（m/s）")
    fig.suptitle("后车响应建模与 RSS 硬约束的消融实验", fontsize=18, weight="bold")
    fig.text(0.5, -0.01, "“75% RSS 阈值”仅用于分析安全约束影响，不作为最终方案。", ha="center", color=RED, fontsize=11.5)
    fig.tight_layout()
    save_figure(fig, figure_dir, "09_后车响应与RSS约束消融")


def fsm_timeline(solver: StackelbergLaneChange, data_dir: Path, figure_dir: Path) -> None:
    scenarios = {item.name: item for item in validation_scenarios()}
    safe_decision = solver.solve(scenarios["blocked_free_left"].scene)
    unsafe_decision = solver.solve(scenarios["fast_rear_left"].scene)
    fsm = LaneChangeFsm()
    dt = 0.25
    sequence = [safe_decision] * 6 + [unsafe_decision] + [safe_decision] + [unsafe_decision] * 3 + [safe_decision] * 12
    state_value = {"lane_keeping": 0, "preparation": 1, "execution": 2, "cooldown": 3}
    rows: list[dict] = []
    for index, decision in enumerate(sequence):
        output = fsm.update(decision, dt)
        rows.append(
            {
                "time": index * dt, "raw_decision": decision.maneuver.name,
                "raw_safe": decision.is_safe(Maneuver.LEFT), "fsm_state": output.state.value,
                "locked_maneuver": output.locked_maneuver.name,
                "trigger": output.trigger.name if output.trigger is not None else "",
                "abort": output.abort, "reason": output.reason,
            }
        )
    write_csv(data_dir / "10_状态机抗抖与中止时序.csv", rows)
    times = [row["time"] for row in rows]
    fig, axes = plt.subplots(2, 1, figsize=(14.5, 6.5), sharex=True, gridspec_kw={"height_ratios": [1, 1.3]})
    raw = [1 if row["raw_decision"] == "LEFT" else 0 for row in rows]
    axes[0].step(times, raw, where="post", color=BLUE, linewidth=2.2)
    axes[0].set_yticks([0, 1], ["保持", "左换道"])
    axes[0].set_ylabel("原始博弈决策")
    states = [state_value[row["fsm_state"]] for row in rows]
    axes[1].step(times, states, where="post", color=GREEN, linewidth=2.2)
    axes[1].set_yticks([0, 1, 2, 3], ["车道保持", "准备确认", "换道执行", "冷却阶段"])
    axes[1].set_ylabel("执行状态")
    axes[1].set_xlabel("时间（s）")
    for row in rows:
        if row["trigger"]:
            axes[1].scatter(row["time"], state_value[row["fsm_state"]], s=80, marker="^", color=ORANGE, zorder=3, label="触发换道")
        if row["abort"]:
            axes[1].scatter(row["time"], state_value[row["fsm_state"]], s=80, marker="x", color=RED, linewidths=2.5, zorder=3, label="持续危险后中止")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[1].get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    axes[1].legend(unique.values(), unique.keys(), frameon=False, loc="upper right")
    fig.suptitle("短时决策扰动过滤与持续危险中止示例", fontsize=18, weight="bold")
    fig.tight_layout()
    save_figure(fig, figure_dir, "10_状态机抗抖与持续危险中止")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/thesis_chapter2"))
    args = parser.parse_args()
    configure_fonts()
    data_dir, figure_dir = args.output / "data", args.output / "figures"
    solver = StackelbergLaneChange()
    write_reference_tables(data_dir, solver.config, FsmConfig())
    method_flow(figure_dir)
    interaction_scene(figure_dir)
    prediction_data(solver, data_dir, figure_dir)
    decision_boundary(solver, data_dir, figure_dir)
    safety_margin(solver, data_dir, figure_dir)
    candidate_costs(solver, data_dir, figure_dir)
    fsm_figure(figure_dir)
    scenario_table(solver, data_dir, figure_dir)
    ablation_study(solver, data_dir, figure_dir)
    fsm_timeline(solver, data_dir, figure_dir)
    manifest = {
        "generated_by": str(Path(__file__).relative_to(ROOT)),
        "model": "finite_horizon_stackelberg_lane_change",
        "game_config": asdict(solver.config),
        "fsm_config": asdict(FsmConfig()),
        "figure_count": 10,
        "formats": ["png_300dpi", "svg", "pdf_vector"],
        "important_scope": {
            "game_prediction": "longitudinal_constant_acceleration",
            "lateral_quintic_path": "execution_layer_not_in_game_cost",
            "ttc": "soft_cost",
            "rss_distance": "hard_constraint_at_100_percent",
        },
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Chapter 2 thesis package: {args.output.resolve()}")


if __name__ == "__main__":
    main()
