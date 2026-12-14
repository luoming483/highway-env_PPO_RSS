"""Apply the configured go/no-go gates to multiple residual PPO pilots."""

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ppo.config import PILOT_ACCEPTANCE


def acceptance_gates(
    *,
    collision_increase: float,
    ttc_decrease: float,
    jerk_increase_fraction: float,
    p95_jerk_increase_fraction: float,
    yaw_rate_increase_fraction: float,
    mean_speed_delta: float,
    intervention_fraction: float,
    non_neutral_fraction: float,
) -> dict[str, bool]:
    """Apply every safety, comfort, efficiency and non-degeneracy gate."""

    return {
        "collision": collision_increase
        <= PILOT_ACCEPTANCE["maximum_collision_rate_increase"],
        "minimum_ttc": ttc_decrease
        <= PILOT_ACCEPTANCE["maximum_minimum_ttc_decrease"],
        "mean_jerk_reduction": jerk_increase_fraction
        <= -PILOT_ACCEPTANCE["minimum_mean_jerk_reduction_fraction"],
        "p95_jerk_reduction": p95_jerk_increase_fraction
        <= -PILOT_ACCEPTANCE["minimum_p95_jerk_reduction_fraction"],
        "mean_yaw_rate_reduction": yaw_rate_increase_fraction
        <= -PILOT_ACCEPTANCE["minimum_mean_yaw_rate_reduction_fraction"],
        "mean_speed": mean_speed_delta
        >= -PILOT_ACCEPTANCE["maximum_mean_speed_decrease"],
        "intervention": intervention_fraction
        <= PILOT_ACCEPTANCE["maximum_intervention_fraction"],
        "non_degenerate": non_neutral_fraction
        >= PILOT_ACCEPTANCE["minimum_non_neutral_action_fraction"],
    }


def summarize(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    nominal = data["aggregate"]["game_nominal"]
    ppo = data["aggregate"]["game_residual_ppo"]
    ppo_rows = [row for row in data["episodes"] if row["policy"] == "game_residual_ppo"]
    total_steps = sum(int(row["steps"]) for row in ppo_rows)
    total_interventions = sum(int(row["safety_interventions"]) for row in ppo_rows)
    collision_increase = ppo["collision_rate"] - nominal["collision_rate"]
    ttc_decrease = nominal["minimum_ttc"] - ppo["minimum_ttc"]
    jerk_increase_fraction = (
        (ppo["mean_abs_jerk"] - nominal["mean_abs_jerk"])
        / max(nominal["mean_abs_jerk"], 1.0e-9)
    )
    p95_jerk_increase_fraction = (
        (ppo["p95_abs_jerk"] - nominal["p95_abs_jerk"])
        / max(nominal["p95_abs_jerk"], 1.0e-9)
    )
    yaw_rate_increase_fraction = (
        (ppo["mean_abs_yaw_rate"] - nominal["mean_abs_yaw_rate"])
        / max(nominal["mean_abs_yaw_rate"], 1.0e-9)
    )
    intervention_fraction = total_interventions / max(total_steps, 1)
    non_neutral_fraction = float(data["ppo_non_neutral_action_fraction"])
    mean_speed_delta = ppo["mean_speed"] - nominal["mean_speed"]
    mean_reward_delta = ppo["mean_reward"] - nominal["mean_reward"]
    gates = acceptance_gates(
        collision_increase=collision_increase,
        ttc_decrease=ttc_decrease,
        jerk_increase_fraction=jerk_increase_fraction,
        p95_jerk_increase_fraction=p95_jerk_increase_fraction,
        yaw_rate_increase_fraction=yaw_rate_increase_fraction,
        mean_speed_delta=mean_speed_delta,
        intervention_fraction=intervention_fraction,
        non_neutral_fraction=non_neutral_fraction,
    )
    return {
        "evaluation": str(path),
        "baseline": nominal,
        "ppo": ppo,
        "delta": {
            "collision_rate": collision_increase,
            "mean_speed": mean_speed_delta,
            "minimum_ttc": ppo["minimum_ttc"] - nominal["minimum_ttc"],
            "mean_abs_jerk": ppo["mean_abs_jerk"] - nominal["mean_abs_jerk"],
            "mean_abs_jerk_fraction": jerk_increase_fraction,
            "p95_abs_jerk": ppo["p95_abs_jerk"] - nominal["p95_abs_jerk"],
            "p95_abs_jerk_fraction": p95_jerk_increase_fraction,
            "mean_abs_yaw_rate": ppo["mean_abs_yaw_rate"] - nominal["mean_abs_yaw_rate"],
            "mean_abs_yaw_rate_fraction": yaw_rate_increase_fraction,
            "mean_reward": mean_reward_delta,
        },
        "intervention_fraction": intervention_fraction,
        "non_neutral_action_fraction": non_neutral_fraction,
        "action_counts": data["overall_action_counts"]["game_residual_ppo"],
        "gates": gates,
        "passed": all(gates.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluations", type=Path, nargs="+")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("runs/residual_training/pilot_v2_summary.json"),
    )
    args = parser.parse_args()
    models = [summarize(path) for path in args.evaluations]
    result = {
        "experiment_label": "residual_ppo_pilot_go_no_go",
        "acceptance": PILOT_ACCEPTANCE,
        "models": models,
        "mean_delta": {
            key: statistics.fmean(model["delta"][key] for model in models)
            for key in models[0]["delta"]
        },
        "all_models_passed": all(model["passed"] for model in models),
        "recommendation": (
            "proceed_to_full_training"
            if all(model["passed"] for model in models)
            else "stop_and_revise_reward_or_action_execution"
        ),
    }
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    print(rendered)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
