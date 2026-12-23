"""How many rear-driver responses does the game need on the locked scenarios?"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from core.behavior import Belief, credible_belief, group_headways
from core.headway import THESIS_MODEL
from simulation.planning import highway as hw
from simulation.planning.calibrated import calibration
from simulation.planning.world import measure
from tools.chapter3.coverage_study import COVERAGES, intent_label, map_headway, mean_headway, rule
from tools.chapter3.run_experiment import cases
from tools.chapter3.unified_study import LABELS
from tools.thesis.joint import OUT, STARTS, verified_model


def score_support(data):
    """Offline sensitivity, prior to any difference in the executed trajectories."""
    rows = []
    for item in data.itertuples():
        raw = Belief(THESIS_MODEL.prior.headways, tuple(map(float, item.raw_p0.split("|"))))
        grouped = group_headways(raw)
        target = grouped.headways[LABELS.index(item.label)]
        for threshold in COVERAGES:
            keep = credible_belief(grouped, threshold/100.)
            rows.append(dict(seed=item.seed, label=item.label, threshold=threshold,
                             count=len(keep.headways), covered=target in keep.headways,
                             mass=sum(p for h, p in grouped.items() if h in keep.headways)))
            if threshold == 85 and (rows[-1]["covered"] != item.covered or rows[-1]["count"] != item.n0):
                raise ValueError("Offline coverage does not match the actual game")
    return pd.DataFrame(rows)


def replay(job):
    case, reference = job
    history = hw.warmup(*case[2:])
    rows = [dict(reference, variant="c85")]
    for variant in ("map", "mean", "c100"):
        method = hw.THESIS_MEAN if variant == "mean" else hw.THESIS
        chooser = None if variant == "mean" else rule(variant)
        logs = []
        result, trace = hw.run(history, case[-1], method, calibration(),
                               support_rule=chooser, plan_log=logs)
        for _, raw, keep, *_ in logs:
            grouped = group_headways(raw)
            expected = (mean_headway(raw) if variant == "mean" else
                        map_headway(grouped) if variant == "map" else credible_belief(grouped, 1.))
            if keep != expected:
                raise ValueError(f"Wrong support for {variant}")
        _, initial, support, maneuver, order, onset, _ = logs[0]
        if "|".join(map(str, initial.weights)) != reference["raw_p0"]:
            raise ValueError("All variants must begin from the same posterior")
        audit = measure(trace, subdivisions=20)
        finished = result["status"] == "finished"
        rows.append(dict(seed=case[1], variant=variant, n0=len(support.headways),
                         raw_p0=reference["raw_p0"], intent=intent_label(maneuver, order, onset),
                         order=result["order"], aborts=result["aborts"], collision=audit.collision,
                         finished=finished, success=finished and audit.safe and result["completed"],
                         gap=audit.gap, ttc=audit.ttc, speed=result["speed"], jerk=result["jerk"]))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if verified_model() != THESIS_MODEL:
        raise ValueError("Mismatched thesis estimator")
    data = pd.read_csv(OUT/"game_holdout_trials.csv")
    ref = data[data.method == hw.THESIS].copy()
    key = ["seed","raw_p0","intent","n0","order","aborts","collision","finished","success",
           "gap","ttc","speed","jerk"]
    reference = {r["seed"]: r for r in ref[key].to_dict(orient="records")}
    jobs = [(c, reference[c[1]]) for start in STARTS["holdout"] for c in cases(40, start)]
    if len(ref) != len(jobs) or len(reference) != len(jobs):
        raise ValueError("Incomplete reference scenarios")
    coverage = score_support(ref)
    coverage.to_csv(OUT/"coverage_initial.csv", index=False)
    coverage.groupby("threshold").agg(n=("seed","size"), included=("covered","sum"),
        coverage=("covered","mean"), mean_size=("count","mean"), mean_mass=("mass","mean")).to_csv(
        OUT/"coverage_thresholds.csv")
    with ProcessPoolExecutor(args.workers) as pool:
        frame = pd.DataFrame(row for rows in pool.map(replay, jobs) for row in rows)
    base = ref.set_index("seed")
    frame["intent_change"] = frame.intent != frame.seed.map(base.intent)
    frame["matched"] = frame.groupby("seed").finished.transform("all")
    frame["order_change"] = (frame.order != frame.seed.map(base.order)).where(frame.matched)
    frame["aborted"] = frame.aborts > 0
    frame.to_csv(OUT/"coverage_trials.csv", index=False)
    summary = frame.assign(speed=frame.speed.where(frame.matched), jerk=frame.jerk.where(frame.matched)
        ).groupby("variant").agg(n=("seed","size"), n0=("n0","mean"), success=("success","sum"),
        collisions=("collision","sum"), abort_scenes=("aborted","sum"), intent_changes=("intent_change","sum"),
        order_changes=("order_change","sum"), min_gap=("gap","min"), min_ttc=("ttc","min"),
        paired=("matched","sum"), speed=("speed","mean"), jerk=("jerk","mean"))
    if not np.all(summary.n == len(jobs)):
        raise ValueError("Missing counterfactuals")
    summary.to_csv(OUT/"coverage_summary.csv")
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
