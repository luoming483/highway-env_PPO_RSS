"""Paired six-point highway runs under measurement noise and actuation delay.

Run the development batch before its holdout. Both arms see the same initial
traffic, measurement draws and delay. Physical tracks diverge after decisions.
The true driver is available only to the environment and the offline scorer.
"""
import argparse
from bisect import bisect_left
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path

import pandas as pd

from core.behavior import Following, credible_belief, group_headways
from core.headway import INTERVAL, SHARED, WINDOW
from simulation.planning import highway as hw
from simulation.planning.calibrated import calibration
from simulation.planning.model import GAP, LENGTH, TTC
from simulation.planning.robustness import Trial
from simulation.planning.world import measure
from tools.chapter3.run_experiment import cases
from tools.chapter3.unified_study import EDGES, LABELS, intent_label
from tools.extension.validation import CONFIGS, DUAL


OUT = Path(__file__).resolve().parents[2] / "runs/chapter5_bridge"
STARTS = {"development": 50000, "holdout": 2810000}
# Two scenarios accounted for all four early stops of the old DUAL trial.
# They are diagnostic replays and must never contribute to holdout results.
REPLAY_SEEDS = (170033, 200014)
METHODS = (hw.RECALIBRATED, hw.THESIS)
CONDITIONS = ("reference", "noise", "delay", "noise_delay", "filtered", "filtered_delay", "lead_brake")
VARIANTS = {"original": None, "dual": DUAL}
KEY = ["condition", "variant", "seed"]


def estimator(method):
    game = hw.HighwayGame(method, calibration())
    model = game.model.estimator
    if model is None or model.prior.headways != SHARED.prior.headways:
        raise ValueError(f"Not a fixed six-point estimator: {method}")
    return model


def protocol(method):
    if method not in METHODS:
        raise ValueError(f"Expected a six-point comparison against {hw.UNIFIED}")
    # Freeze the numerical settings before running independent scenarios.
    return dict(starts=STARTS, replay=REPLAY_SEEDS,
                methods={m: asdict(estimator(m)) for m in (hw.UNIFIED, method)},
                conditions={k: asdict(CONFIGS[k]) for k in CONDITIONS}, dual=asdict(DUAL),
                response=calibration()["fit"], interval=INTERVAL, window=WINDOW,
                gap=GAP, ttc=TTC, coverage=.85, subdivisions=20, road=hw.ROAD)


def observed_pairs(case, history, condition):
    """Replay only warm-up measurements with a separate filter and no future samples."""
    replay = Trial(case[1], CONFIGS[condition], case[2])
    states = []
    for t, scene in history:
        measured = replay.observe(t, scene)
        rear, front = measured.adjacent, measured.front
        states.append(Following(rear.v, front.v, front.s-rear.s-LENGTH))
    return tuple((a, (b.speed-a.speed)/INTERVAL) for a, b in zip(states, states[1:]))


def trial(case, history, condition, variant, method, posterior):
    regime, seed, rv, *_, style = case
    events, logs = [], []
    result, trace = hw.run(history, style, method, calibration(),
                           experiment=Trial(seed, CONFIGS[condition], rv),
                           refinement=VARIANTS[variant], events=events, plan_log=logs)
    _, initial, support, maneuver, order, onset, _ = logs[0]
    if initial != posterior:
        raise ValueError(f"Chapter 2 and Chapter 5 posterior mismatch for {seed} {condition} {method}")
    for t, raw, selected, *_ in logs:
        if (raw.headways != SHARED.prior.headways
                or selected != credible_belief(group_headways(raw), .85)):
            raise ValueError(f"Invalid game support at {t} for {seed} {method}")
    grouped = group_headways(initial)
    label = bisect_left(EDGES, style)
    predicted = max(range(len(grouped.weights)), key=grouped.weights.__getitem__)
    # The clean physical track, not the filtered or perturbed observations,
    # determines pass/fail. A truncated trace is never counted as a safe finish.
    check = measure(trace, subdivisions=20)
    finished = result["status"] == "finished"
    completed = finished and result["completed"]
    return dict(seed=seed, regime=regime, condition=condition, variant=variant, method=method,
                style=style, label=LABELS[label], predicted=LABELS[predicted], correct=predicted == label,
                confidence=grouped.weights[predicted], covered=grouped.headways[label] in support.headways,
                n0=len(support.weights), raw_p0="|".join(map(str, initial.weights)),
                h0="|".join(map(str, support.headways)), intent=intent_label(maneuver, order, onset),
                order=result["order"], aborts=result["aborts"], abort_scene=result["aborts"] > 0,
                status=result["status"], early_stop=not finished,
                no_verified_path=result["status"] == "no_verified_path",
                finished=finished, completed=completed, safe_finish=finished and check.safe,
                success=completed and check.safe, gap=check.gap, ttc=check.ttc,
                collision=check.collision, gap_fail=check.gap < GAP, ttc_fail=check.ttc < TTC,
                speed=result["speed"] if finished else None, jerk=result["jerk"] if finished else None,
                braking=result["braking"] if finished else None, distance=trace[-1][1],
                end_time=trace[-1][0], end_y=trace[-1][4], last_reason=events[-1]["reason"],
                last_abort=events[-1]["abort"], last_path_verified=events[-1]["path_verified"])


def run_case(job):
    case, method = job
    history = hw.warmup(*case[2:])
    configs = {m: estimator(m) for m in (hw.UNIFIED, method)}
    records = []
    for condition in CONDITIONS:
        pairs = observed_pairs(case, history, condition)
        for m, model in configs.items():
            posterior = model.estimate(pairs)
            for variant in VARIANTS:
                records.append(trial(case, history, condition, variant, m, posterior))
    return records


def replay_cases():
    source = {case[1]: case for case in cases(40, 170000)}
    return [source[seed] for seed in REPLAY_SEEDS]


def reports(frame, method, seeds):
    expected = pd.MultiIndex.from_product([CONDITIONS, VARIANTS, seeds], names=KEY)
    if frame.duplicated(KEY+["method"]).any() or set(frame.method) != {hw.UNIFIED, method}:
        raise ValueError("Expected two methods and unique scenario keys")
    arms = []
    for m in (hw.UNIFIED, method):
        arm = frame[frame.method == m].set_index(KEY)
        if not expected.difference(arm.index).empty or len(arm) != len(expected):
            raise ValueError(f"Incomplete set of trials for {m}")
        arms.append(arm.reindex(expected))
    old, new = arms
    if not old[["regime", "style", "label"]].equals(new[["regime", "style", "label"]]):
        raise ValueError("Inconsistent initial conditions")
    pairs = new[["regime", "style", "label"]].copy()
    both = old.finished & new.finished
    pairs["both_finished"] = both
    pairs["intent_changed"] = old.intent != new.intent
    pairs["order_changed"] = (old.order != new.order).where(both)
    pairs["gained"] = ~old.safe_finish & new.safe_finish
    pairs["lost"] = old.safe_finish & ~new.safe_finish
    for name in ("speed", "braking", "jerk"):
        pairs["delta_"+name] = (new[name].astype(float) - old[name].astype(float)).where(both)
    pairs = pairs.reset_index()
    groups = ["condition", "variant"]
    changes = pairs.groupby(groups, sort=False).agg(
        pairs=("seed", "size"), both_finished=("both_finished", "sum"),
        gained=("gained", "sum"), lost=("lost", "sum"), intent_changes=("intent_changed", "sum"),
        order_changes=("order_changed", "sum"), delta_speed=("delta_speed", "mean"),
        delta_braking=("delta_braking", "mean"), delta_jerk=("delta_jerk", "mean")).reset_index()

    def summary(keys):
        return frame.groupby(keys, sort=False).agg(
            trials=("seed", "size"), correct=("correct", "sum"), confidence=("confidence", "mean"),
            covered=("covered", "sum"), n0=("n0", "mean"), finished=("finished", "sum"),
            safe_finish=("safe_finish", "sum"), completed=("completed", "sum"),
            success=("success", "sum"), collisions=("collision", "sum"),
            gap_fail=("gap_fail", "sum"), ttc_fail=("ttc_fail", "sum"),
            min_gap=("gap", "min"), min_ttc=("ttc", "min"), aborts=("aborts", "sum"),
            abort_scenes=("abort_scene", "sum"), early_stops=("early_stop", "sum"),
            no_verified_path=("no_verified_path", "sum"),
            speed=("speed", "mean"), braking=("braking", "mean"), jerk=("jerk", "mean")).reset_index()

    return dict(trials=frame, failures=frame[~frame.success], stops=frame[frame.early_stop],
                paired=pairs, changes=changes,
                summary=summary(groups+["method"]), by_class=summary(groups+["method", "label"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, default=hw.RECALIBRATED)
    parser.add_argument("--batch", choices=(*STARTS, "replay"), required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--per-regime", type=int, choices=range(1, 41))
    args = parser.parse_args()
    n = args.per_regime or (2 if args.batch == "development" else 40)
    if args.batch == "holdout" and n != 40:
        parser.error("Use --batch development for smaller diagnostic runs")
    if args.batch == "replay" and args.per_regime is not None:
        parser.error("Replay uses only the two historic cases")
    directory = OUT / args.method
    settings = directory / "protocol.json"
    config = json.dumps(protocol(args.method), indent=2, sort_keys=True)
    if args.batch == "holdout" and (not settings.exists() or settings.read_text(encoding="utf8") != config):
        raise ValueError("Run a development batch first with an identical estimator and protocol")
    scenarios = replay_cases() if args.batch == "replay" else cases(n, STARTS[args.batch])
    jobs = [(case, args.method) for case in scenarios]
    with ProcessPoolExecutor(args.workers) as pool:
        records = [row for group in pool.map(run_case, jobs) for row in group]
    tables = reports(pd.DataFrame(records), args.method, [case[1] for case, _ in jobs])
    out = directory / ("replay" if args.batch == "replay" else f"{args.batch}_{n}")
    out.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(out/(name+".csv"), index=False)
    if args.batch == "development":
        settings.write_text(config, encoding="utf8")
    print(tables["summary"][["condition", "variant", "method", "trials", "safe_finish",
                             "success", "collisions", "gap_fail", "ttc_fail", "aborts",
                             "abort_scenes", "early_stops", "no_verified_path"]].to_string(index=False))


if __name__ == "__main__":
    main()
