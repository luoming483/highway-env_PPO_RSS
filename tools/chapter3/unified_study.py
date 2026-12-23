"""Paired highway replay of the frozen three-point and shared six-point estimators.

Run from the repository root, after fixing the estimator on the development set:
    python -m tools.chapter3.unified_study --batch development --workers 8
    python -m tools.chapter3.unified_study --batch holdout --workers 8
"""
import argparse
from bisect import bisect_left
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from core.behavior import Belief, Following, credible_belief, group_headways, headway_boundaries
from core.headway import SHARED
from simulation.planning.calibrated import calibration
from simulation.planning.highway import OURS, THESIS_PRIOR, UNIFIED, WITH_CAUSAL_RESPONSE, run, warmup
from simulation.planning.model import GAP, TTC, LENGTH
from simulation.planning.world import measure
from tools.chapter3.coverage_study import BATCHES, OUT as ARCHIVE, intent_label
from tools.chapter3.run_experiment import cases

OUT = ARCHIVE.parent / "unified_headway"
STARTS = {"development": (50000, 210000), "holdout": (910000, 1010000)}
LABELS = ("short", "middle", "long")
EDGES = headway_boundaries(Belief().headways)


def verify_frozen(start, seed, rows, logs):
    """Each development baseline must reproduce the archived c85 run."""
    batch = next(k for k, value in BATCHES.items() if value == start)
    path = ARCHIVE / batch / "traces" / f"{seed}_c85.npz"
    with np.load(path, allow_pickle=False) as saved:
        np.testing.assert_allclose(rows, saved["trace"], rtol=0., atol=1e-8, err_msg=str(path))
        np.testing.assert_allclose([e[1].weights for e in logs], saved["posterior"],
                                   rtol=0., atol=1e-10, err_msg=str(path))
        np.testing.assert_array_equal([len(e[2].weights) for e in logs], saved["support_size"])


def trial(batch, start, case, history, method, *, estimator=SHARED):
    regime, seed, *_, style = case
    logs = []
    result, rows = run(history, style, method, calibration(), plan_log=logs)
    if batch == "development" and method == OURS:
        verify_frozen(start, seed, rows, logs)
    for t, raw, selected, *_ in logs:
        expected = credible_belief(group_headways(raw), .85)
        if len(raw.weights) != (3 if method == OURS else 6) or selected.headways != expected.headways:
            raise ValueError((seed, method, t, raw, selected))
        np.testing.assert_allclose(selected.weights, expected.weights, rtol=0., atol=1e-12)

    # Only the environment and the scorer use the latent style.
    _, initial, keep, maneuver, order, onset, _ = logs[0]
    if method != OURS:
        states = [Following(s.adjacent.v, s.front.v, s.front.s-s.adjacent.s-LENGTH)
                  for _, s in history]
        pairs = [(a, (b.speed-a.speed)/.5) for a,b in zip(states, states[1:])]
        if method == THESIS_PRIOR:
            if any(entry[1] != estimator.prior for entry in logs):
                raise ValueError(f"Prior control changed at seed {seed}")
        elif initial != estimator.estimate(pairs):
            raise ValueError(f"Chapter 2 posterior mismatch at seed {seed}")
    q = group_headways(initial)
    truth = bisect_left(EDGES, style)
    top = int(np.argmax(q.weights))
    mass = sum(p for h, p in q.items() if h in keep.headways)
    audit = measure(rows, subdivisions=20)
    finished = result["status"] == "finished"
    result.update(audit._asdict(), safe=audit.safe, finished=finished,
                  success=finished and result["completed"] and audit.safe,
                  batch=batch, start=start, regime=regime, seed=seed, style=style,
                  label=LABELS[truth], predicted=LABELS[top], correct=top == truth,
                  covered=q.headways[truth] in keep.headways, mass0=mass,
                  p_short=q.weights[0], p_mid=q.weights[1], p_long=q.weights[2],
                  raw_h0="|".join(map(str, initial.headways)), raw_p0="|".join(map(str, initial.weights)),
                  intent=intent_label(maneuver, order, onset), h0="|".join(map(str, keep.headways)),
                  n0=len(keep.headways), calls=len(logs), first_ms=logs[0][-1],
                  mean_ms=np.mean([entry[-1] for entry in logs]))
    result.pop("support0", None)  # Only count the support actually passed to the game.
    return result


def run_pair(job):
    batch, start, case = job
    history = warmup(*case[2:])
    methods = (OURS, UNIFIED, WITH_CAUSAL_RESPONSE)
    shift = case[1] % len(methods)
    return [trial(batch, start, case, history, method) for method in methods[shift:] + methods[:shift]]


def pair_trials(frame, method=UNIFIED, *, baseline=OURS):
    """Method minus baseline. Compare trip metrics only when both reached the finish."""
    base, new = [frame[frame.method == m].set_index("seed").sort_index()
                 for m in (baseline, method)]
    keys = ["batch", "start", "regime", "style", "label"]
    if base.empty or not base.index.is_unique or not base[keys].equals(new[keys]):
        raise ValueError("Mismatched scenarios")
    pairs = base[keys].copy()
    both = base.finished & new.finished
    pairs["both_finished"] = both
    for col in ("intent", "order", "success", "aborts", "correct", "covered", "n0"):
        pairs["base_" + col], pairs["new_" + col] = base[col], new[col]
    pairs["intent_change"] = base.intent != new.intent
    pairs["order_change"] = (base.order != new.order).where(both)
    for col in ("speed", "time", "jerk"):
        pairs["delta_" + col] = (new[col] - base[col]).where(both)
    return pairs.reset_index()


def summarize(data, *groups):
    records = []
    for _, d in data.groupby(["method", *groups]):
        finished = d[d.finished]
        paired = d[d.all_finished]
        row = {col: d[col].iloc[0] for col in ("batch", "method", *groups)}
        row.update(n=len(d), correct=d.correct.sum(), accuracy=d.correct.mean(),
                   covered=d.covered.sum(), coverage=d.covered.mean(), n0=d.n0.mean(),
                   mass0=d.mass0.mean(), finished=len(finished), completed=finished.completed.sum(),
                   success=d.success.sum(), collisions=d.collision.sum(),
                   gap_fail=(d.gap < GAP).sum(), ttc_fail=(d.ttc < TTC).sum(),
                   min_gap=d.gap.min(), min_ttc=d.ttc.min(), abort_scenes=(d.aborts > 0).sum(),
                   aborts=d.aborts.sum(), before=(finished.order == "before").sum(),
                   after=(finished.order == "after").sum(), pairs=len(paired),
                   speed=paired.speed.mean(), time=paired.time.mean(), jerk=paired.jerk.mean(),
                   first_ms_median=d.first_ms.median(), plan_ms_mean=np.average(d.mean_ms, weights=d.calls))
        for intent in ("keep", "before_now", "before_later", "after_now", "after_later", "none"):
            row["first_" + intent] = (d.intent == intent).sum()
        records.append(row)
    return pd.DataFrame(records)


def changes(pairs):
    for method, group in pairs.groupby("method"):
        gained = int((~group.base_correct & group.new_correct).sum())
        lost = int((group.base_correct & ~group.new_correct).sum())
        yield dict(method=method, gained=gained, lost=lost,
                   exact_p=binomtest(gained, gained+lost).pvalue if gained+lost else 1.,
                   intent_changes=group.intent_change.sum(), order_changes=group.order_change.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", choices=STARTS, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    jobs = [(args.batch, start, case) for start in STARTS[args.batch] for case in cases(40, start)]
    records = []
    with ProcessPoolExecutor(args.workers) as pool:
        for group in pool.map(run_pair, jobs):
            records.extend(group)
    data = pd.DataFrame(records).sort_values(["seed", "method"])
    pairs = pd.concat([pair_trials(data, m).assign(method=m) for m in (UNIFIED, WITH_CAUSAL_RESPONSE)])
    if len(pairs) != 2*len(jobs):
        raise ValueError("Incomplete seed pairs")
    shared, full = [data[data.method == m].set_index("seed") for m in (UNIFIED, WITH_CAUSAL_RESPONSE)]
    if not shared.raw_p0.equals(full.raw_p0):
        raise ValueError("The response model changed the initial posterior")
    # Aggregate speed/jerk on the common subset finished by all three configurations.
    data["all_finished"] = data.groupby("seed").finished.transform("all")
    summary = summarize(data)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, table in (("trials", data), ("paired", pairs), ("summary", summary),
                        ("changes", pd.DataFrame(changes(pairs))),
                        ("by_start", summarize(data, "start")), ("by_class", summarize(data, "label"))):
        table.to_csv(OUT / f"game_{args.batch}_{name}.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
