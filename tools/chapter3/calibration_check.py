"""Closed-loop comparison of the frozen three points and two fixed-grid six-point fits.

    python -m tools.chapter3.calibration_check --batch development --workers 8
    python -m tools.chapter3.calibration_check --batch holdout --workers 8

Only the first decision in each scenario counts toward probability calibration.
Later decisions are correlated and may see different traffic after an action.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

import numpy as np
import pandas as pd

from core.behavior import Belief
from core.headway import RECALIBRATED_MODEL, SHARED
from simulation.planning.highway import OURS, RECALIBRATED, UNIFIED, warmup
from tools.chapter2 import headway_grid as grid
from tools.chapter2.check_calibration import (
    CASES_PER_REGIME, OUT, STARTS, class_reliability, support_reliability, verify_profile,
)
from tools.chapter2.validate_confidence import diagnostics
from tools.chapter3 import unified_study as study
from tools.chapter3.run_experiment import cases

METHODS = (OURS, UNIFIED, RECALIBRATED)


def run_scenario(job):
    batch, start, case = job
    history = warmup(*case[2:])
    # Rotate solver order while keeping the warm-up and simulated driver identical.
    shift = case[1] % len(METHODS)
    return [study.trial(batch, start, case, history, method,
                        estimator=RECALIBRATED_MODEL if method == RECALIBRATED else SHARED)
            for method in METHODS[shift:] + METHODS[:shift]]


def calibration_tables(data, priors=None):
    """Cross-check the game log with the same Chapter 2 probability diagnostics."""
    metrics, bins, class_bins, supports = [], [], [], []
    if priors is None:
        priors = {OURS: Belief(), UNIFIED: SHARED.prior, RECALIBRATED: RECALIBRATED_MODEL.prior}
    for method, prior in priors.items():
        part = data[data.method == method]
        if part.empty or not part.raw_h0.eq("|".join(map(str, prior.headways))).all():
            raise ValueError(f"Unexpected grid for {method}")
        weights = np.array([list(map(float, row.split("|"))) for row in part.raw_p0])
        scores = grid.classification(part["style"].to_numpy(), weights, prior)
        np.testing.assert_allclose(scores[list(grid.LABELS)], part[["p_short", "p_mid", "p_long"]],
                                   atol=1.e-12, rtol=0.)
        for name, field in (("correct", "correct"), ("covered", "covered"), ("size", "n0")):
            np.testing.assert_array_equal(scores[name], part[field])
        tag = dict(batch=part.batch.iloc[0], method=method)
        metrics.append(dict(**tag, **diagnostics(scores)))
        bins.append(grid.reliability(scores).assign(**tag))
        class_bins.append(class_reliability(scores).assign(**tag))
        support = support_reliability(scores)
        np.testing.assert_allclose(support.probability, part.groupby("n0").mass0.mean(),
                                   atol=1.e-12, rtol=0.)
        supports.append(support.assign(**tag))
    return pd.DataFrame(metrics), pd.concat(bins), pd.concat(class_bins), pd.concat(supports)


def reports(data, *, priors=None):
    methods = METHODS if priors is None else tuple(priors)
    if data.duplicated(["seed", "method"]).any() or set(data.method) != set(methods):
        raise ValueError("Expected one trial per scenario and method")
    data = data.sort_values(["seed", "method"])
    data["all_finished"] = data.groupby("seed").finished.transform("all")
    pairs, changes = [], []
    for base, method in combinations(methods, 2):
        paired = study.pair_trials(data, method, baseline=base).assign(baseline=base, method=method)
        pairs.append(paired)
        changes.extend(dict(baseline=base, **row) for row in study.changes(paired))
    metrics, bins, class_bins, support = calibration_tables(data, priors)
    summary = study.summarize(data).merge(metrics.drop(columns="accuracy"),
                                          on=["batch", "method"], validate="one_to_one")
    return dict(trials=data, summary=summary, bins=bins, class_bins=class_bins, support=support,
                by_class=study.summarize(data, "label"), by_start=study.summarize(data, "start"),
                paired=pd.concat(pairs, ignore_index=True), changes=pd.DataFrame(changes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", choices=STARTS, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if RECALIBRATED_MODEL.prior.headways != SHARED.prior.headways:
        raise ValueError("The six headway points must stay fixed")
    if args.batch == "holdout":
        verify_profile(OUT/"profile.json")
    jobs = [(args.batch, start, case) for start in STARTS[args.batch]
            for case in cases(CASES_PER_REGIME, start)]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [row for group in pool.map(run_scenario, jobs) for row in group]
    if len(rows) != len(jobs)*len(METHODS):
        raise ValueError("Incomplete scenario triples")
    tables = reports(pd.DataFrame(rows))
    OUT.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(OUT/f"game_{args.batch}_{name}.csv", index=False)
    print(tables["summary"][["method", "n", "correct", "mean_confidence", "accuracy",
                             "calibration_error", "brier", "covered", "n0", "success",
                             "collisions", "abort_scenes", "speed", "jerk"]].to_string(index=False))


if __name__ == "__main__":
    main()
