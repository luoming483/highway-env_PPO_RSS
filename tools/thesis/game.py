"""Paired four-car study. Keep priors, posterior and the two historical references distinct."""
import argparse
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from core.behavior import Belief
from core.headway import RECALIBRATED_MODEL, SHARED, THESIS_MODEL
from simulation.planning import highway as hw
from tools.chapter3.calibration_check import reports
from tools.chapter3.run_experiment import cases
from tools.chapter3.unified_study import trial
from tools.thesis.joint import OUT, STARTS, verified_model

ESTIMATORS = {hw.OURS: None, hw.UNIFIED: SHARED, hw.RECALIBRATED: RECALIBRATED_MODEL,
              hw.THESIS_PRIOR: THESIS_MODEL, hw.THESIS: THESIS_MODEL}


def run_case(job):
    batch, start, case = job
    history = hw.warmup(*case[2:])
    methods = tuple(ESTIMATORS)
    shift = case[1] % len(methods)
    return [trial(batch, start, case, history, method, estimator=ESTIMATORS[method])
            for method in methods[shift:]+methods[:shift]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", choices=STARTS, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if verified_model() != THESIS_MODEL:
        raise ValueError("The estimator must be the one selected in Chapter 2")
    jobs = [(args.batch, start, case) for start in STARTS[args.batch] for case in cases(40, start)]
    with ProcessPoolExecutor(args.workers) as pool:
        data = pd.DataFrame(row for group in pool.map(run_case, jobs) for row in group)
    if len(data) != len(jobs)*len(ESTIMATORS):
        raise ValueError("Incomplete matched experiments")
    priors = {name: model.prior if model else Belief() for name, model in ESTIMATORS.items()}
    tables = reports(data, priors=priors)
    for name, frame in tables.items():
        frame.to_csv(OUT/f"game_{args.batch}_{name}.csv", index=False)
    print(tables["summary"][["method", "correct", "covered", "n0", "success", "collisions", "min_gap",
                             "min_ttc", "abort_scenes", "speed", "jerk", "calibration_error", "brier"]]
          .round(4).to_string(index=False))


if __name__ == "__main__":
    main()
