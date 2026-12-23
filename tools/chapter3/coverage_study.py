"""Paired full-horizon comparison of alternative uses of the same headway posterior."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd

from core.behavior import Belief, credible_belief
from simulation.planning.calibrated import calibration
from simulation.planning.highway import FIXED, PRIOR, OURS, run, warmup
from simulation.planning.world import measure
from tools.chapter3.run_experiment import OUT as FROZEN, cases

OUT = FROZEN.parent / "chapter3_coverage"
BATCHES = {"original": 50000, "replication": 210000}
COVERAGES = (70, 80, 85, 90, 95, 100)
VARIANTS = ("fixed", "prior", "map", "mean", *(f"c{x}" for x in COVERAGES))
REFERENCE = {"fixed": FIXED, "prior": PRIOR, "c85": OURS}


def map_headway(belief):
    # Stable ties follow the original grid order, as in credible_belief.
    h, _ = max(belief.items(), key=lambda pair: pair[1])
    return Belief((h,), (1.,))


def mean_headway(belief):
    return Belief((belief.mean,), (1.,))


def rule(name):
    if name in ("fixed", "prior"):
        return None
    if name == "map":
        return map_headway
    if name == "mean":
        return mean_headway
    if name not in VARIANTS:
        raise ValueError(name)
    return partial(credible_belief, coverage=int(name[1:])/100.)


def intent_label(maneuver, order, start):
    if not order:
        return "none"
    if maneuver == "KEEP":
        return "keep"
    return ("before" if order < 0 else "after") + ("_now" if start == 0 else "_later")


def trial(history, case, name, batch, directory):
    seed = case[1]
    method = REFERENCE.get(name, OURS)
    log = []
    result, rows = run(history, case[-1], method, calibration(), support_rule=rule(name), plan_log=log)
    trace = np.asarray(rows)
    if batch == "original" and name in REFERENCE:
        original = FROZEN/"traces"/f"{seed}_{method}.csv"
        np.testing.assert_allclose(trace, np.loadtxt(original, delimiter=",", skiprows=1),
                                   atol=1e-8, rtol=0., err_msg=str(original))
    check = measure(rows, subdivisions=20)
    _, belief, initial, maneuver, order, start, _ = log[0]
    intent = intent_label(maneuver, order, start)
    t = np.array([r[-1] for r in log])
    finished = result["status"] == "finished"
    result.pop("support0")  # The frozen metric counts the posterior, even for the fixed baseline.
    result.update(check._asdict(), safe=check.safe, finished=finished, success=finished and
                  result["completed"] and check.safe, variant=name, batch=batch, regime=case[0],
                  seed=seed, intent=intent, n0=len(initial.headways), h0="|".join(map(str, initial.headways)),
                  p_short=belief.weights[0], p_mid=belief.weights[1], p_long=belief.weights[2],
                  calls=len(t), mean_ms=t.mean(), first_ms=t[0])
    np.savez_compressed(directory/f"{seed}_{name}.npz", trace=trace, plan_ms=t,
                        posterior=[entry[1].weights for entry in log],
                        support_size=[len(entry[2].weights) for entry in log])
    return result


def run_case(job):
    batch, case, directory = job
    history = warmup(*case[2:])
    # Balance warm-cache and scheduling effects without changing the scenario RNG.
    order = np.random.default_rng(case[1]).permutation(len(VARIANTS))
    return [trial(history, case, VARIANTS[i], batch, directory) for i in order]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batch", choices=BATCHES, required=True)
    args = parser.parse_args()
    path = OUT/args.batch
    directory = path/"traces"
    directory.mkdir(parents=True, exist_ok=True)
    jobs = [(args.batch, case, directory) for case in cases(40, BATCHES[args.batch])]
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for group in pool.map(run_case, jobs):
            rows.extend(group)
            if len(rows) % 200 == 0:
                print(args.batch, len(rows), flush=True)
    data = pd.DataFrame(rows).sort_values(["seed", "variant"])
    data.to_csv(path/"trials.csv", index=False)
    data.loc[~data.finished, ["speed", "jerk"]] = np.nan
    print(data.groupby("variant")[["success", "speed", "jerk", "aborts", "n0"]].mean())


if __name__ == "__main__":
    main()
