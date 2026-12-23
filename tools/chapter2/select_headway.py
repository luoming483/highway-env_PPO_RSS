"""Development-only grid comparison. Run with python -m tools.chapter2.select_headway."""
from dataclasses import asdict
from itertools import product
import json

import numpy as np
import pandas as pd

from core.behavior import Belief, Following
from core.headway import DOMAIN, HeadwayModel, INTERVAL
from simulation.planning.highway import warmup
from simulation.planning.model import LENGTH
from tools.chapter2 import headway_grid as grid
from tools.chapter2.confidence import CALIBRATED
from tools.chapter2.validate_confidence import COHORTS
from tools.chapter3.coverage_study import BATCHES, cases

OUT = grid.ROOT / "runs/unified_headway"


def grids():
    """Two nodes per class. Class boundaries are fixed before any fitting."""
    limits = (DOMAIN[0], *grid.BOUNDARIES, DOMAIN[1])
    centers = tuple(round(lo + (hi-lo)*q, 6)
                    for lo, hi in zip(limits, limits[1:]) for q in (.25, .75))
    yield "midpoints", centers
    yield "archived", grid.GRIDS["six"]
    yield "paper", CALIBRATED.prior.headways
    # Keep a point near each side of the two classification boundaries.
    for start, short, long in product((.70, .75), (.05, .10), (.15, .20)):
        a, b = grid.BOUNDARIES
        nodes = (start, a-short, a+short, b-long, b+long, DOMAIN[1]-long)
        yield f"edge_{start:.2f}_{short:.2f}_{long:.2f}", tuple(round(x, 2) for x in nodes)


def candidates():
    """Compare the same nuisance parameters for every grid, including both old grids."""
    priors = {"equal": (1/6,)*6, "balanced": (.15,.15,.175,.175,.175,.175)}
    noise = {"fixed": (1.15, False), "vary": (.35, True)}
    for (name, points), (p, weights), speed, (s, (sigma, adaptive)) in product(
            grids(), priors.items(), (36., 40.), noise.items()):
        yield f"{name}_{p}_{speed:g}_{s}", HeadwayModel(
            Belief(points, weights), speed, sigma, use_variation=adaptive)


def highway_data(starts):
    truth, histories = [], []
    for start in starts:
        for case in cases(40, start):
            states = [Following(s.adjacent.v, s.front.v, s.front.s-s.adjacent.s-LENGTH)
                      for _, s in warmup(*case[2:])]
            histories.append(tuple((a, (b.speed-a.speed)/INTERVAL) for a,b in zip(states, states[1:])))
            truth.append(case[-1])
    return truth, histories


def evaluate(model, truth, histories):
    weights = np.array([model.estimate(h).weights for h in histories])
    frame = grid.classification(truth, weights, model.prior)
    scores = grid.scores(frame)
    for label, name in enumerate(grid.LABELS):
        subset = frame[frame.label == label]
        scores[name + "_recall"] = subset.correct.mean()
        scores[name + "_coverage"] = subset.covered.mean()
    return scores


def rank(results):
    # The smaller highway cohort gets equal weight, rather than being swamped by
    # the two large cohorts. Lower multiclass Brier score is better.
    summary = results.groupby("setting").agg(
        brier=("brier", "mean"), max_ece=("calibration_error", "max"),
        min_accuracy=("accuracy", "min"), min_coverage=("coverage85", "min"))
    eligible = (summary.min_accuracy >= .70) & (summary.min_coverage >= .85)
    if not eligible.any():
        raise ValueError("No setting met the accuracy and inclusion criteria")
    return summary.loc[eligible].sort_values(["brier", "max_ece"], kind="stable")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    profiles = dict(candidates())
    data = {law: grid.sample_data(*COHORTS["development"], linear=law == "linear")
            for law in ("idm", "linear")}
    data["highway"] = highway_data(BATCHES.values())
    records = []
    for name, model in profiles.items():
        for cohort, dataset in data.items():
            records.append(dict(setting=name, cohort=cohort, **evaluate(model, *dataset)))
    results = pd.DataFrame(records)
    results.to_csv(OUT/"selection_trials.csv", index=False)
    ranking = rank(results)
    ranking.to_csv(OUT/"selection_ranked.csv")
    winner = ranking.index[0]
    selection = dict(setting=winner, parameters=asdict(profiles[winner]), candidates=len(profiles),
                     eligible=len(ranking), sim_development=COHORTS["development"],
                     game_development=list(BATCHES.values()))
    (OUT/"selection.json").write_text(json.dumps(selection, indent=2), encoding="utf8")
    print(ranking.head(8).to_string())
    print(selection)


if __name__ == "__main__":
    main()
