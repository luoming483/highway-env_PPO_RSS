"""Chapter 2 only. Recheck the fixed Bayesian parameters against archived baselines."""
import json
from dataclasses import asdict, replace

import numpy as np
import pandas as pd

from core.behavior import Belief
from core.cutin import ResponseFit
from tools.chapter2 import headway_grid as grid
from tools.chapter2.confidence import CALIBRATED, NOISE_1, NOISE_1_5, THREE_SECONDS, Parameters, estimate
from tools.chapter2.synthetic_following import synthetic

RESULTS = grid.ROOT / "runs/chapter2_confidence"
# Use the old cohort for regression only. No parameter selection on the fresh cohort.
COHORTS = {"development": (3000, 73010), "replay": (2000, 261219), "fresh": (12000, 73199)}


def settings():
    saved = json.loads((grid.DEST / "selection.json").read_text(encoding="utf8"))
    if tuple(saved["boundaries"]) != grid.BOUNDARIES or saved["revision"] != grid.REVISION:
        raise ValueError("Unexpected headway labels or US-101 revision")

    def frozen(name):
        data = saved["priors"][name]
        return Parameters(Belief(tuple(data["headways"]), tuple(data["weights"])), .75)

    original = frozen("original")
    return dict(original=original, six=frozen("six"), noise_only=replace(original, sigma=1.5),
                calibrated=CALIBRATED)


def diagnostics(frame):
    stats = grid.scores(frame)
    stats["gap"] = stats["mean_confidence"] - stats["accuracy"]
    stats["high_gap"] = stats["high_confidence"] - stats["high_accuracy"]
    stats["high_errors"] = int(((frame.confidence > .95) & ~frame.correct).sum())
    sub = frame[frame.confidence > .90]
    stats["gap90"] = sub.confidence.mean() - sub.correct.mean()
    for i, label in enumerate(grid.LABELS):
        chosen = frame[frame.predicted == i]
        stats[label + "_n"] = len(chosen)
        stats[label + "_gap"] = chosen.confidence.mean() - chosen.correct.mean()
        stats[label + "_recall"] = frame.loc[frame.label == i, "correct"].mean()
    return stats


def accepted(row):
    """One-sided excess checks plus absolute bin errors. Empty groups cannot pass."""
    return (row.calibration_error <= .05 and row.high_n >= 100
            and row.high_gap <= .05 and row.gap90 <= .05
            and all(row[label+"_n"] >= 100 and row[label+"_gap"] <= .05 for label in grid.LABELS)
            and row.coverage85 >= .85 and row.accuracy >= .70)


def simulations(configs):
    results, bins = [], []
    for cohort, (n, seed) in COHORTS.items():
        for law in ("idm", "linear"):
            truth, history = grid.sample_data(n, seed, linear=law == "linear")
            for name, cfg in configs.items():
                weights = np.array([estimate(h, parameters=cfg).weights for h in history])
                frame = grid.classification(truth, weights, cfg.prior)
                tag = dict(cohort=cohort, seed=seed, law=law, model=name)
                results.append(dict(**tag, **diagnostics(frame)))
                bins.append(grid.reliability(frame).assign(**tag))
    pd.concat(bins).to_csv(RESULTS / "bins.csv", index=False)
    summary = pd.DataFrame(results)
    summary.to_csv(RESULTS / "summary.csv", index=False)
    print(summary[["cohort", "law", "model", "accuracy", "calibration_error", "high_n",
                   "high_gap", "coverage85"]].round(4).to_string(index=False), flush=True)
    return summary


def sensitivity():
    """Pair cases and disturbances across observation noise and window lengths."""
    records = []
    for law in ("idm", "linear"):
        cases = list(synthetic(6000, 73217, linear=law == "linear"))
        truth = [h for h, _, _, _ in cases]
        for duration, noise in ((3, .75), (5, .25), (5, .50), (5, .75), (5, 1.), (5, 1.5)):
            history = [[(s, a+noise*z) for s, a, z in window[-2*duration:]]
                       for _, _, _, window in cases]
            profiles = {"standard": CALIBRATED}
            if duration == 3:
                profiles["three_seconds"] = THREE_SECONDS
            if noise == 1.:
                profiles["noise_1"] = NOISE_1
            if noise == 1.5:
                profiles["noise_1_5"] = NOISE_1_5
            for name, cfg in profiles.items():
                weights = np.array([estimate(h, parameters=cfg).weights for h in history])
                frame = grid.classification(truth, weights, cfg.prior)
                records.append(dict(law=law, seed=73217, duration=duration, noise=noise,
                                    model=name, **diagnostics(frame)))
    pd.DataFrame(records).to_csv(RESULTS / "sensitivity.csv", index=False)


def following(configs):
    rows, states, history = grid.load_windows("test")
    speeds = grid.conditional_speeds(states, {k: cfg.prior for k, cfg in configs.items()})
    results = []
    for name, cfg in configs.items():
        frame = grid.follow(rows, history, speeds, **cfg.arguments())
        error = grid.vehicle_error(frame)
        if name == "original":
            ref = error
        results.append(dict(model=name, windows=len(rows), vehicles=len(error),
                            mae=error.mean(), prior_mae=grid.vehicle_error(frame, "prior").mean(),
                            **grid.mean_ci(error-ref), **grid.consistency(frame)))
    pd.DataFrame(results).to_csv(RESULTS / "following.csv", index=False)


def cutins(configs):
    fit = ResponseFit(**json.loads((grid.OUT / "us101/causal_fit.json").read_text(encoding="utf8"))["fit"])
    results = []
    for source in ("cutin", "hee"):
        rows, states, histories = grid.cutin_data(source)
        for name, cfg in configs.items():
            rows[name] = [
                fit.speed(s, cfg.estimate(h), recent, lead, shortfall_only=True, interaction_scale=k)
                for s, h, recent, lead, k in zip(states, histories, rows.recent,
                                                 rows.lead_accel, rows.scale, strict=True)]
            if name == "original":
                np.testing.assert_allclose(rows.original, rows.reference, rtol=0., atol=1.e-8)
            if source == "hee":
                for subset, group in (("all", rows), ("speed", rows[rows.cv.between(25.5, 29.5)])):
                    results.append(dict(source=source, **grid.compare(group, subset, name, "original")))
            else:
                error = grid.vehicle_error(rows, name)
                results.append(dict(source="us101", subset="all", model=name, events=len(rows),
                                    vehicles=len(error), mae=error.mean(),
                                    **grid.mean_ci(error-grid.vehicle_error(rows, "original"))))
    pd.DataFrame(results).to_csv(RESULTS / "cutins.csv", index=False)


def main():
    RESULTS.mkdir(exist_ok=True, parents=True)
    configs = settings()
    profiles = dict(configs, three_seconds=THREE_SECONDS, noise_1=NOISE_1, noise_1_5=NOISE_1_5)
    (RESULTS / "parameters.json").write_text(
        json.dumps({name: asdict(cfg) for name, cfg in profiles.items()}, indent=2), encoding="utf8")
    summary = simulations(configs)
    following(configs)
    cutins(configs)
    sensitivity()
    fresh = summary[(summary.cohort == "fresh") & (summary.model == "calibrated")]
    if set(fresh.law) != {"idm", "linear"} or not fresh.apply(accepted, axis=1).all():
        raise SystemExit("Fresh calibration checks failed")


if __name__ == "__main__":
    main()
