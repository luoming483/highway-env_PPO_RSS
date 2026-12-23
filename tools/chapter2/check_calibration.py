"""Fixed six-node calibration, with the original Chapter 2 pass criteria.

Run development first. The holdout run verifies the locked profile and reads
the real data only for prediction errors. No real trajectory is a style label.
"""
import argparse
from dataclasses import asdict, replace
import json

import numpy as np
import pandas as pd

from core.behavior import Belief
from core.headway import INTERVAL, RECALIBRATED_MODEL, SHARED, WINDOW
from tools.chapter2 import headway_grid as grid
from tools.chapter2.confidence import CALIBRATED
from tools.chapter2.select_headway import highway_data
from tools.chapter2.unified_validation import following, cutins
from tools.chapter2.validate_confidence import accepted, diagnostics, settings
from tools.chapter3.unified_study import STARTS as PREVIOUS_STARTS

OUT = grid.ROOT / "runs/headway_calibration"
SEEDS = {"development": (452613,), "holdout": (613725, 613726)}
STARTS = {"development": PREVIOUS_STARTS["development"], "holdout": (1410000, 1510000)}
STRESS_SEED = 613727
CASES_PER_REGIME = 40
N = 12000


def profiles():
    """Finalists and one-block controls retained after development exploration."""
    new = RECALIBRATED_MODEL
    return {
        "shared": SHARED,
        "noise_only": replace(SHARED, sigma=new.sigma, variation_weight=new.variation_weight),
        "old_noise": replace(new, sigma=SHARED.sigma, variation_weight=SHARED.variation_weight),
        "old_prior": replace(new, prior=SHARED.prior),
        "old_speed": replace(new, speed=SHARED.speed),
        "old_braking": replace(new, braking=None),
        "old_cruise": replace(new, cruise_reference=SHARED.cruise_reference, cruise_limit=SHARED.cruise_limit),
        "lower_spread": replace(new, variation_weight=1.5),
        "higher_spread": replace(new, variation_weight=1.9),
        "equal_middle": replace(new, prior=Belief(new.prior.headways, (.1,.075,.175,.25,.2,.2))),
        "calibrated": new,
    }


def score(truth, histories, model):
    if model.prior.headways != SHARED.prior.headways:
        raise ValueError("Only fixed-grid models can be compared here")
    posterior = np.array([model.estimate(h).weights for h in histories])
    return grid.classification(truth, posterior, model.prior)


def class_metrics(frame):
    result = diagnostics(frame)
    for i, name in enumerate(grid.LABELS):
        actual = frame.label == i
        result[name+"_covered"] = frame.loc[actual, "covered"].mean()
        result[name+"_predicted_high_errors"] = int(((frame.predicted == i) & ~frame.correct
                                                     & (frame.confidence > .95)).sum())
    return result


def class_reliability(frame):
    """Score all three probabilities, including those that did not rank first."""
    tables = []
    for i, name in enumerate(grid.LABELS):
        p = frame[name]
        # Include 0 and 1, even with tiny floating-point normalization errors.
        bins = pd.cut(p.clip(0., 1.), np.linspace(0., 1., 11), labels=False, include_lowest=True)
        grouped = pd.DataFrame(dict(probability=p, observed=frame.label == i)).groupby(bins)
        table = grouped.agg(count=("observed", "size"), probability=("probability", "mean"),
                            frequency=("observed", "mean"))
        if table["count"].sum() != len(frame):
            raise ValueError("Missing class probabilities")
        table["gap"] = table.probability - table.frequency
        tables.append(table.rename_axis("bin_index").reset_index().assign(category=name))
    return pd.concat(tables, ignore_index=True)


def support_reliability(frame):
    """Compare the original probability retained by the game to observed coverage."""
    # Use the size chosen by credible_belief. Its output probabilities have
    # already been renormalized to one, so recover the mass from the input.
    probs = frame[list(grid.LABELS)].to_numpy()
    prefix = np.sort(probs, axis=1)[:, ::-1].cumsum(axis=1)
    mass = prefix[np.arange(len(frame)), frame["size"].to_numpy()-1]
    if np.any(mass < .85-1.e-12) or np.any(mass > 1.+1.e-12):
        raise ValueError("Unexpected retained mass")
    rows = frame.assign(mass=mass).groupby("size").agg(
        count=("covered", "size"), probability=("mass", "mean"), frequency=("covered", "mean"))
    rows["gap"] = rows.probability - rows.frequency
    return rows.reset_index()


def evaluate(batch, *, selected=None, seeds=None, out=OUT, candidate="calibrated"):
    if selected is None:
        selected = profiles() if batch == "development" else dict(shared=SHARED, calibrated=RECALIBRATED_MODEL)
    if seeds is None:
        seeds = SEEDS[batch]
    stats, bins, by_seed, class_bins, supports = [], [], [], [], []
    for law in ("idm", "linear"):
        frames = {name: [] for name in selected}
        for seed in seeds:
            truth, histories = grid.sample_data(N, seed, linear=law == "linear")
            for name, model in selected.items():
                frame = score(truth, histories, model)
                frames[name].append(frame)
                by_seed.append(dict(law=law, seed=seed, model=name, **class_metrics(frame)))
        for name, parts in frames.items():
            frame = pd.concat(parts, ignore_index=True)
            detail = class_reliability(frame)
            class_bins.append(detail.assign(law=law, model=name))
            supports.append(support_reliability(frame).assign(law=law, model=name))
            errors = {key+"_ece": np.average(part.gap.abs(), weights=part["count"])
                      for key, part in detail.groupby("category")}
            stats.append(dict(law=law, model=name, **class_metrics(frame), **errors))
            bins.append(grid.reliability(frame).assign(law=law, model=name))
    output = pd.DataFrame(stats)
    output["accepted"] = output.apply(accepted, axis=1)
    output.to_csv(out/f"{batch}_summary.csv", index=False)
    per_seed = pd.DataFrame(by_seed)
    per_seed["accepted"] = per_seed.apply(accepted, axis=1)
    per_seed.to_csv(out/f"{batch}_per_seed.csv", index=False)
    pd.concat(bins, ignore_index=True).to_csv(out/f"{batch}_bins.csv", index=False)
    pd.concat(class_bins, ignore_index=True).to_csv(out/f"{batch}_class_bins.csv", index=False)
    pd.concat(supports, ignore_index=True).to_csv(out/f"{batch}_support.csv", index=False)
    failed = per_seed[(per_seed.model == candidate) & ~per_seed.accepted]
    if not failed.empty:
        print("Calibrated profile missed at least one criterion in these groups:")
        print(failed[["law", "seed", "calibration_error", "gap90", "high_gap", "short_gap",
                      "middle_gap", "long_gap", "accuracy", "coverage85"]].to_string(index=False))
    print(output[["law","model","accuracy","coverage85","calibration_error","high_n",
                  "high_errors","high_gap","short_gap","middle_gap","long_gap","accepted"]]
          .round(4).to_string(index=False), flush=True)
    return output


def experiment():
    return dict(seeds=SEEDS, count_per_seed=N, game_starts=STARTS, cases_per_regime=CASES_PER_REGIME,
                stress_seed=STRESS_SEED, interval=INTERVAL, window=WINDOW, boundaries=grid.BOUNDARIES,
                previous=asdict(SHARED), selected=asdict(RECALIBRATED_MODEL))


def verify_profile(path):
    saved = json.loads(path.read_text(encoding="utf8"))
    for key, expected in json.loads(json.dumps(experiment())).items():
        if saved.get(key) != expected:
            raise ValueError(f"{key} differs from the development run")


def lock(results):
    # Record the complete shortlist, including settings that fail the original
    # calibration criteria. Highway scores do not offset overconfidence elsewhere.
    truth, histories = highway_data(STARTS["development"])
    rows = []
    for name, profile in profiles().items():
        checks = results[results.model == name]
        frame = score(truth, histories, profile)
        metrics = diagnostics(frame)
        rows.append(dict(model=name, both_pass=checks.accepted.all(),
                         worst_ece=checks.calibration_error.max(), brier=checks.brier.mean(),
                         game_accuracy=metrics["accuracy"], game_coverage=metrics["coverage85"],
                         game_ece=metrics["calibration_error"]))
    ranking = pd.DataFrame(rows).sort_values(["both_pass","worst_ece","brier"],
                                             ascending=[False,True,True])
    ranking.to_csv(OUT/"development_comparison.csv", index=False)
    print(ranking.round(4).to_string(index=False))
    best = ranking.iloc[0]
    if best.model != "calibrated" or not best.both_pass:
        raise ValueError("The fixed profile no longer wins the development comparison")
    (OUT/"profile.json").write_text(json.dumps(
        dict(**experiment(),
             development={k:asdict(v) for k,v in profiles().items()}), indent=2), encoding="utf8")


def stress():
    records = []
    for law in ("idm", "linear"):
        for duration, noise in ((3,.75),(5,.5),(5,1.0)):
            truth, histories = grid.sample_data(3000, STRESS_SEED, linear=law == "linear",
                                                duration=duration, noise=noise)
            for name, model in (("shared",SHARED), ("calibrated",RECALIBRATED_MODEL)):
                frame = score(truth,histories,model)
                records.append(dict(law=law,model=name,seconds=duration,noise=noise,**class_metrics(frame)))
    pd.DataFrame(records).to_csv(OUT/"sensitivity.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", choices=SEEDS, required=True)
    batch = parser.parse_args().batch
    OUT.mkdir(parents=True, exist_ok=True)
    if batch == "development":
        lock(evaluate(batch))
        return
    verify_profile(OUT/"profile.json")
    evaluate(batch)
    stress()
    models = dict(frozen_three=settings()["original"], paper=CALIBRATED, shared=SHARED,
                  calibrated=RECALIBRATED_MODEL)
    following(models, out=OUT, reference="shared")
    cutins(models, out=OUT, reference="shared")


if __name__ == "__main__":
    main()
