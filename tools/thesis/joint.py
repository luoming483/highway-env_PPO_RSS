"""Development selection and fresh, locked comparisons for the thesis chapters."""
import argparse
from dataclasses import asdict, replace
import json

import pandas as pd

from core.behavior import Belief
from core.headway import INTERVAL, WINDOW, RECALIBRATED_MODEL, SHARED, THESIS_MODEL
from simulation.planning.calibrated import calibration
from tools.chapter2 import check_calibration as checks
from tools.chapter2 import headway_grid as grid
from tools.chapter2.select_headway import highway_data
from tools.chapter2.unified_validation import archived_model, cutins, following
from tools.chapter2.validate_confidence import CALIBRATED, settings

OUT = grid.ROOT/"runs/thesis_joint"
PROFILE = OUT/"profile.json"
SEEDS = {"development": (452613, 8602300), "holdout": (8602401, 8602402)}
STARTS = {"development": checks.STARTS["development"], "holdout": (2410000, 2510000)}


def prior(counts):
    return Belief(SHARED.prior.headways, tuple(w/sum(counts) for w in counts))


def finalists():
    """Retain the previous two references, shortlisted fits and single-factor controls."""
    a = THESIS_MODEL
    b = replace(a, prior=prior((4, 2, 5, 15, 14, 13)), speed=(28., 32., 42., 40., 28., 30.),
                braking=(1.5, 5., 5., 2., 1., 3.), variation_weight=1.7)
    c = replace(a, prior=prior((4, 2, 5, 18, 21, 23)), speed=(28., 32., 42., 38., 26., 30.),
                braking=(1.5, 6., 6., 1.5, 1.5, 2.), variation_weight=2., cruise_limit=31.)
    return dict(shared=SHARED, calibrated=RECALIBRATED_MODEL, a=a, b=b, c=c,
                lower_prior=replace(a, prior=RECALIBRATED_MODEL.prior),
                prior_only=replace(RECALIBRATED_MODEL, prior=a.prior),
                old_brakes=replace(a, braking=RECALIBRATED_MODEL.braking),
                old_speed=replace(a, speed=RECALIBRATED_MODEL.speed),
                higher_recall=replace(c, prior=prior((4, 2, 5, 16, 18, 18)), sigma=.1, variation_weight=1.8))


def protocol():
    return dict(seeds=SEEDS, starts=STARTS, count_per_seed=checks.N, cases_per_regime=40,
                interval=INTERVAL, window=WINDOW, boundaries=grid.BOUNDARIES,
                previous=asdict(SHARED), response=calibration()["fit"],
                development={k: asdict(m) for k, m in finalists().items()})


def rank(results):
    """Retain the old calibration checks and guard against losing short-headway cases."""
    baseline = results[results.model == "calibrated"].set_index("law")
    truth, histories = highway_data(STARTS["development"])
    rows = []
    for name, model in finalists().items():
        part = results[results.model == name].set_index("law").loc[["idm", "linear"]]
        game = checks.class_metrics(checks.score(truth, histories, model))
        eligible = (part.accepted.all() and (part.short_recall >= baseline.loc[part.index].short_recall).all()
                    and game["short_recall"] >= .90 and game["accuracy"] >= .93
                    and game["coverage85"] >= .99)
        rows.append(dict(model=name, eligible=eligible, game_accuracy=game["accuracy"],
                         game_short_recall=game["short_recall"], game_coverage=game["coverage85"],
                         game_brier=game["brier"], idm_short=part.loc["idm", "short_recall"],
                         linear_short=part.loc["linear", "short_recall"],
                         worst_ece=part.calibration_error.max(),
                         mean_brier=(part.brier.sum()+game["brier"])/3))
    return pd.DataFrame(rows).sort_values(["eligible", "mean_brier", "worst_ece"],
                                          ascending=[False, True, True])


def lock():
    results = checks.evaluate("development", selected=finalists(), seeds=SEEDS["development"], out=OUT)
    ranked = rank(results)
    ranked.to_csv(OUT/"ranking.csv", index=False)
    print(ranked.round(4).to_string(index=False))
    best = ranked.iloc[0]
    if not best.eligible:
        raise ValueError("No finalist meets the development criteria")
    body = dict(**protocol(), winner=best.model, selected=asdict(finalists()[best.model]))
    content = json.dumps(body, indent=2)
    if PROFILE.exists() and PROFILE.read_text(encoding="utf8") != content:
        raise ValueError("Refusing to replace the profile used for the thesis")
    PROFILE.write_text(content, encoding="utf8")


def verified_model():
    saved = json.loads(PROFILE.read_text(encoding="utf8"))
    expected = json.loads(json.dumps(protocol()))
    if any(saved.get(k) != v for k,v in expected.items()):
        raise ValueError("The development settings changed")
    chosen = archived_model(saved["selected"])
    if chosen != finalists()[saved["winner"]] or chosen.prior.headways != SHARED.prior.headways:
        raise ValueError("The locked estimator changed")
    return chosen


def holdout():
    chosen = verified_model()
    models = dict(shared=SHARED, calibrated=RECALIBRATED_MODEL, thesis=chosen)
    checks.evaluate("holdout", selected=models, seeds=SEEDS["holdout"], out=OUT, candidate="thesis")
    replay = dict(frozen_three=settings()["original"], paper=CALIBRATED, **models)
    following(replay, out=OUT, reference="shared")
    cutins(replay, out=OUT, reference="shared")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", choices=SEEDS, required=True)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    lock() if args.batch == "development" else holdout()
