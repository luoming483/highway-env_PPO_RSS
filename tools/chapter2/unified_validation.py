"""Independent synthetic check and real-data replay with the locked Chapter 2/3 estimator.

Run after tools.chapter2.select_headway. The real trajectories have already been
reported in the earlier thesis, so they are replications, not new holdout subjects.
"""
from dataclasses import asdict, replace
import json

import numpy as np
import pandas as pd

from core.behavior import Belief, group_headways
from core.cutin import US101_RESPONSE
from core.headway import HeadwayModel, SHARED, cruise_fraction
from tools.chapter2 import headway_grid as grid
from tools.chapter2.confidence import CALIBRATED
from tools.chapter2.select_headway import OUT, evaluate, highway_data
from tools.chapter2.thesis_checks import observed_path, path
from tools.chapter2.validate_confidence import settings
from tools.chapter3.unified_study import STARTS

HOLDOUT = (12000, 492601)


def profiles():
    """One change at a time, plus the two published controls."""
    return dict(
        frozen_three=settings()["original"], paper=CALIBRATED,
        same_three=replace(SHARED, prior=group_headways(SHARED.prior)),
        old_nodes=replace(SHARED, prior=Belief(CALIBRATED.prior.headways, SHARED.prior.weights)),
        fixed_speed=replace(SHARED, correct_speed=False),
        fixed_sigma=replace(SHARED, use_variation=False, sigma=1.15),
        shared=SHARED,
    )


def classifications(models):
    results = []

    def check(law, truth, histories, selected):
        correction = np.array([cruise_fraction(h[-1][0]) for h in histories])
        for name in selected:
            result = evaluate(models[name], truth, histories)
            results.append(dict(cohort=law, model=name, **result,
                                full_correction_share=(correction == 1).mean(),
                                mean_correction=correction.mean()))
    for law in ("idm", "linear"):
        truth, histories = grid.sample_data(*HOLDOUT, linear=law == "linear")
        check(law, truth, histories, models)
    truth, histories = highway_data(STARTS["holdout"])
    check("highway", truth, histories, ("paper", "same_three", "old_nodes", "fixed_speed",
                                        "fixed_sigma", "shared"))
    # Separate sensitivity check: same highway states, noise on measured acceleration only.
    rng = np.random.default_rng(127331)
    noisy = [tuple((s, a + rng.normal(0., .75)) for s,a in h) for h in histories]
    check("highway_noisy", truth, noisy, ("paper", "same_three", "shared"))
    frame = pd.DataFrame(results)
    frame.to_csv(OUT/"identification.csv", index=False)
    print(frame[["cohort","model","accuracy","coverage85","mean_set_size","short_recall",
                 "brier","calibration_error"]].round(4).to_string(index=False), flush=True)


def following(models, *, out=OUT, reference="paper"):
    rows, states, histories = grid.load_windows("test")
    positions = observed_path(rows)[:, -1]
    endpoints = {}
    errors = {}
    for name, model in models.items():
        weights = np.array([model.estimate(h).weights for h in histories])
        for h in model.prior.headways:
            if h not in endpoints:
                endpoints[h] = np.array([path(s, h)[-1] for s in states])
        curves = np.stack([endpoints[h] for h in model.prior.headways], axis=1)
        forecasts = {name: weights}
        if name in ("shared", "calibrated", "thesis"):
            forecasts[name+"_prior"] = np.broadcast_to(model.prior.weights, weights.shape)
        for label, probs in forecasts.items():
            x, v = (curves*probs[:, :, None]).sum(1).T
            frame = pd.DataFrame(dict(speed=abs(v-rows.observed), displacement=abs(x-positions)))
            errors[label] = frame.groupby(rows.vehicle).mean()
    results = []
    for label, e in errors.items():
        for metric in ("speed", "displacement"):
            results.append(dict(model=label, metric=metric, windows=len(rows), vehicles=len(e),
                                mae=e[metric].mean(), **grid.mean_ci(e[metric]-errors[reference][metric])))
    pd.DataFrame(results).to_csv(out/"following.csv", index=False)


def cutins(models, *, out=OUT, reference="paper"):
    source_fit = json.loads((grid.OUT/"us101/causal_fit.json").read_text(encoding="utf8"))["fit"]
    if asdict(US101_RESPONSE) != source_fit:
        raise ValueError("The causal response fit differs from the pinned experiment")
    results, exposure = [], []
    for source in ("cutin", "hee"):
        rows, states, histories = grid.cutin_data(source)
        weights = np.array([cruise_fraction(h[-1][0]) for h in histories])
        groups = {"none": weights == 0., "partial": (weights > 0.) & (weights < 1.), "full": weights == 1.}
        for name, model in models.items():
            rows[name] = [US101_RESPONSE.speed(s, model.estimate(h), recent, lead,
                         shortfall_only=True, interaction_scale=scale)
                         for s,h,recent,lead,scale in zip(states, histories, rows.recent,
                                                        rows.lead_accel, rows.scale, strict=True)]
        np.testing.assert_allclose(rows.frozen_three, rows.reference, rtol=0., atol=1.e-8)
        for group, mask in groups.items():
            if not mask.any():
                continue
            columns = [name for name in ("paper", "shared", "calibrated", "thesis") if name in models]
            errors = rows.loc[mask, columns].sub(rows.target[mask], axis=0).abs()
            exposure.append(dict(source=source, correction=group, events=mask.sum(),
                                 **{name+"_mae": errors[name].mean() for name in columns}))
        for name in models:
            if source == "hee":
                results.append(dict(source=source, **grid.compare(rows, "all", name, reference)))
            else:
                error = grid.vehicle_error(rows, name)
                results.append(dict(source="us101", model=name, events=len(rows),
                                    vehicles=len(error), mae=error.mean(),
                                    **grid.mean_ci(error-grid.vehicle_error(rows, reference))))
    pd.DataFrame(results).to_csv(out/"cutins.csv", index=False)
    pd.DataFrame(exposure).to_csv(out/"cutin_speed_correction.csv", index=False)


def archived_model(parameters):
    """Missing fields in the original selection use the frozen scalar defaults."""
    raw = dict(parameters)
    raw["prior"] = Belief(**{k: tuple(v) for k, v in raw["prior"].items()})
    for key in ("speed", "braking"):
        if isinstance(raw.get(key), list):
            raw[key] = tuple(raw[key])
    return HeadwayModel(**raw)


def main():
    selection = json.loads((OUT/"selection.json").read_text(encoding="utf8"))
    if archived_model(selection["parameters"]) != SHARED:
        raise ValueError("Check the development choice against core.headway.SHARED")
    models = profiles()
    classifications(models)
    controls = {k: models[k] for k in ("frozen_three","paper","same_three","old_nodes","shared")}
    following(controls)
    cutins(controls)


if __name__ == "__main__":
    main()
