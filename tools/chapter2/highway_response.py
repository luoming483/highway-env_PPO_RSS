"""Video-held-out diagnostics of response transfer, scale and headway information.

Bosch HEE data and derived records: Geiger & Straehle (AAAI 2021), CC BY-SA 4.0.
Only the training videos may contribute to scale or speed-conditioned weights.
"""
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from adapters.hee import records, paired_rows, extract
from core.behavior import Belief, Following
from core.cutin import ResponseFit
from tools.chapter2.calibrate_cutins import inputs
from tools.chapter2.causal_cutins import OUT, ROOT, source_model
from tools.extension.hee_scale import fit_scale
from tools.extension.hee_transfer import MAP_SHA

PATH = OUT/"hee"
ID = ["video", "rear", "leader", "frame", "length"]
PROBS = ["short", "middle", "long"]
RESPONSES = ["v_short", "v_middle", "v_long"]
STRICT_RESPONSES = ["new_short", "new_middle", "new_long"]


def features():
    directory = ROOT/"data/raw/hee"
    if hashlib.sha256((directory/"map.kml").read_bytes()).hexdigest() != MAP_SHA:
        raise ValueError("Unexpected HEE map")
    params = source_model()
    prior = Belief(**{k:tuple(v) for k,v in params["prior"].items()})
    if prior.headways != (.7, 1.3, 2.):
        raise ValueError("Unexpected time-headway grid")
    model = ResponseFit(**params["fit"])
    for video, rows in records(directory):
        pairs = paired_rows(rows)
        for length in (4., 4.8, 6.):
            windows = list(extract(pairs, length))
            samples = inputs(windows, prior, params["sigma"])
            for w, (s,b,a) in zip(windows, samples, strict=True):
                speeds = [model.speed(s, Belief((h,), (1.,)), a) for h in prior.headways]
                # The last history state is at frame f-13.5 (0.54 s before crossing).
                recent = s.speed-w.history[-1][0].speed
                yield dict(video=video, rear=w.vehicle, leader=w.leader, frame=w.frame,
                           length=length, cv=s.speed, lead_speed=s.lead_speed, gap=s.gap,
                           accel=a, recent=recent, target=w.target_speed, headway=b.mean,
                           **dict(zip(PROBS, b.weights)), **dict(zip(RESPONSES, speeds)),
                           prior=model.speed(s,prior,a), posterior=model.speed(s,b,a))
        print("processed video", video, flush=True)


def speed_control(train, test, columns=RESPONSES):
    """Replace each individual belief with a training population at similar speed.

    Fixed 1 m/s Gaussian bandwidth. The held-out event keeps its own kinematics
    and acceleration history in every conditional response.
    """
    diff = test.cv.to_numpy()[:, None] - train.cv.to_numpy()
    logits = -.5*diff**2
    weights = np.exp(logits-logits.max(axis=1, keepdims=True))
    mass = weights@train[PROBS].to_numpy()/weights.sum(axis=1, keepdims=True)
    return (mass*test[columns].to_numpy()).sum(axis=1)


def apply_transfer(data, params):
    """Use the refit from US-101. HEE positions are already available at crossing."""
    fit = ResponseFit(**params["fit"])
    prior = Belief(**{k:tuple(v) for k,v in params["prior"].items()})
    frozen = source_model()
    if params["prior"] != frozen["prior"] or params["sigma"] != frozen["sigma"]:
        raise ValueError("Rebuild posterior features for a changed inference model")
    result = data.copy()
    result[STRICT_RESPONSES] = [[fit.speed(Following(r.cv, r.lead_speed, r.gap),
                                           Belief((h,), (1.,)), r.accel) for h in prior.headways]
                                for r in data.itertuples()]
    speeds = result[STRICT_RESPONSES].to_numpy()
    result["transfer"] = (speeds*result[PROBS].to_numpy()).sum(axis=1)
    result["transfer_prior"] = speeds@np.asarray(prior.weights)
    return result


def recent_fit(train):
    """Fit a bounded correction for recent speed change, using training labels only."""
    x = np.column_stack([train.transfer-train.cv, train.recent])
    y = (train.target-train.cv).to_numpy()
    result = least_squares(lambda z: x@z-y, [.25, 0.], loss="soft_l1", f_scale=.05,
                           bounds=([0.,-1.],[1.,1.]))
    if not result.success:
        raise ValueError(result.message)
    return result.x


def inner_calibration(train):
    """Inner video splits for empirical errors and a separately tuned speed control."""
    change = (train.transfer-train.cv).to_numpy()
    observed = (train.target-train.cv).to_numpy()
    residual = np.empty(len(train))
    population = np.empty(len(train))
    for video in train.video.unique():
        held = train.video.eq(video).to_numpy()
        k = fit_scale(change[~held], observed[~held])
        residual[held] = observed[held]-k*change[held]
        test = train.loc[held]
        population[held] = speed_control(train.loc[~held], test, STRICT_RESPONSES)-test.cv
    lower, upper = np.quantile(residual, [.05, .95])
    return lower, upper, fit_scale(population, observed)


def leave_video_out(data):
    if (data.video.nunique() < 3 or data.length.nunique() != 1 or data[ID].isna().any().any()
            or data.duplicated(ID).any()):
        raise ValueError("Expected unique events from at least three videos and one assumed length")
    folds, outputs = [], []
    for video in sorted(data.video.unique()):
        held = data.video.eq(video)
        train = data.loc[~held]
        test = data.loc[held].copy()
        y = (train.target-train.cv).to_numpy()
        change = (train.posterior-train.cv).to_numpy()
        scale = fit_scale(change, y)
        prior_scale = fit_scale((train.prior-train.cv).to_numpy(), y)
        slower = change < 0
        split = [fit_scale(change[m], y[m]) if m.any() else scale for m in (slower, ~slower)]
        delta = test.posterior-test.cv
        test["adjusted"] = test.cv+scale*delta
        test["split"] = test.cv+np.where(delta<0, *split)*delta
        test["adjusted_prior"] = test.cv+prior_scale*(test.prior-test.cv)
        test["same_scale_prior"] = test.cv+scale*(test.prior-test.cv)
        test["speed_control"] = test.cv+scale*(speed_control(train, test)-test.cv)
        k = fit_scale((train.transfer-train.cv).to_numpy(), y)
        test["corrected"] = test.cv+k*(test.transfer-test.cv)
        # A probability-weighted mean cannot leave the conditional speed envelope.
        test["raw_min"] = test[STRICT_RESPONSES].min(axis=1)
        test["raw_max"] = test[STRICT_RESPONSES].max(axis=1)
        for bound in ("min", "max"):
            test["scaled_"+bound] = test.cv+k*(test["raw_"+bound]-test.cv)
        lower, upper, population_k = inner_calibration(train)
        prior_k = fit_scale((train.transfer_prior-train.cv).to_numpy(), y)
        test["lower"] = np.maximum(0., test.corrected+lower)
        test["upper"] = np.maximum(0., test.corrected+upper)
        test["corrected_prior"] = test.cv+k*(test.transfer_prior-test.cv)
        population_delta = speed_control(train,test,STRICT_RESPONSES)-test.cv
        test["corrected_speed"] = test.cv+k*population_delta
        test["tuned_speed"] = test.cv+population_k*population_delta
        test["tuned_prior"] = test.cv+prior_k*(test.transfer_prior-test.cv)
        strength, trend = recent_fit(train)
        test["recent_model"] = np.maximum(0.,test.cv+strength*(test.transfer-test.cv)+trend*test.recent)
        folds.append(dict(video=video, length=test.length.iloc[0], train=len(train), test=len(test),
                          training_videos="|".join(map(str, sorted(train.video.unique()))),
                          scale=scale, prior_scale=prior_scale, negative=split[0], positive=split[1],
                          corrected_scale=k, strength=strength, trend=trend,
                          residual_p05=lower, residual_p95=upper, tuned_speed_scale=population_k,
                          tuned_prior_scale=prior_k))
        outputs.append(test)
    return pd.concat(outputs).sort_index(), folds


def compare(group, subset, model, baseline):
    # Preserve the dependency among events within each held-out video.
    err = group[model]-group.target
    ref = group[baseline]-group.target
    delta = err.abs()-ref.abs()
    by_video = delta.groupby(group.video).agg(["sum","size"])
    draw = np.random.default_rng(20261218).integers(len(by_video),size=(10000,len(by_video)))
    means = by_video["sum"].to_numpy()[draw].sum(1)/by_video["size"].to_numpy()[draw].sum(1)
    lo,hi = np.quantile(means,[.025,.975])
    return dict(length=group.length.iloc[0], subset=subset, events=len(group), videos=len(by_video),
                model=model, reference=baseline, mae=err.abs().mean(), reference_mae=ref.abs().mean(),
                rmse=np.sqrt((err**2).mean()), bias=err.mean(), delta=delta.mean(),
                low=lo, high=hi, videos_improved=(by_video["sum"]<0).sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse", action="store_true", help="Reuse previously extracted features")
    args = parser.parse_args()
    PATH.mkdir(parents=True, exist_ok=True)
    cache = PATH/"features.csv"
    if not args.reuse:
        pd.DataFrame(features()).to_csv(cache,index=False)
    data = pd.read_csv(cache)
    if data.duplicated(["length","video","rear"]).any():
        raise ValueError("Repeated rear vehicle: aggregate per vehicle before scoring")
    strict = json.loads((OUT/"us101/causal_fit.json").read_text(encoding="utf8"))
    data = apply_transfer(data, strict)
    all_rows, folds, results, bands, envelopes = [], [], [], [], []
    for length, frame in data.groupby("length"):
        rows, log = leave_video_out(frame)
        all_rows.append(rows)
        folds.extend(log)
        speed = rows[rows.cv.between(25.5,29.5)]
        for label, group in (("all",rows), ("speed",speed),
                             ("predicted_slow",speed[speed.posterior<speed.cv]),
                             ("predicted_fast",speed[speed.posterior>=speed.cv]),
                             ("actual_slow",speed[speed.target-speed.cv<-.5]),
                             ("actual_fast",speed[speed.target-speed.cv>.5])):
            if group.empty:
                continue
            covered = group.target.between(group.lower, group.upper)
            for stage in ("raw", "scaled"):
                minimum, maximum = group[stage+"_min"], group[stage+"_max"]
                # Post-hoc feasibility diagnostic only. Does not select a model.
                envelopes.append(dict(length=length, subset=label, stage=stage, events=len(group),
                                      below=(group.target < minimum).sum(), above=(group.target > maximum).sum(),
                                      no_decrease=(minimum >= group.cv).sum(),
                                      cannot_drop_over_half=(minimum >= group.cv-.5).sum(),
                                      minimum_possible_mae=((minimum-group.target).clip(lower=0)
                                                            +(group.target-maximum).clip(lower=0)).mean()))
            bands.append(dict(length=length, subset=label, events=len(group), videos=group.video.nunique(),
                              covered=covered.sum(), coverage=covered.mean(),
                              below=(group.target < group.lower).sum(), above=(group.target > group.upper).sum(),
                              mean_width=(group.upper-group.lower).mean()))
            for name, reference in (("posterior","cv"), ("transfer","cv"), ("adjusted","cv"),
                                    ("adjusted","adjusted_prior"), ("adjusted","same_scale_prior"),
                                    ("adjusted","speed_control"), ("split","adjusted"),
                                    ("corrected","cv"), ("corrected","adjusted"),
                                    ("corrected","corrected_prior"), ("corrected","corrected_speed"),
                                    ("corrected","tuned_prior"), ("corrected","tuned_speed"),
                                    ("recent_model","corrected")):
                results.append(compare(group,label,name,reference))
    predictions = pd.concat(all_rows)
    frozen = ROOT/"runs/robust_v2/hee/predictions.csv"
    if frozen.is_file():
        old = pd.read_csv(frozen).rename(columns={"assumed_length":"length","adjusted_posterior":"adjusted"})
        cols = ["cv","target","posterior","prior","adjusted","adjusted_prior"]
        a,b = (frame.set_index(ID).sort_index() for frame in (old, predictions))
        pd.testing.assert_index_equal(a.index, b.index)
        np.testing.assert_allclose(a[cols],b[cols],rtol=0,atol=1e-8)
    predictions.to_csv(PATH/"predictions.csv",index=False)
    pd.DataFrame(envelopes).to_csv(PATH/"style_limits.csv", index=False)
    pd.DataFrame(bands).to_csv(PATH/"speed_ranges.csv", index=False)
    signals = []
    for length, rows in predictions.groupby("length"):
        for subset, group in (("all",rows), ("speed",rows[rows.cv.between(25.5,29.5)])):
            actual = group.target-group.cv < -.5
            for model in ("posterior","adjusted","corrected","recent_model"):
                for threshold in (0., -.5):
                    prediction = group[model]-group.cv < threshold
                    signals.append(dict(length=length, subset=subset, model=model, cutoff=threshold,
                                        hits=(actual & prediction).sum(), missed=(actual & ~prediction).sum(),
                                        other_flagged=(~actual & prediction).sum(),
                                        other_unflagged=(~actual & ~prediction).sum()))
    pd.DataFrame(signals).to_csv(PATH/"deceleration.csv", index=False)
    # Export only after scoring. This full-sample coefficient is never used for validation.
    nominal = data[data.length.eq(4.8)]
    k = fit_scale((nominal.transfer-nominal.cv).to_numpy(), (nominal.target-nominal.cv).to_numpy())
    export = dict(strict, speed_change_scale=k, source="HEE", assumed_length=4.8,
                  events=len(nominal), use="research only, full sample, not held-out scores")
    (PATH/"candidate.json").write_text(json.dumps(export, indent=2, allow_nan=False), encoding="utf8")
    pd.DataFrame(folds).to_csv(PATH/"folds.csv",index=False)
    summary = pd.DataFrame(results)
    summary.to_csv(PATH/"summary.csv",index=False)
    print(summary[(summary.length==4.8)&(summary.subset=="speed")].round(5).to_string(index=False))


if __name__=="__main__":
    main()
