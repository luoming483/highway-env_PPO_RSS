"""Check pre-existing braking during the reaction delay, with the frozen posterior.

HEE derived results: Geiger & Straehle (AAAI 2021), CC BY-SA 4.0.
Run after relative_response. No controller parameters are updated.
"""
from dataclasses import asdict, replace
import hashlib
import json

import numpy as np
import pandas as pd

from adapters import hee, ngsim
from core.behavior import Belief, Following, infer
from core.cutin import HORIZON, ResponseFit, sustained_deceleration
from tools.chapter2.causal_cutins import KEYS, ROOT, OUT, compare as vehicle_compare
from tools.chapter2.fetch_us101 import acquire, REVISION
from tools.chapter2.highway_response import ID, PROBS, MAP_SHA, compare, speed_control
from tools.chapter2.relative_response import DEST as PREVIOUS
from tools.extension.hee_scale import fit_scale

DEST = ROOT/"runs/chapter2_inertia"
METHODS = ("baseline", "latest", "sustained", "style", "combined")


def intervals(window, elapsed):
    # The last stored acceleration overlaps the newest speed difference.
    # Use the two adjacent intervals BEFORE its start, not the overlapping one.
    history = window.history
    return dict(earlier=history[-3][1], previous=history[-2][1],
                recent_accel=(window.current.speed-history[-1][0].speed)/elapsed)


def paired(archive, features, keys):
    a, b = (df.set_index(keys).sort_index() for df in (archive, features))
    if not a.index.is_unique or not b.index.is_unique:
        raise ValueError("Ambiguous event")
    pd.testing.assert_index_equal(a.index, b.index)
    return a.join(b).reset_index()


def extract_hee():
    directory = ROOT/"data/raw/hee"
    if hashlib.sha256((directory/"map.kml").read_bytes()).hexdigest() != MAP_SHA:
        raise ValueError("Unexpected HEE map")
    archived = pd.read_csv(PREVIOUS/"hee_predictions.csv")
    features = []
    for video, tracks in hee.records(directory):
        pairs = hee.paired_rows(tracks)
        for length in sorted(archived.length.unique()):
            for w in hee.extract(pairs, length):
                features.append(dict(video=video, rear=w.vehicle, leader=w.leader, frame=w.frame,
                                     length=length, **intervals(w, .54)))
    data = paired(archived, pd.DataFrame(features), ID)
    np.testing.assert_allclose(data.recent_accel*.54, data.recent, rtol=0, atol=1.e-9)
    return data


def extract_us(prior, sigma):
    train, dev, test = acquire().values()
    for previous, file, split in ((train, dev, "development"), (dev, test, "predictions")):
        boundary = pd.read_csv(previous, usecols=["Global_Time"]).Global_Time.max()
        raw = ngsim.after_boundary(pd.read_csv(file, usecols=ngsim.COLUMNS), boundary)
        features = []
        for w in ngsim.cut_ins(raw, causal=True):
            b = infer(w.history, prior, sigma)
            features.append(dict(vehicle=w.vehicle, leader=w.leader, frame=w.frame, gap=w.current.gap,
                                 **dict(zip(PROBS, b.weights, strict=True)), **intervals(w, .6)))
        data = paired(pd.read_csv(PREVIOUS/f"us101_{split}.csv"), pd.DataFrame(features), KEYS)
        # Preserve the US-101 input convention selected in the previous study.
        data["lead_accel"] = 0.
        yield split, data


def parameters():
    params = json.loads((OUT/"us101/causal_fit.json").read_text(encoding="utf8"))
    if params["revision"] != REVISION or params["horizon"] != HORIZON:
        raise ValueError("Unexpected calibration")
    prior = Belief(**{k: tuple(v) for k, v in params["prior"].items()})
    if prior.headways != (.7, 1.3, 2.):
        raise ValueError("Unexpected headway grid")
    return ResponseFit(**params["fit"]), prior, params["sigma"]


def rebuild():
    DEST.mkdir(exist_ok=True, parents=True)
    _, prior, sigma = parameters()
    extract_hee().to_csv(DEST/"hee_inputs.csv", index=False)
    for label, frame in extract_us(prior, sigma):
        frame.to_csv(DEST/f"us101_{label}_inputs.csv", index=False)


def motion(row, method):
    if method == "latest":
        return min(0., row.recent_accel)
    if method in ("sustained", "combined"):
        return sustained_deceleration(row.earlier, row.previous, row.recent_accel)
    if method not in ("baseline", "style"):
        raise ValueError(method)
    return 0.


def response_models(fit, prior, method):
    """Optional scaling of the gap residual by headway / middle grid point."""
    if method not in METHODS:
        raise ValueError(method)
    return [replace(fit, gap_weight=fit.gap_weight*(h/prior.headways[1])**2)
            if method in ("style", "combined") else fit for h in prior.headways]


def components(data, fit, prior, method):
    """Unscaled per-headway speeds and rear-only motion, excluding future labels."""
    hypotheses = [Belief((h,), (1.,)) for h in prior.headways]
    models = response_models(fit, prior, method)
    anchor, speeds = [], []
    for row in data.itertuples():
        state = Following(row.cv, row.lead_speed, row.gap)
        delay = motion(row, method)
        anchor.append(fit.speed(state, prior, row.recent_accel, row.lead_accel, shortfall_only=True,
                                interaction_scale=0., delay_accel=delay))
        speeds.append([model.speed(state, belief, row.recent_accel, row.lead_accel,
                                   shortfall_only=True, delay_accel=delay)
                       for model, belief in zip(models, hypotheses, strict=True)])
    return np.array(anchor), np.array(speeds)


def predict(data, fit, prior, *, highway):
    if highway and (data.length.nunique() != 1 or data.video.nunique() < 2 or data.video.isna().any()
                    or data.duplicated(["video", "rear"]).any()):
        raise ValueError("Use one length and distinct rear vehicles from multiple videos")
    prob = data[PROBS].to_numpy()
    if not np.isfinite(prob).all() or (prob < 0).any() or not np.allclose(prob.sum(1), 1., atol=1e-9, rtol=0.):
        raise ValueError("Invalid posterior")
    fields = (ID if highway else KEYS)+["cv", "target", "gap", "lead_speed", "lead_accel",
                                         "earlier", "previous", "recent_accel"]+PROBS
    result, folds = data[fields].copy(), []
    result["delay_accel"] = [motion(row, "sustained") for row in data.itertuples()]
    for method in METHODS:
        anchor, raw = components(data, fit, prior, method)
        scale = np.ones(len(data))
        if highway:
            change = (raw*prob).sum(1)-anchor
            y = data.target.to_numpy()-anchor
            for video in sorted(data.video.unique()):
                held = data.video.eq(video).to_numpy()
                value = fit_scale(change[~held], y[~held])
                scale[held] = value
                folds.append(dict(length=data.length.iloc[0], video=video, method=method, scale=value,
                                  n_train=(~held).sum(), n_test=held.sum()))
        speeds = anchor[:, None]+scale[:, None]*(raw-anchor[:, None])
        if not np.isfinite(speeds).all() or (speeds < -1e-9).any() or (np.diff(speeds, axis=1) > 1e-9).any():
            raise ValueError("Invalid speed or reversed style order")
        result[method] = (speeds*prob).sum(1)
        result[[method+"_"+p for p in PROBS]] = speeds
        if method == "baseline":
            baseline_scale = scale
        elif method in ("sustained", "style", "combined"):
            result[method+"_same_scale"] = anchor+baseline_scale*((raw*prob).sum(1)-anchor)
            result[method+"_prior"] = speeds @ np.asarray(prior.weights)
            if highway:
                matched = np.empty(len(data))
                for video in sorted(data.video.unique()):
                    held = data.video.eq(video).to_numpy()
                    matched[held] = speed_control(data.loc[~held], result.loc[held],
                                                  [method+"_"+p for p in PROBS])
                result[method+"_population"] = matched
    return result, folds



def summarize(rows):
    speed = rows[rows.cv.between(25.5, 29.5)]
    slow = speed[speed.target-speed.cv < -.5]
    reports, counts = [], []
    for name, group in (("all", rows), ("speed", speed), ("slow", slow),
                        ("fast", speed[speed.target-speed.cv > .5]),
                        ("steady", speed[(speed.target-speed.cv).abs() <= .5]),
                        ("prior_decel", speed[speed.delay_accel < 0])):
        if group.empty:
            continue
        actual = group.target-group.cv < -.5
        for method in METHODS:
            reports.append(compare(group, name, method, "baseline"))
            if method in ("sustained", "style", "combined"):
                reports.append(compare(group, name, method, method+"_prior"))
                reports.append(compare(group, name, method, method+"_population"))
                reports.append(compare(group, name, method+"_same_scale", "baseline"))
            change = group[method]-group.cv
            strong = change < -.5
            counts.append(dict(length=group.length.iloc[0], subset=name, method=method,
                               events=len(group), slow=actual.sum(), direction_hits=(actual & (change < 0)).sum(),
                               other_negative=(~actual & (change < 0)).sum(), hits=(actual & strong).sum(),
                               false_alarms=(~actual & strong).sum(),
                               unreachable=(actual & (group[method+"_long"]-group.cv >= -.5)).sum()))
    return reports, counts


def evaluate():
    fit, prior, _ = parameters()
    us = []
    for label in ("development", "predictions"):
        data = pd.read_csv(DEST/f"us101_{label}_inputs.csv")
        result, _ = predict(data, fit, prior, highway=False)
        np.testing.assert_allclose(result.baseline, data.coast, rtol=0., atol=1.e-8)
        result.to_csv(DEST/f"us101_{label}.csv", index=False)
        us.extend(vehicle_compare(result, label, list(METHODS), "baseline"))
    pd.DataFrame(us).to_csv(DEST/"us101_summary.csv", index=False)

    data = pd.read_csv(DEST/"hee_inputs.csv")
    outputs, logs, stats, counts = [], [], [], []
    for _, frame in data.groupby("length"):
        rows, folds = predict(frame, fit, prior, highway=True)
        np.testing.assert_allclose(rows.baseline, frame.measured, rtol=0., atol=1.e-8)
        reports, signals = summarize(rows)
        outputs.append(rows)
        logs.extend(folds)
        stats.extend(reports)
        counts.extend(signals)
    pd.concat(outputs).to_csv(DEST/"hee_predictions.csv", index=False)
    pd.DataFrame(logs).to_csv(DEST/"hee_folds.csv", index=False)
    pd.DataFrame(counts).to_csv(DEST/"hee_signals.csv", index=False)
    report = pd.DataFrame(stats)
    report.to_csv(DEST/"hee_summary.csv", index=False)
    print(report[(report.length == 4.8) & (report.reference == "baseline") &
                 report.model.isin(METHODS) & report.subset.isin(("all", "speed", "slow"))]
          .round(5).to_string(index=False))
    # Full-sample coefficients are exported only after the held-out comparisons.
    nominal = data[data.length == 4.8]
    candidates = {}
    for method in ("style", "sustained", "combined"):
        anchor, raw = components(nominal, fit, prior, method)
        change = (raw*nominal[PROBS].to_numpy()).sum(1)-anchor
        candidates[method] = dict(
            fits=[asdict(model) for model in response_models(fit, prior, method)],
            sustained_delay=method != "style",
            interaction_scale=fit_scale(change, nominal.target.to_numpy()-anchor))
    export = dict(use="HEE offline only, full sample, excluded from validation", events=len(nominal),
                  length=4.8, headways=prior.headways, shortfall_only=True, candidates=candidates)
    (DEST/"candidates.json").write_text(json.dumps(export, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    rebuild()
    evaluate()
