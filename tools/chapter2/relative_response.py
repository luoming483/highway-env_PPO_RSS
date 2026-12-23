"""Replay the existing relative-speed cost using measured cut-in car acceleration.

Run after style_response. HEE derived results: Geiger & Straehle, AAAI 2021,
CC BY-SA 4.0. The HEE speed column is used only for a separate label audit.
"""
from dataclasses import replace
import hashlib
import json

import numpy as np
import pandas as pd

from adapters import hee, ngsim
from core.behavior import Belief, Following
from core.cutin import HORIZON, ResponseFit
from tools.chapter2.calibrate_cutins import inputs
from tools.chapter2.causal_cutins import OUT, ROOT, KEYS, compare as vehicle_compare
from tools.chapter2.fetch_us101 import acquire, REVISION
from tools.chapter2.highway_response import ID, PROBS, compare, speed_control, MAP_SHA
from tools.chapter2.style_response import DEST as PREVIOUS
from tools.extension.hee_scale import fit_scale

DEST = ROOT/"runs/chapter2_relative"
METHODS = ("coast", "closing_only", "measured")
CONDITIONAL = {method: [method+"_"+h for h in PROBS] for method in METHODS}


def responses(fit, state, prior, recent, observed):
    """Same three style hypotheses and rear acceleration for every alternative."""
    lead = 0. if observed is None else max(-state.lead_speed/HORIZON, observed)
    no_speed = replace(fit, speed_weight=0.)
    result = dict(lead_accel=lead, fallback=observed is None)
    for name, h in zip(PROBS, prior.headways, strict=True):
        belief = Belief((h,), (1.,))
        base = fit.speed(state, belief, recent, shortfall_only=True)
        # One-sided comparison: penalize only rear speed exceeding leader speed.
        # For the convex 1D cost this is the smaller of the two optima.
        unforced = no_speed.speed(state, belief, recent, shortfall_only=True)
        result["coast_"+name] = base
        result["closing_only_"+name] = min(base, unforced)
        result["measured_"+name] = fit.speed(state, belief, recent, lead, shortfall_only=True)
    return result


def us_period(previous, current, fit, prior, sigma):
    boundary = pd.read_csv(previous, usecols=["Global_Time"]).Global_Time.max()
    raw = ngsim.after_boundary(pd.read_csv(current, usecols=ngsim.COLUMNS), boundary)
    indexed = raw.set_index(["Vehicle_ID", "Frame_ID"])
    windows = list(ngsim.cut_ins(raw, causal=True))
    rows = []
    for w, (state, belief, _) in zip(windows, inputs(windows, prior, sigma), strict=True):
        recent = (state.speed-w.history[-1][0].speed)/.6
        lead = ngsim.cutin_lead_accel(indexed, w.leader, w.frame)
        row = responses(fit, state, prior, recent, lead)
        for method, columns in CONDITIONAL.items():
            row[method] = sum(p*row[key] for p, key in zip(belief.weights, columns, strict=True))
        rows.append(dict(vehicle=w.vehicle, leader=w.leader, frame=w.frame, target=w.target_speed,
                         cv=state.speed, lead_speed=state.lead_speed, **row))
    return pd.DataFrame(rows)


def replay_us(fit, prior, sigma):
    train, dev, test = acquire().values()
    development = us_period(train, dev, fit, prior, sigma)
    summary = list(vehicle_compare(development, "development", list(METHODS), "coast"))
    # Select one input convention for the complete period, never per event.
    errors = {item["model"]: item["mae"] for item in summary}
    selected = "measured" if errors["measured"] < errors["coast"] else "coast"
    data = us_period(dev, test, fit, prior, sigma)
    archived = pd.read_csv(PREVIOUS/"us101_replay.csv")
    a, b = (df.set_index(KEYS).sort_index() for df in (data, archived))
    pd.testing.assert_index_equal(a.index, b.index)
    np.testing.assert_allclose(a[["target", "coast"]], b[["target", "revised"]], rtol=0, atol=1e-8)
    data["selected"] = data[selected]
    development.to_csv(DEST/"us101_development.csv", index=False)
    data.to_csv(DEST/"us101_predictions.csv", index=False)
    summary.extend(vehicle_compare(data, "replay", [*METHODS, "selected"], "coast"))
    pd.DataFrame(summary).to_csv(DEST/"us101_summary.csv", index=False)
    print(pd.DataFrame(summary).round(5).to_string(index=False), flush=True)


def hee_observations(events):
    directory = ROOT/"data/raw/hee"
    if hashlib.sha256((directory/"map.kml").read_bytes()).hexdigest() != MAP_SHA:
        raise ValueError("Unexpected HEE map")
    keys = ID[:-1]
    for video, tracks in hee.records(directory):
        subset = events.loc[events.video == video, keys].drop_duplicates()
        if subset.empty:
            continue
        ids = set(subset.rear) | set(subset.leader)
        indexed = tracks[tracks.objectid.isin(ids)].set_index(["objectid", "frameid"])
        if not indexed.index.is_unique:
            raise ValueError("Ambiguous HEE vehicle observations")
        for v, rear, leader, frame in subset.itertuples(index=False, name=None):
            lead = hee.cutin_lead_accel(indexed, leader, frame)
            # Offline corroboration of direction only. Never supplied to responses or scale.
            speeds = indexed.loc[[(rear, f) for f in range(frame-12, frame+41)], "speed"].to_numpy()/3.6
            yield dict(video=v, rear=rear, leader=leader, frame=frame, observed=lead,
                       audit_now=speeds[:13].mean(), audit_future=speeds[-13:].mean())


def prepare(events, observations, fit, prior):
    data = events.merge(observations, on=ID[:-1], how="left", validate="many_to_one", indicator=True)
    if not data["_merge"].eq("both").all():
        raise ValueError("Unmatched event")
    values = [responses(fit, Following(r.cv, r.lead_speed, r.gap), prior, r.recent/.54,
                        None if pd.isna(r.observed) else r.observed) for r in data.itertuples()]
    return pd.concat([data.drop(columns="_merge"), pd.DataFrame(values)], axis=1)


def leave_video_out(data, prior):
    if (data.video.nunique() < 2 or data.length.nunique() != 1 or data[ID].isna().any().any()
            or data.duplicated(["video", "rear"]).any()):
        raise ValueError("Expected one length and unique rear vehicles across several videos")
    prob = data[PROBS].to_numpy()
    if not np.isfinite(prob).all() or (prob < 0).any() or not np.allclose(prob.sum(1), 1., atol=1e-9, rtol=0):
        raise ValueError("Invalid style probabilities")
    changes = {m: (data[cols].to_numpy()*prob).sum(1)-data.carry.to_numpy()
               for m, cols in CONDITIONAL.items()}
    outputs, folds = [], []
    for video in sorted(data.video.unique()):
        held = data.video.eq(video).to_numpy()
        train, test = data.loc[~held], data.loc[held]
        y = (train.target-train.carry).to_numpy()
        row = test[ID + ["target", "cv", "carry", "lead_speed", "gap", "recent", "lead_accel",
                         "fallback", "audit_now", "audit_future"] + PROBS].copy()
        fold = dict(video=video, length=test.length.iloc[0], train=len(train), test=len(test),
                    training_videos="|".join(map(str, sorted(train.video.unique()))))
        for method, change in changes.items():
            scale = fit_scale(change[~held], y)
            row[method] = test.carry+scale*change[held]
            fold[method] = scale
            fold[method+"_train_mae"] = np.abs(scale*change[~held]-y).mean()
        choice = "measured" if fold["measured_train_mae"] < fold["coast_train_mae"] else "coast"
        fold["selected"] = choice
        row["selected"] = row[choice]
        row["same_scale"] = test.carry+fold["coast"]*changes["measured"][held]
        cols = CONDITIONAL["measured"]
        anchor = test.carry.to_numpy()[:, None]
        speeds = anchor+fold["measured"]*(test[cols].to_numpy()-anchor)
        row[cols] = speeds
        row["fixed_prior"] = speeds @ np.asarray(prior.weights)
        row["population"] = test.carry+fold["measured"]*(speed_control(train, test, cols)-test.carry)
        np.testing.assert_allclose((speeds*prob[held]).sum(1), row.measured, rtol=0., atol=1e-9)
        if (np.diff(speeds, axis=1) > 1e-9).any():
            raise ValueError("Longer headway increased predicted speed")
        outputs.append(row)
        folds.append(fold)
    return pd.concat(outputs).sort_index(), folds


def summarize(rows):
    speed = rows[rows.cv.between(25.5, 29.5)]
    slow = speed[speed.target-speed.cv < -.5]
    # Post-hoc influence check, never used in the fitting or input selection.
    trimmed = slow.drop(index=slow.lead_accel.abs().idxmax()) if not slow.empty else slow
    stats, counts = [], []
    for name, group in (("all", rows), ("speed", speed),
                        ("opening", speed[speed.lead_speed > speed.cv]),
                        ("closing", speed[speed.lead_speed <= speed.cv]),
                        ("slow", slow), ("slow_without_largest_abs_lead_accel", trimmed),
                        ("steady", speed[(speed.target-speed.cv).abs() <= .5]),
                        ("fast", speed[speed.target-speed.cv > .5])):
        if group.empty:
            continue
        for method in ("closing_only", "same_scale", "measured", "selected"):
            stats.append(compare(group, name, method, "coast"))
        for ref in ("fixed_prior", "population"):
            stats.append(compare(group, name, "measured", ref))
        actual = group.target-group.cv < -.5
        audit = group.audit_future-group.audit_now
        unreachable = (actual & (group[CONDITIONAL["measured"]].min(axis=1)-group.cv >= -.5)).sum()
        for method in (*METHODS, "same_scale", "selected"):
            change = group[method]-group.cv
            counts.append(dict(length=group.length.iloc[0], subset=name, method=method,
                               events=len(group), fallback=group.fallback.sum(), slow=actual.sum(),
                               improved=((group[method]-group.target).abs() < (group.coast-group.target).abs()).sum(),
                               slow_unreachable=unreachable if method == "measured" else None,
                               hits=(actual & (change < 0)).sum(), other_negative=(~actual & (change < 0)).sum(),
                               strong_hits=(actual & (change < -.5)).sum(),
                               false_strong=(~actual & (change < -.5)).sum(),
                               audit_negative=(actual & (audit < 0)).sum(),
                               audit_strong=(actual & (audit < -.5)).sum()))
    return stats, counts


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    params = json.loads((OUT/"us101/causal_fit.json").read_text(encoding="utf8"))
    if params["revision"] != REVISION or params["horizon"] != HORIZON:
        raise ValueError("Unexpected calibration source or horizon")
    fit = ResponseFit(**params["fit"])
    prior = Belief(**{key: tuple(value) for key, value in params["prior"].items()})
    replay_us(fit, prior, params["sigma"])
    events = pd.read_csv(PREVIOUS/"hee_predictions.csv")
    observations = pd.DataFrame(hee_observations(events))
    observations.to_csv(DEST/"observations.csv", index=False)
    data = prepare(events, observations, fit, prior)
    frames, logs, stats, counts = [], [], [], []
    for _, group in data.groupby("length"):
        rows, folds = leave_video_out(group, prior)
        np.testing.assert_allclose(rows.coast, group.loc[rows.index, "revised"], atol=1.e-8, rtol=0.)
        reports, signals = summarize(rows)
        frames.append(rows)
        logs.extend(folds)
        stats.extend(reports)
        counts.extend(signals)
    pd.concat(frames).to_csv(DEST/"hee_predictions.csv", index=False)
    pd.DataFrame(logs).to_csv(DEST/"hee_folds.csv", index=False)
    pd.DataFrame(counts).to_csv(DEST/"hee_signals.csv", index=False)
    report = pd.DataFrame(stats)
    report.to_csv(DEST/"hee_summary.csv", index=False)
    print(report[(report.length == 4.8) & (report.model == "measured") &
                 (report.reference == "coast")].round(5).to_string(index=False))

    # Full-data coefficient is solely for subsequent offline experiments.
    mainline = data[data.length == 4.8]
    change = ((mainline[CONDITIONAL["measured"]].to_numpy()*mainline[PROBS].to_numpy()).sum(1)
              -mainline.carry.to_numpy())
    scale = fit_scale(change, (mainline.target-mainline.carry).to_numpy())
    candidate = {key: params[key] for key in ("revision", "fit", "prior", "sigma", "horizon")}
    candidate.update(source="HEE", events=len(mainline), assumed_length=4.8,
                     rear_interval_s=.54, lead_interval_s=13/hee.FPS, missing_lead_accel=0.,
                     speed_kwargs=dict(shortfall_only=True, interaction_scale=scale),
                     use="HEE offline only, full sample, not used in validation")
    (DEST/"candidate.json").write_text(json.dumps(candidate, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
